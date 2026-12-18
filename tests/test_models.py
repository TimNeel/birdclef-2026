from pathlib import Path

import pytest
import torch

from birdclef.audio import N_MELS, TARGET_FRAMES
from birdclef.models import (
    HGNetV2LSEWithDistillation,
    LSEHead,
    distillation_loss,
    load_checkpoint,
    lse_pool,
)

V17_CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "bird_v17_best.pt"


def test_lse_pool_of_a_constant_is_that_constant():
    x = torch.full((2, 3, 7), 0.25)
    torch.testing.assert_close(lse_pool(x), torch.full((2, 3), 0.25))


def test_lse_pool_lies_between_mean_and_max():
    x = torch.randn(4, 5, 9, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    pooled = lse_pool(x, r=10.0)
    assert (pooled >= x.mean(-1)).all()
    assert (pooled <= x.amax(-1)).all()
    torch.testing.assert_close(lse_pool(x, r=1e4), x.amax(-1), atol=1e-3, rtol=0)
    torch.testing.assert_close(lse_pool(x, r=1e-4), x.mean(-1), atol=1e-3, rtol=0)


def test_lse_head_output_shape():
    head = LSEHead(in_features=16, num_classes=5)
    assert head(torch.randn(2, 16, 4, 10)).shape == (2, 5)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return HGNetV2LSEWithDistillation(num_classes=5, perch_dim=8, pretrained=False)


def test_model_outputs(model):
    model.eval()
    with torch.no_grad():
        logits, emb = model(torch.randn(2, 3, N_MELS, TARGET_FRAMES))
    assert logits.shape == (2, 5)
    assert emb.shape == (2, 8)


def test_building_the_model_leaves_batchnorm_statistics_alone():
    model = HGNetV2LSEWithDistillation(num_classes=5, perch_dim=8, pretrained=False)
    assert model.training
    batchnorms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert batchnorms
    assert all(int(bn.num_batches_tracked) == 0 for bn in batchnorms)


def test_checkpoint_round_trip(tmp_path, model):
    path = tmp_path / "checkpoint.pt"
    state = {"model_state_dict": model.state_dict(), "num_classes": 5, "perch_dim": 8}
    torch.save({**state, "auroc": 0.5}, path)
    loaded, checkpoint = load_checkpoint(path)
    assert not loaded.training
    assert checkpoint["auroc"] == 0.5
    model.eval()
    x = torch.randn(1, 3, N_MELS, TARGET_FRAMES)
    with torch.no_grad():
        for a, b in zip(loaded(x), model(x), strict=True):
            assert torch.equal(a, b)


def test_distillation_loss():
    teacher = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
    mask = torch.tensor([True, True, False, False])
    # Only the direction of masked rows counts.
    student = 3 * teacher
    student[2:] = torch.randn(2, 8)
    assert distillation_loss(student, teacher, mask).item() == pytest.approx(0.0, abs=1e-6)
    # Opposite unit vectors: |u - (-u)|^2 = 4 per row, averaged over 8 dimensions.
    assert distillation_loss(-teacher, teacher, mask).item() == pytest.approx(4 / 8)
    no_teacher = torch.zeros(4, dtype=torch.bool)
    assert distillation_loss(student, teacher, no_teacher).item() == 0.0


@pytest.mark.skipif(not V17_CHECKPOINT.exists(), reason="needs models/bird_v17_best.pt")
def test_v17_checkpoint():
    model, checkpoint = load_checkpoint(V17_CHECKPOINT)
    assert (checkpoint["num_classes"], checkpoint["perch_dim"]) == (234, 1536)
    assert round(checkpoint["auroc"], 4) == 0.8424
    with torch.no_grad():
        logits, emb = model(torch.zeros(1, 3, N_MELS, TARGET_FRAMES))
    assert logits.shape == (1, 234)
    assert emb.shape == (1, 1536)
