from types import SimpleNamespace

import numpy as np
import pytest

from birdclef.audio import WINDOW_SAMPLES
from birdclef.perch import (
    PerchEmbedder,
    download_perch_onnx,
    l2_normalize,
    load_embeddings,
    prototype,
)

OUTPUT_NAMES = ["spatial_embedding", "embedding", "label"]


class FakeSession:
    """Stands in for an onnxruntime session of the Perch export: a 4-D output first, then the
    (batch, 8) embedding, which here is the sum of the input, then (batch, 3) logits."""

    def get_inputs(self):
        return [SimpleNamespace(name="inputs")]

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in OUTPUT_NAMES]

    def run(self, names, feeds):
        x = feeds["inputs"]
        assert x.shape == (1, WINDOW_SAMPLES)
        assert x.dtype == np.float32
        outputs = {
            "spatial_embedding": np.zeros((1, 4, 2, 8)),
            "embedding": np.full((1, 8), x.sum()),
            "label": np.zeros((1, 3)),
        }
        return [outputs[name] for name in (names or OUTPUT_NAMES)]


def test_embedder_uses_the_first_2d_output():
    perch = PerchEmbedder(FakeSession())
    assert (perch.output_index, perch.output_name, perch.dim) == (1, "embedding", 8)


def test_embedder_pads_and_truncates_to_5_seconds():
    perch = PerchEmbedder(FakeSession())
    short = perch(np.ones(1000))
    assert short.shape == (8,)
    assert short[0] == 1000
    assert perch(np.ones(2 * WINDOW_SAMPLES))[0] == WINDOW_SAMPLES


def test_download_skips_an_existing_file(tmp_path, monkeypatch):
    (tmp_path / "perch_v2.onnx").write_bytes(b"model")

    def no_download(*args, **kwargs):
        raise AssertionError("tried to download")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_download)
    assert download_perch_onnx(tmp_path) == tmp_path / "perch_v2.onnx"


def test_l2_normalize():
    assert np.linalg.norm(l2_normalize(np.array([3.0, 4.0]))) == pytest.approx(1.0)
    assert not l2_normalize(np.zeros(3)).any()


def test_load_embeddings_reads_valid_files_in_name_order(tmp_path):
    np.save(tmp_path / "b.npy", np.ones(4))
    np.save(tmp_path / "a.npy", np.zeros(4))
    np.save(tmp_path / "wrong_shape.npy", np.ones(5))
    (tmp_path / "broken.npy").write_bytes(b"not numpy")
    (tmp_path / "notes.txt").write_text("not an embedding")
    embeddings = load_embeddings(tmp_path, dim=4)
    assert [e.tolist() for e in embeddings] == [[0, 0, 0, 0], [1, 1, 1, 1]]


def test_prototype_is_the_normalised_mean():
    embeddings = [np.array([2.0, 0.0]), np.array([0.0, 2.0]), np.array([1.0, 1.0])]
    np.testing.assert_allclose(prototype(embeddings), np.array([1.0, 1.0]) / np.sqrt(2))
