"""HGNetV2-B0 with a log-sum-exp pooling head and a Perch distillation branch (bird_v17)."""

import math
import os

import timm
import torch
import torch.nn.functional as F
from torch import nn

from birdclef.audio import N_MELS, TARGET_FRAMES

BACKBONE = "hgnetv2_b0.ssld_stage2_ft_in1k"


def lse_pool(x: torch.Tensor, dim: int = -1, r: float = 10.0) -> torch.Tensor:
    """Log-sum-exp pooling over one dimension: a smooth maximum.

    As r grows this approaches max pooling, and as r shrinks, average pooling. Subtracting
    log(n) / r makes a constant input pool to that constant.
    """
    return torch.logsumexp(r * x, dim=dim) / r - math.log(x.shape[dim]) / r


class LSEHead(nn.Module):
    """LSE-pools a (B, C, H, W) feature map over time, then frequency, then classifies."""

    def __init__(self, in_features: int, num_classes: int, r: float = 10.0):
        super().__init__()
        self.r = r
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = lse_pool(x, dim=-1, r=self.r)  # over W (time): (B, C, H)
        x = lse_pool(x, dim=-1, r=self.r)  # over H (frequency): (B, C)
        return self.fc(x)


class HGNetV2LSEWithDistillation(nn.Module):
    """HGNetV2-B0 backbone with species logits and a Perch-sized embedding.

    forward(x) takes a (B, 3, 128, 312) mel batch and returns (logits, emb). The logits
    (B, num_classes) come from the LSE head. The embedding (B, perch_dim) is a linear projection
    of the globally averaged features, trained to match Perch; it is not used at inference.
    """

    def __init__(self, num_classes: int, perch_dim: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE, pretrained=pretrained, num_classes=0, global_pool=""
        )
        # Probe the channel count with a dummy window. Eval mode keeps the dummy input out of
        # BatchNorm's running statistics.
        self.backbone.eval()
        with torch.no_grad():
            in_features = self.backbone(torch.zeros(1, 3, N_MELS, TARGET_FRAMES)).shape[1]
        self.backbone.train()

        self.head = LSEHead(in_features, num_classes)
        self.emb_proj = nn.Linear(in_features, perch_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)  # (B, C, H, W)
        logits = self.head(feat)
        emb = self.emb_proj(feat.mean(dim=(2, 3)))  # global average pool, then project
        return logits, emb


def distillation_loss(
    student_emb: torch.Tensor, teacher_emb: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """MSE between L2-normalised student and teacher embeddings, over rows where mask is True.

    Between unit vectors this is a cosine distance, so the student has to match the direction
    of the Perch embedding and cannot lower the loss by shrinking its outputs. Returns 0 when
    no row has a teacher embedding.
    """
    if not mask.any():
        return student_emb.new_zeros(())
    student = F.normalize(student_emb[mask], dim=1)
    teacher = F.normalize(teacher_emb[mask], dim=1)
    return F.mse_loss(student, teacher)


def load_checkpoint(
    path: str | os.PathLike, device: str | torch.device = "cpu"
) -> tuple[HGNetV2LSEWithDistillation, dict]:
    """Rebuild a model from a checkpoint saved by notebook 17, such as bird_v17_best.pt.

    Returns the model, in eval mode on device, and the checkpoint dict with its metadata
    (epoch, auroc, species_to_idx and the mel settings). Loads with weights_only=True.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = HGNetV2LSEWithDistillation(
        checkpoint["num_classes"], checkpoint["perch_dim"], pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint
