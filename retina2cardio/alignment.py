"""Per-image numeric OCTA alignment (Supplementary Table S4)."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F


def nt_xent(images, descriptors, temperature=0.5):
    """2N anchors. A positive pair shares an index across the two halves."""
    if (
        images.ndim != 2
        or images.shape != descriptors.shape
        or len(images) < 2
        or not 0 < temperature < float("inf")
    ):
        raise ValueError("Expected two matching [N,D] tensors, N >= 2 and positive temperature")
    z = F.normalize(torch.cat([images, descriptors]).float(), dim=-1)
    logits = z @ z.T / temperature
    n = len(images)
    labels = torch.arange(2 * n, device=z.device)
    logits = logits.masked_fill(torch.eye(2 * n, device=z.device, dtype=torch.bool), -torch.inf)
    return F.cross_entropy(logits, (labels + n) % (2 * n))


def patch_tokens(backbone, images):
    # Same normalized patch forward for both training and deployment.
    return backbone.fc_norm(backbone.forward_features(images))


class AlignmentModel(nn.Module):
    """Values are standardized using training-set statistics only. NaN means missing."""

    def __init__(self, backbone, features, width=1024, embedding=256):
        super().__init__()
        self.backbone = backbone
        self.missing = nn.Parameter(torch.zeros(features))
        self.visual = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, embedding))
        self.numeric = nn.Sequential(nn.Linear(features, 128), nn.GELU(), nn.Linear(128, embedding))

    def forward(self, images, values):
        if values.shape != (len(images), self.missing.numel()):
            raise ValueError("One numeric vector per OCTA image required")
        if torch.isinf(values).any() or torch.isnan(values).all(dim=1).any():
            raise ValueError("Infinite or wholly missing descriptor")
        filled = torch.where(values.isnan(), self.missing, values)
        pooled = patch_tokens(self.backbone, images).mean(dim=1)
        return nt_xent(self.visual(pooled), self.numeric(filled))

    def export(self, path):
        torch.save(
            {
                "backbone": self.backbone.state_dict(),
                "token_forward": "RETFound_patch_tokens_with_fc_norm_v1",
            },
            path,
        )


def load_backbone(path, *, aligned):
    """Load RETFound CFP initialization or a strict, normalized OCTA export."""
    from .vision.retfound import RETFound_mae

    # Official MAE files include Namespace training metadata.
    with torch.serialization.safe_globals([argparse.Namespace]):
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    from accelerate import init_empty_weights

    with init_empty_weights():
        net = RETFound_mae(global_pool=True, num_classes=0, weight_init="skip")
    if aligned:
        if (
            raw.get("token_forward") != "RETFound_patch_tokens_with_fc_norm_v1"
            or raw.get("smoke")
            or not raw.get("complete", True)
        ):
            raise ValueError("Expected completed normalized OCTA patch encoder")
        state = raw["backbone"]
    else:
        source = raw.get("model", raw)
        state = {
            k: source[k if k in source else k.replace("fc_norm.", "norm.")] for k in net.state_dict()
        }
    net.load_state_dict(state, strict=True, assign=True)
    return net
