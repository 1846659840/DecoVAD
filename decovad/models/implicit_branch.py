import torch
import torch.nn as nn
from typing import Any

from .clip_backbone import ClipBackbone
from .ebmm import EBMM
from .temporal import DistanceTemporalModule


class ImplicitBranch(nn.Module):
    def __init__(self, clip_model, clip_pretrained, ebmm_alpha, temporal_cfg):
        super().__init__()
        self.backbone = ClipBackbone(clip_model, clip_pretrained)
        self.ebmm = EBMM(alpha=ebmm_alpha)
        visual: Any = self.backbone.model.visual
        if hasattr(visual, "output_dim"):
            dim = int(visual.output_dim)
        elif getattr(visual, "proj", None) is not None:
            dim = int(visual.proj.shape[1])
        else:
            dim = int(visual.transformer.width)
        self.temporal = DistanceTemporalModule(
            dim=dim,
            ffn_dim=temporal_cfg.get("ffn_dim", 2048),
            beta=temporal_cfg.get("beta", 1.0),
            sigma_t=temporal_cfg.get("sigma_t", 8.0),
        )
        self.classifier = nn.Linear(dim, 1)

    def forward(self, frames):
        # frames: [B, T, 3, H, W]
        b, t, c, h, w = frames.shape
        frames = frames.view(b * t, c, h, w)
        cls, patch = self.backbone.encode_image_with_patches(frames)
        cls = cls.view(b, t, -1)
        patch = patch.view(b, t, patch.shape[1], patch.shape[2])
        behavior = self.ebmm(patch)
        x = cls + behavior
        x = self.temporal(x)
        scores = torch.sigmoid(self.classifier(x)).squeeze(-1)
        return scores, x

    def forward_features(self, features):
        # features: [B, T, D]
        x = self.temporal(features)
        scores = torch.sigmoid(self.classifier(x)).squeeze(-1)
        return scores, x
