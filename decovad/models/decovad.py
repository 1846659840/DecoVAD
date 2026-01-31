import torch
import torch.nn as nn
import torch.nn.functional as F

from .implicit_branch import ImplicitBranch
from .explicit_branch import ExplicitBranch


class DecoVAD(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        mcfg = cfg["model"]
        self.implicit = ImplicitBranch(
            mcfg["clip_model"],
            mcfg["clip_pretrained"],
            mcfg["ebmm_alpha"],
            mcfg["temporal"],
        )
        self.explicit = ExplicitBranch(
            mcfg["clip_model"],
            mcfg["clip_pretrained"],
            mcfg["prompt_length"],
            cfg["dataset"]["num_classes"],
        )
        self.temperature = 1.0

    def forward(self, frames, rule_texts, features=None):
        if features is not None:
            frame_scores, video_embed = self.implicit.forward_features(features)
        else:
            frame_scores, video_embed = self.implicit(frames)
        logits, video_feat, text_feat = self.explicit(video_embed, rule_texts)
        return frame_scores, logits, video_feat, text_feat


def loss_bce(frame_scores, labels):
    # MIL pooling: video score = max over time
    video_scores = frame_scores.max(dim=1).values
    return F.binary_cross_entropy(video_scores, labels)


def loss_align(video_feat, text_feat, temperature=1.0):
    sim = (video_feat @ text_feat.t()) / temperature
    target = torch.arange(sim.size(0), device=sim.device)
    return F.cross_entropy(sim, target)


def loss_contrast(text_feat, margin=0.2):
    # penalize overly similar non-matching text pairs
    sim = text_feat @ text_feat.t()
    b = sim.size(0)
    mask = ~torch.eye(b, dtype=torch.bool, device=sim.device)
    neg = sim[mask]
    loss = torch.clamp(neg - margin, min=0.0).mean()
    return loss
