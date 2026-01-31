import open_clip
import torch
import torch.nn as nn
from typing import Any

from .clip_backbone import ClipBackbone


class PromptLearner(nn.Module):
    def __init__(self, clip_backbone, prompt_length):
        super().__init__()
        self.prompt_length = prompt_length
        dim = clip_backbone.model.token_embedding.weight.shape[1]
        self.prompt = nn.Parameter(torch.randn(prompt_length, dim) * 0.02)

    def forward(self, batch_size, device):
        return self.prompt.unsqueeze(0).expand(batch_size, -1, -1).to(device)


class ExplicitBranch(nn.Module):
    def __init__(self, clip_model, clip_pretrained, prompt_length, num_classes):
        super().__init__()
        self.backbone = ClipBackbone(clip_model, clip_pretrained)
        self.prompt = PromptLearner(self.backbone, prompt_length)
        visual: Any = self.backbone.model.visual
        if hasattr(visual, "output_dim"):
            dim = int(visual.output_dim)
        elif getattr(visual, "proj", None) is not None:
            dim = int(visual.proj.shape[1])
        else:
            dim = int(visual.transformer.width)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, video_embed, rule_texts):
        # video_embed: [B, T, D]
        video_feat = video_embed.mean(dim=1)
        tokens = open_clip.tokenize(rule_texts)
        tokens = tokens.to(video_embed.device)
        prompt_embed = self.prompt(tokens.shape[0], video_embed.device)
        text_feat = self.backbone.encode_text_with_prompt(
            tokens, prompt_embed, self.prompt.prompt_length
        )
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        video_feat = video_feat / video_feat.norm(dim=-1, keepdim=True)
        logits = self.classifier(video_feat)
        return logits, video_feat, text_feat
