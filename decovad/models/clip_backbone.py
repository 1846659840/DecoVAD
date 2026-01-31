import open_clip
import torch
import torch.nn as nn


class ClipBackbone(nn.Module):
    def __init__(self, model_name="ViT-B-16", pretrained="openai"):
        super().__init__()
        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = model
        self.visual = model.visual
        self.text = model.transformer
        self.token_embedding = model.token_embedding
        self.positional_embedding = model.positional_embedding
        self.ln_final = model.ln_final
        self.text_projection = model.text_projection
        self.freeze()

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def encode_image_with_patches(self, images):
        # images: [B, 3, H, W]
        x = self.visual.conv1(images)  # [B, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)  # [B, grid*grid, width]
        cls = self.visual.class_embedding.to(x.dtype)
        cls = cls + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = x + self.visual.positional_embedding.to(x.dtype)
        x = self.visual.ln_pre(x)
        x = self.visual.transformer(x)
        x = self.visual.ln_post(x)
        if self.visual.proj is not None:
            x = x @ self.visual.proj
        cls_token = x[:, 0, :]
        patch_tokens = x[:, 1:, :]
        return cls_token, patch_tokens

    def encode_text_with_prompt(self, tokens, prompt_embed=None, prompt_length=0):
        # tokens: [B, 77]
        x = self.token_embedding(tokens)
        if prompt_embed is not None and prompt_length > 0:
            x[:, 1 : 1 + prompt_length, :] = prompt_embed
        x = x + self.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.text(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)
        # take EOT token features
        eot_indices = tokens.argmax(dim=-1)
        text_feat = x[torch.arange(x.shape[0]), eot_indices]
        if self.text_projection is not None:
            text_feat = text_feat @ self.text_projection
        return text_feat
