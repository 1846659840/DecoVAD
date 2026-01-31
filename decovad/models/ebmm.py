import math
import torch
import torch.nn as nn


class EBMM(nn.Module):
    def __init__(self, alpha=0.2):
        super().__init__()
        self.alpha = alpha

    def forward(self, patch_tokens):
        # patch_tokens: [B, T, P, D]
        b, t, p, d = patch_tokens.shape
        grid = int(math.sqrt(p))
        if grid * grid != p:
            raise ValueError("Patch tokens must form a square grid")

        temporal_diff = torch.zeros_like(patch_tokens)
        temporal_diff[:, 1:] = patch_tokens[:, 1:] - patch_tokens[:, :-1]

        spatial_diff = patch_tokens - _neighbor_mean(patch_tokens, grid)

        sk = temporal_diff.abs() + spatial_diff.abs()
        mag = sk.mean(dim=-1)
        weights = torch.softmax(self.alpha * mag, dim=-1)
        weights = weights.unsqueeze(-1)
        behavior = (weights * sk).sum(dim=2)
        return behavior


def _neighbor_mean(tokens, grid):
    # tokens: [B, T, P, D]
    b, t, p, d = tokens.shape
    x = tokens.view(b, t, grid, grid, d)
    out = torch.zeros_like(x)
    for i in range(grid):
        for j in range(grid):
            neighbors = []
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < grid and 0 <= nj < grid:
                    neighbors.append(x[:, :, ni, nj])
            if neighbors:
                out[:, :, i, j] = torch.stack(neighbors, dim=0).mean(dim=0)
    return out.view(b, t, p, d)
