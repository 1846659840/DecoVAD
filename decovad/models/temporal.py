import torch
import torch.nn as nn


class DistanceTemporalModule(nn.Module):
    def __init__(self, dim, ffn_dim=2048, beta=1.0, sigma_t=8.0):
        super().__init__()
        self.beta = beta
        self.sigma_t = sigma_t
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, x):
        # x: [B, T, D]
        b, t, d = x.shape
        kappa = _distance_kernel(t, x.device, x.dtype, self.sigma_t)
        attn = torch.softmax(self.beta * kappa, dim=-1)
        y = torch.matmul(attn, x)
        y = self.ln1(y)
        y = self.ln2(self.ffn(y) + y)
        return y


def _distance_kernel(t, device, dtype, sigma_t):
    idx = torch.arange(t, device=device)
    dist = (idx[None, :] - idx[:, None]).abs().to(dtype)
    kappa = -dist / sigma_t
    return kappa
