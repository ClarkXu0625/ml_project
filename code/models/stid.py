"""STID (Shao et al., CIKM 2022): a strong graph-free MLP baseline.

Each time slice is projected by a 1xT convolution, then learnable node and time
embeddings are added and a stack of residual MLP blocks mixes the channels. No
spatial graph is used -- the model has to learn sensor interactions from the
inputs alone.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _ResidualMLP(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0, expansion: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class STID(nn.Module):
    def __init__(self, num_nodes: int, in_steps: int = 12, out_steps: int = 12, in_dim: int = 6,
                 embed_dim: int = 32, num_blocks: int = 2, dropout: float = 0.1,
                 time_of_day_size: int = 288, day_of_week_size: int = 7, seed: int = 0):
        super().__init__()
        self.num_nodes, self.in_steps, self.out_steps = num_nodes, in_steps, out_steps
        self.input_proj = nn.Conv2d(in_dim, embed_dim, kernel_size=(1, in_steps))
        self.node_emb = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.05)
        self.tod_emb = nn.Parameter(torch.randn(time_of_day_size, embed_dim) * 0.05)
        self.dow_emb = nn.Parameter(torch.randn(day_of_week_size, embed_dim) * 0.05)
        self.blocks = nn.ModuleList([_ResidualMLP(embed_dim, dropout) for _ in range(num_blocks)])
        self.output_proj = nn.Linear(embed_dim, out_steps)

    def forward(self, x, t=None, y=None):
        b, steps, n, f = x.shape
        z = x.permute(0, 3, 2, 1)                 # (B, F, N, T)
        z = self.input_proj(z).squeeze(-1)        # (B, d, N)
        z = z.permute(0, 2, 1)                    # (B, N, d)
        z = z + self.node_emb.unsqueeze(0)
        if t is not None:
            tod = t[:, -1, 0].clamp(0, self.tod_emb.size(0) - 1)
            dow = t[:, -1, 1].clamp(0, self.dow_emb.size(0) - 1)
            z = z + self.tod_emb[tod].unsqueeze(1) + self.dow_emb[dow].unsqueeze(1)
        for block in self.blocks:
            z = block(z)
        out = self.output_proj(z)                 # (B, N, H)
        return out.permute(0, 2, 1)               # (B, H, N)
