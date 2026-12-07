"""STID (Shao et al., CIKM 2022): a strong graph-free MLP baseline.

Each time slice is projected by a 1xT convolution (the "time series embedding"),
learnable node, time-of-day and day-of-week embeddings are attached and a stack
of residual MLP blocks mixes the channels. No spatial graph is used -- the model
has to learn sensor interactions from the inputs alone.

Two variants:
  fusion="concat" (published): the four 32-d embeddings are concatenated into a
      128-d hidden vector, followed by 3 residual MLP layers (hidden -> hidden)
      with dropout 0.15, as in the reference implementation (zezhishao/STID).
  fusion="add" (our compact version, registered as ``stid_compact``): the
      embeddings are summed into a single 32-d vector, 2 residual blocks with a
      2x expansion.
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
                 time_of_day_size: int = 288, day_of_week_size: int = 7, seed: int = 0,
                 fusion: str = "add", expansion: int = 2):
        super().__init__()
        if fusion not in ("add", "concat"):
            raise ValueError("fusion must be 'add' or 'concat'")
        self.num_nodes, self.in_steps, self.out_steps = num_nodes, in_steps, out_steps
        self.fusion = fusion
        self.input_proj = nn.Conv2d(in_dim, embed_dim, kernel_size=(1, in_steps))
        self.node_emb = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.05)
        self.tod_emb = nn.Parameter(torch.randn(time_of_day_size, embed_dim) * 0.05)
        self.dow_emb = nn.Parameter(torch.randn(day_of_week_size, embed_dim) * 0.05)
        hidden = embed_dim * 4 if fusion == "concat" else embed_dim
        self.blocks = nn.ModuleList([_ResidualMLP(hidden, dropout, expansion)
                                     for _ in range(num_blocks)])
        self.output_proj = nn.Linear(hidden, out_steps)

    def forward(self, x, t=None, y=None):
        b, steps, n, f = x.shape
        z = x.permute(0, 3, 2, 1)                 # (B, F, N, T)
        z = self.input_proj(z).squeeze(-1)        # (B, d, N)
        z = z.permute(0, 2, 1)                    # (B, N, d)
        node = self.node_emb.unsqueeze(0).expand(b, -1, -1)
        if t is not None:
            tod_i = t[:, -1, 0].clamp(0, self.tod_emb.size(0) - 1)
            dow_i = t[:, -1, 1].clamp(0, self.dow_emb.size(0) - 1)
            tod = self.tod_emb[tod_i].unsqueeze(1).expand(-1, n, -1)
            dow = self.dow_emb[dow_i].unsqueeze(1).expand(-1, n, -1)
        else:
            tod = dow = torch.zeros_like(z)
        if self.fusion == "concat":
            z = torch.cat([z, node, tod, dow], dim=-1)   # (B, N, 4d)
        else:
            z = z + node + tod + dow
        for block in self.blocks:
            z = block(z)
        out = self.output_proj(z)                 # (B, N, H)
        return out.permute(0, 2, 1)               # (B, H, N)
