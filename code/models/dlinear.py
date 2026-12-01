"""DLinear baseline (Zeng et al., AAAI 2023) adapted to the 12->12 traffic task.

Trend/seasonal decomposition with a moving average, then two linear maps shared
across sensors (channel-independent, no graph, no time covariates).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: (B, N, T) -> trend, same length via edge padding
        pad = (self.kernel_size - 1) // 2
        front = x[:, :, :1].repeat(1, 1, pad)
        end = x[:, :, -1:].repeat(1, 1, self.kernel_size - 1 - pad)
        x = torch.cat([front, x, end], dim=2)
        return self.avg(x)


class DLinear(nn.Module):
    def __init__(self, num_nodes: int, in_steps: int = 12, out_steps: int = 12, in_dim: int = 6,
                 kernel_size: int = 3, seed: int = 0):
        super().__init__()
        self.num_nodes, self.in_steps, self.out_steps = num_nodes, in_steps, out_steps
        self.decomp = _MovingAvg(kernel_size)
        self.linear_trend = nn.Linear(in_steps, out_steps)
        self.linear_seasonal = nn.Linear(in_steps, out_steps)

    def forward(self, x, t=None, y=None):
        v = x[..., 0]                       # (B, T, N)
        v = v.permute(0, 2, 1)              # (B, N, T)
        trend = self.decomp(v)
        seasonal = v - trend
        out = self.linear_trend(trend) + self.linear_seasonal(seasonal)   # (B, N, H)
        return out.permute(0, 2, 1)         # (B, H, N)
