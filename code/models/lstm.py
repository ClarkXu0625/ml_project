"""Node-wise LSTM baseline: encode the past hour, linearly decode the next hour."""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    def __init__(self, num_nodes: int, in_steps: int = 12, out_steps: int = 12, in_dim: int = 6,
                 hidden: int = 64, num_layers: int = 2, dropout: float = 0.1, seed: int = 0):
        super().__init__()
        self.num_nodes, self.in_steps, self.out_steps = num_nodes, in_steps, out_steps
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, out_steps)

    def forward(self, x, t=None, y=None):
        b, steps, n, f = x.shape
        z = x.permute(0, 2, 1, 3).reshape(b * n, steps, f)
        out, _ = self.lstm(z)
        h = out[:, -1]                       # (B*N, hidden)
        pred = self.head(h).view(b, n, self.out_steps).permute(0, 2, 1)
        return pred
