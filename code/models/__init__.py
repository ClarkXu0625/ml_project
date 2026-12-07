"""Model registry.

Container for the forecasting models compared in this project. Every model takes
``x`` of shape (B, T, N, F) and returns (B, H, N); ``t`` holds integer time
indices (B, T, 2) and is only used by the embedding based models.
"""
from __future__ import annotations

import torch

ADAPTIVE_MODELS = {"gwn"}


def build_model(name: str, num_nodes: int, in_steps: int = 12, out_steps: int = 12,
                in_dim: int = 6, adj: torch.Tensor | None = None, seed: int = 0, **kwargs):
    if name == "lstm":
        from models.lstm import LSTMForecaster

        return LSTMForecaster(num_nodes, in_steps, out_steps, in_dim, seed=seed, **kwargs)
    if name == "dlinear":
        from models.dlinear import DLinear

        return DLinear(num_nodes, in_steps, out_steps, in_dim, seed=seed, **kwargs)
    if name in ("stid", "stid_compact"):
        from models.stid import STID

        return STID(num_nodes, in_steps, out_steps, in_dim, seed=seed, **kwargs)
    if name == "gwn":
        from models.gwn import GraphWaveNet

        return GraphWaveNet(num_nodes, in_steps, out_steps, in_dim, adj=adj, seed=seed, **kwargs)
    if name == "stgcn":
        from models.stgcn import STGCN

        return STGCN(num_nodes, in_steps, out_steps, in_dim, adj=adj, seed=seed, **kwargs)
    if name == "dcrnn":
        from models.dcrnn import DCRNN

        return DCRNN(num_nodes, in_steps, out_steps, in_dim, adj=adj, seed=seed, **kwargs)
    raise ValueError(f"unknown model: {name}")
