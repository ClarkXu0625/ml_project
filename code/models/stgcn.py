"""STGCN: Spatio-Temporal Graph Convolutional Network.

Re-implementation of Yu, Yin & Zhu, "Spatio-Temporal Graph Convolutional
Networks: A Deep Learning Framework for Traffic Forecasting", IJCAI 2018.

Fixed interface used by the trainer:

    model = STGCN(num_nodes, in_steps=12, out_steps=12, in_dim=6,
                  adj=adj, seed=0, channels=(64, 64), kernel_size=3,
                  cheb_k=3, dropout=0.1)
    out = model(x, t=None, y=None)
    # x:   (B, in_steps, num_nodes, in_dim) float32
    # out: (B, out_steps, num_nodes) float32

Design notes
------------
* Graph: Chebyshev polynomial of order K-1 (K = 3 by default) on the
  symmetric normalised Laplacian.  The adjacency buffer is derived in
  ``__init__`` and stored as a non-trainable buffer.
* Temporal axis: 1-D convolution along time (kernel (k, 1)) producing 2*C
  channels, gated with a GLU (``a * sigmoid(b)``).
* Each ST-Conv block is temporal GLU -> Chebyshev graph conv -> temporal GLU,
  followed by a residual connection and LayerNorm over the channel axis.
  Valid (unpadded) convolutions shrink the time axis; the residual is sliced to
  the surviving time steps, and the output head only reads the *last* time step
  (``(B, C, 1, N)``) and maps it to ``out_steps``: the time axis of the encoder
  is never conflated with the forecast horizon.
* ``t`` (int64 time indices) and ``y`` (teacher-forcing targets) are accepted
  for API compatibility and intentionally ignored.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Graph convolution
# ---------------------------------------------------------------------------
def build_chebyshev_laplacian(adj: torch.Tensor) -> torch.Tensor:
    """Return the Chebyshev-ready Laplacian ``L = I - D_hat^-1/2 A_hat D_hat^-1/2``.

    A_hat = (adj + adj.T) + I,  D_hat_ii = sum_j A_hat_ij.
    """
    n = adj.shape[0]
    eye = torch.eye(n, dtype=adj.dtype, device=adj.device)
    # Symmetrise the (directed) adjacency, then add self-loops.
    a_hat = adj + adj.transpose(0, 1) + eye
    deg = a_hat.sum(dim=1)
    d_inv_sqrt = deg.clamp(min=1e-6).pow(-0.5)
    a_norm = d_inv_sqrt.unsqueeze(0) * a_hat * d_inv_sqrt.unsqueeze(1)
    return eye - a_norm


class ChebGraphConv(nn.Module):
    """Chebyshev spectral graph convolution (K learnable terms).

    Input  (B, C_in, T, N) -> output (B, C_out, T, N).
    ``y = sum_k W_k @ (T_k x)`` with T_0 = I, T_1 = L,
    T_k = 2 L T_{k-1} - T_{k-2}.
    """

    def __init__(self, c_in: int, c_out: int, cheb_k: int = 3) -> None:
        super().__init__()
        self.cheb_k = cheb_k
        # (K, C_in, C_out): one linear map per Chebyshev order.
        self.weight = nn.Parameter(torch.empty(cheb_k, c_in, c_out))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, laplacian: torch.Tensor) -> torch.Tensor:
        b, c_in, t, n = x.shape
        # Flatten batch/time so that the (N, N) Laplacian multiplies node features.
        xf = x.permute(0, 2, 3, 1).reshape(b * t, n, c_in)

        cheb = [xf]
        if self.cheb_k > 1:
            t1 = torch.matmul(laplacian, xf)  # L x
            cheb.append(t1)
            for _ in range(2, self.cheb_k):
                t_next = 2.0 * torch.matmul(laplacian, cheb[-1]) - cheb[-2]
                cheb.append(t_next)

        tx = torch.stack(cheb, dim=-1)                      # (B*T, N, C_in, K)
        out = torch.einsum("bnck,kco->bno", tx, self.weight)  # (B*T, N, C_out)
        return out.reshape(b, t, n, -1).permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------
# Temporal convolution with gated linear unit
# ---------------------------------------------------------------------------
class TemporalGLU(nn.Module):
    """Temporal conv (kernel (k, 1), valid) + GLU: ``a * sigmoid(b)``.

    (B, C_in, T, N) -> (B, C_out, T - (k - 1), N).
    """

    def __init__(self, c_in: int, c_out: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(c_in, 2 * c_out, kernel_size=(kernel_size, 1), bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        a, b = h.chunk(2, dim=1)
        return a * torch.sigmoid(b)


# ---------------------------------------------------------------------------
# ST-Conv block
# ---------------------------------------------------------------------------
class STConvBlock(nn.Module):
    """Temporal GLU -> Chebyshev graph conv -> temporal GLU -> residual + LayerNorm."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, cheb_k: int,
                 dropout: float) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.temporal1 = TemporalGLU(c_in, c_out, kernel_size)
        self.graph_conv = ChebGraphConv(c_out, c_out, cheb_k)
        self.temporal2 = TemporalGLU(c_out, c_out, kernel_size)
        # Residual path: match channels with 1x1 conv and slice the time axis.
        self.residual = nn.Conv2d(c_in, c_out, kernel_size=(1, 1))
        # LayerNorm over the channel axis of (B, T, N, C) == per time step and
        # per node over channels (GroupNorm(1, C) would normalise over T and N
        # too; LayerNorm(C) is the reference-free choice used here).
        self.norm = nn.LayerNorm(c_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, laplacian: torch.Tensor) -> torch.Tensor:
        h = self.temporal1(x)
        h = self.graph_conv(h, laplacian)
        h = self.dropout(h)
        h = self.temporal2(h)

        shrink = 2 * (self.kernel_size - 1)  # two valid temporal convs
        res = self.residual(x[:, :, shrink:, :]) if shrink else self.residual(x)
        h = h + res

        h = self.norm(h.permute(0, 2, 3, 1))  # (B, T, N, C)
        return h.permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class STGCN(nn.Module):
    """STGCN baseline for traffic speed forecasting.

    Args:
        num_nodes: number of graph nodes N.
        in_steps: input history length T.
        out_steps: forecast horizon H.
        in_dim: number of input channels F (channel 0 is the speed).
        adj: (N, N) non-negative dense float32 adjacency (directed, unnormalised).
            ``None`` means identity, i.e. no spatial message passing.
        seed: seed used for the module's parameter initialisation draws.
        channels: (C_input, C_block): width of the input conv and of both
            stacked ST-Conv blocks.
        kernel_size: temporal conv kernel size.
        cheb_k: number of Chebyshev terms (K).
        dropout: dropout probability inside the ST-Conv blocks.
    """

    def __init__(
        self,
        num_nodes: int,
        in_steps: int = 12,
        out_steps: int = 12,
        in_dim: int = 6,
        adj: torch.Tensor | None = None,
        seed: int = 0,
        channels: tuple = (64, 64),
        kernel_size: int = 3,
        cheb_k: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.in_steps = int(in_steps)
        self.out_steps = int(out_steps)
        self.in_dim = int(in_dim)

        if adj is None:
            adj = torch.eye(self.num_nodes, dtype=torch.float32)
        elif adj.shape != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"adj shape {tuple(adj.shape)} != (num_nodes, num_nodes) = "
                f"({self.num_nodes}, {self.num_nodes})"
            )
        # Non-trainable graph buffers (moved with .to(device) / .half() etc.).
        self.register_buffer("adj", adj.detach().float(), persistent=False)
        self.register_buffer(
            "laplacian", build_chebyshev_laplacian(adj.detach().float()),
            persistent=False,
        )

        c_first = int(channels[0])
        # ST-Conv block width: the paper stacks two ST-Conv blocks; the second
        # entry of `channels` is the width of both blocks.
        c_block = int(channels[1]) if len(channels) > 1 else c_first

        # Deterministic init regardless of the process-wide RNG state: all
        # parameter-drawing modules are built inside the seeded RNG fork, and
        # the ambient RNG state is restored on exit.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)

            self.input_conv = nn.Conv2d(in_dim, c_first, kernel_size=(1, 1))

            # Two ST-Conv blocks, as in the reference architecture.
            blocks = []
            c_prev = c_first
            for _ in range(2):
                blocks.append(STConvBlock(c_prev, c_block, kernel_size, cheb_k, dropout))
                c_prev = c_block

            # Output head: one time step (B, C, 1, N) -> (B, out_steps, 1, N).
            self.head = nn.Conv2d(c_block, out_steps, kernel_size=(1, 1))

        self.blocks = nn.ModuleList(blocks)

        shrink = 2 * len(blocks) * (kernel_size - 1)
        self._min_in_steps = shrink + 1
        if self.in_steps < self._min_in_steps:
            raise ValueError(
                f"in_steps={self.in_steps} too short: the {len(blocks)} ST-Conv "
                f"blocks with kernel_size={kernel_size} shrink the time axis by "
                f"{shrink}, so at least {self._min_in_steps} input steps are needed."
            )

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None,
                y: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, in_steps, N, in_dim) -> (B, out_steps, N).

        ``t`` and ``y`` are accepted for interface compatibility and ignored
        (STGCN is a pure sequence-to-sequence model, no teacher forcing).
        """
        if x.dim() != 4:
            raise ValueError(f"expected x of shape (B, T, N, F), got {tuple(x.shape)}")
        # (B, T, N, F) -> (B, F, T, N): channels-first for the Conv2d stack.
        h = self.input_conv(x.float().permute(0, 3, 1, 2))

        for block in self.blocks:
            h = block(h, self.laplacian.to(dtype=h.dtype))

        h = h[:, :, -1:, :]            # last surviving time step: (B, C, 1, N)
        out = self.head(h)             # (B, out_steps, 1, N)
        return out.squeeze(-2)         # (B, out_steps, N)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    n = 207
    b = 4
    # Sparse random directed adjacency (~5% density) plus self-loops.
    adj = (torch.rand(n, n) < 0.05).float()
    adj = (adj + torch.eye(n)).clamp(min=0.0)

    model = STGCN(num_nodes=n, in_steps=12, out_steps=12, in_dim=6, adj=adj)
    x = torch.randn(b, 12, n, 6)
    t = torch.zeros(b, 12, 2, dtype=torch.int64)
    y = torch.zeros(b, 12, n)

    out = model(x, t, y)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ST-Conv blocks   : {len(model.blocks)} (widths "
          f"{[blk.temporal1.conv.out_channels // 2 for blk in model.blocks]})")
    print(f"adj buffer shape : {tuple(model.adj.shape)}  (trainable={model.adj.requires_grad})")
    print(f"output shape     : {tuple(out.shape)}")
    print(f"output dtype     : {out.dtype}")
    print(f"total parameters : {n_params}  ({n_params / 1e6:.4f} M)")
    print(f"finite output    : {bool(torch.isfinite(out).all())}")

    assert tuple(out.shape) == (b, 12, n), f"bad output shape {tuple(out.shape)}"
    assert len(model.blocks) == 2, f"expected 2 ST-Conv blocks, got {len(model.blocks)}"
    assert out.dtype == torch.float32, f"bad output dtype {out.dtype}"
    assert torch.isfinite(out).all(), "non-finite values in output"
    assert model.adj.requires_grad is False and "adj" not in dict(model.named_parameters())
    assert n_params < 300_000, f"parameter budget exceeded: {n_params}"

    loss = out.mean()
    loss.backward()
    assert loss.requires_grad

    bad = []
    for name, p in model.named_parameters():
        if p.grad is None:
            bad.append(f"{name}: grad is None")
        elif not torch.isfinite(p.grad).all():
            bad.append(f"{name}: non-finite grad")
    if bad:
        raise AssertionError("gradient check failed:\n  " + "\n  ".join(bad))

    n_tensors = sum(1 for _ in model.parameters())
    n_grads = sum(1 for p in model.parameters() if p.grad is not None)
    print(f"gradients checked : {n_grads}/{n_tensors} parameter tensors, "
          f"all present and finite")

    # Smoke tests for the alternate configurations used by the project.
    bay_adj = (torch.rand(325, 325) < 0.05).float() + torch.eye(325)
    bay = STGCN(num_nodes=325, in_steps=12, out_steps=12, in_dim=6, adj=bay_adj)
    out_bay = bay(torch.randn(2, 12, 325, 6))
    assert tuple(out_bay.shape) == (2, 12, 325), tuple(out_bay.shape)
    print(f"PEMS-BAY smoke   : {tuple(out_bay.shape)} "
          f"params={sum(p.numel() for p in bay.parameters())}")

    no_adj = STGCN(num_nodes=207, adj=None)
    assert tuple(no_adj(torch.randn(2, 12, 207, 6)).shape) == (2, 12, 207)
    assert torch.allclose(no_adj.adj, torch.eye(207))
    print("adj=None smoke   : identity adjacency OK")

    print("OK")
