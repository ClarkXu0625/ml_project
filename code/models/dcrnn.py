"""DCRNN: Diffusion Convolutional Recurrent Neural Network.

Re-implementation of Li et al., "Diffusion Convolutional Recurrent Neural
Network: Data-Driven Traffic Forecasting", ICLR 2018.

Trainer interface
-----------------
    model = DCRNN(num_nodes, in_steps=12, out_steps=12, in_dim=6,
                  adj=adj, seed=0, hidden=64, num_layers=2,
                  dropout=0.0, teacher_forcing=0.5)
    out = model(x, t=None, y=None)
    # x:   (B, in_steps, num_nodes, in_dim) float32
    # y:   (B, out_steps, num_nodes) float32 or None
    # out: (B, out_steps, num_nodes) float32

``y`` is only used for teacher forcing while the module is in training mode.
At evaluation time (``model.eval()``) the decoder is fully autoregressive.
``t`` is accepted for API compatibility and ignored.

Graph convolution
-----------------
For a directed adjacency ``A`` the support set is::

    P = D^{-1} (A + I)
    supports = [P, P^T]

With node-major features ``X`` of shape ``(B, N, C)`` the spatial operation is
the diffusion convolution::

    sum_k (supports[k] @ X) @ W_k

using dense ``(N, N)`` supports.  This is the node-major counterpart of the
paper's feature-major diffusion convolution.  A DCGRU cell uses this operation
for both the input and recurrent terms of its reset, update, and candidate
gates.
"""
from __future__ import annotations

import torch
import torch.nn as nn


__all__ = ["DCGRUCell", "DCRNN"]


def _build_supports(adj: torch.Tensor) -> torch.Tensor:
    """Return the (2, N, N) DCRNN support set ``[P, P^T]``."""
    n = adj.shape[0]
    eye = torch.eye(n, dtype=adj.dtype, device=adj.device)
    a_hat = adj + eye
    # P = D^{-1} A_hat.  The self-loop guarantees a strictly positive degree.
    degree = a_hat.sum(dim=1, keepdim=True).clamp_min(1e-12)
    p = a_hat / degree
    return torch.stack((p, p.transpose(0, 1)), dim=0)


class DCGRUCell(nn.Module):
    """One DCGRU layer with a dense graph support set.

    Gate order is ``[reset, update, candidate]``.  For each gate the input and
    recurrent terms are separately diffusion-convolved over all supports::

        r = sigmoid(D_x(X) + D_h(H) + b_r)
        u = sigmoid(D_x(X) + D_h(H) + b_u)
        c = tanh(D_x(X) + r * D_h(H) + b_c)
        H' = u * H + (1 - u) * c

    where ``D_x(X) = sum_k (supports[k] @ X) @ W_x[k]`` and similarly for H.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_supports: int = 2) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_supports = num_supports

        # The three gates are packed along the output dimension as [r, u, c].
        # (K, C_in, 3*C_hidden) and (K, C_hidden, 3*C_hidden).
        self.weight_x = nn.Parameter(torch.empty(num_supports, input_dim, 3 * hidden_dim))
        self.weight_h = nn.Parameter(torch.empty(num_supports, hidden_dim, 3 * hidden_dim))
        # One bias per gate, shared by the input and recurrent convolutions.
        self.bias = nn.Parameter(torch.zeros(3 * hidden_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for k in range(self.num_supports):
            nn.init.xavier_uniform_(self.weight_x[k])
            nn.init.xavier_uniform_(self.weight_h[k])
        nn.init.zeros_(self.bias)

    @staticmethod
    def _support_products(x: torch.Tensor,
                          supports: torch.Tensor) -> list[torch.Tensor]:
        """Return ``[supports[k] @ x]`` for every support (node aggregation)."""
        return [torch.matmul(support, x) for support in supports]

    @staticmethod
    def _mix(terms: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
        """Mix aggregated node features: ``sum_k terms[k] @ weights[k]``.

        terms:   list of (B, N, C_in)
        weights: (K, C_in, 3*C_hidden)
        returns: (B, N, 3*C_hidden) with gates packed as [r, u, c]
        """
        out = terms[0].new_zeros(terms[0].shape[0], terms[0].shape[1],
                                 weights.shape[-1])
        for k, term in enumerate(terms):
            out = out + torch.matmul(term, weights[k])
        return out

    def forward(self, x: torch.Tensor, h: torch.Tensor,
                supports: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=h.dtype)
        # Node aggregation is shared by the three gates of a cell.
        x_terms = self._support_products(x, supports)
        h_terms = self._support_products(h, supports)

        x_all = self._mix(x_terms, self.weight_x)
        h_all = self._mix(h_terms, self.weight_h)
        x_r, x_u, x_c = x_all.split(self.hidden_dim, dim=-1)
        h_r, h_u, h_c = h_all.split(self.hidden_dim, dim=-1)
        b_r, b_u, b_c = self.bias.split(self.hidden_dim, dim=0)

        r = torch.sigmoid(x_r + h_r + b_r)
        u = torch.sigmoid(x_u + h_u + b_u)
        c = torch.tanh(x_c + r * h_c + b_c)

        return u * h + (1.0 - u) * c


class DCRNN(nn.Module):
    """Encoder-decoder DCRNN with two stacked DCGRU layers by default."""

    def __init__(self, num_nodes: int, in_steps: int = 12, out_steps: int = 12,
                 in_dim: int = 6, adj: torch.Tensor | None = None, seed: int = 0,
                 hidden: int = 64, num_layers: int = 2, dropout: float = 0.0,
                 teacher_forcing: float = 0.5) -> None:
        super().__init__()
        if num_nodes <= 0:
            raise ValueError("num_nodes must be positive")
        if in_steps <= 0 or out_steps <= 0:
            raise ValueError("in_steps and out_steps must be positive")
        if in_dim <= 0:
            raise ValueError("in_dim must be positive")
        if hidden <= 0:
            raise ValueError("hidden must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        if not 0.0 <= teacher_forcing <= 1.0:
            raise ValueError("teacher_forcing must be in [0, 1]")

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.in_dim = in_dim
        self.hidden = hidden
        self.num_layers = num_layers
        self.teacher_forcing = float(teacher_forcing)

        # ---- Fixed graph structure (never trained) -------------------------
        if adj is None:
            adj = torch.eye(num_nodes, dtype=torch.float32)
        else:
            if not isinstance(adj, torch.Tensor):
                adj = torch.as_tensor(adj, dtype=torch.float32)
            adj = adj.detach().to(device="cpu", dtype=torch.float32).clone()
            if adj.ndim != 2 or adj.shape != (num_nodes, num_nodes):
                raise ValueError(
                    f"adj must have shape ({num_nodes}, {num_nodes}), got {tuple(adj.shape)}"
                )
            adj = torch.nan_to_num(adj, nan=0.0, posinf=0.0, neginf=0.0).clamp_min_(0.0)

        supports = _build_supports(adj)
        self.register_buffer("adj", adj, persistent=True)
        # Derived from adj; rebuilt whenever a new model is constructed.
        self.register_buffer("supports", supports, persistent=False)
        self.num_supports = supports.shape[0]

        # ---- Trainable recurrent stacks ------------------------------------
        # Keep the caller's global RNG untouched while making init reproducible.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder_cells = nn.ModuleList(
                DCGRUCell(in_dim if layer == 0 else hidden, hidden, self.num_supports)
                for layer in range(num_layers)
            )
            self.decoder_cells = nn.ModuleList(
                DCGRUCell(in_dim if layer == 0 else hidden, hidden, self.num_supports)
                for layer in range(num_layers)
            )
            self.input_projection = nn.Linear(1, in_dim)
            self.output_projection = nn.Linear(hidden, 1)

        self.dropout = nn.Dropout(float(dropout))

    def _encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        b, _, n, _ = x.shape
        states = [x.new_zeros(b, n, self.hidden) for _ in range(self.num_layers)]
        for step in range(self.in_steps):
            inp = x[:, step]
            for layer, cell in enumerate(self.encoder_cells):
                inp = self.dropout(inp)
                states[layer] = cell(inp, states[layer], self.supports)
                inp = states[layer]
        return states

    def _decode(self, last_observed: torch.Tensor, initial_states: list[torch.Tensor],
                y: torch.Tensor | None) -> torch.Tensor:
        b = last_observed.shape[0]
        states = [state.clone() for state in initial_states]
        # First decoder input is the last observed speed (channel 0).
        prev = last_observed.unsqueeze(-1)  # (B, N, 1)
        outputs: list[torch.Tensor] = []

        for step in range(self.out_steps):
            inp = self.input_projection(prev)
            for layer, cell in enumerate(self.decoder_cells):
                inp = self.dropout(inp)
                states[layer] = cell(inp, states[layer], self.supports)
                inp = states[layer]

            pred = self.output_projection(inp).squeeze(-1)  # (B, N)
            outputs.append(pred)

            if step + 1 == self.out_steps:
                continue

            if self.training and y is not None and self.teacher_forcing > 0.0:
                # Per-sample teacher forcing: use ground truth for a random
                # subset of the batch, otherwise feed back the prediction.
                use_truth = (
                    torch.rand(b, 1, 1, device=prev.device, dtype=prev.dtype)
                    < self.teacher_forcing
                )
                prev = torch.where(use_truth, y[:, step].unsqueeze(-1),
                                   pred.unsqueeze(-1))
            else:
                prev = pred.unsqueeze(-1)

        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None,
                y: torch.Tensor | None = None) -> torch.Tensor:
        """Run the encoder-decoder.

        x: (B, in_steps, num_nodes, in_dim) float32
        y: (B, out_steps, num_nodes) float32 or None.  Only used for teacher
           forcing in training mode; ignored at eval time.
        """
        if x.dim() != 4:
            raise ValueError(f"x must be 4-D (B, T, N, F), got shape {tuple(x.shape)}")
        b, steps, n, f = x.shape
        if steps != self.in_steps:
            raise ValueError(f"expected {self.in_steps} input steps, got {steps}")
        if n != self.num_nodes:
            raise ValueError(f"expected {self.num_nodes} nodes, got {n}")
        if f != self.in_dim:
            raise ValueError(f"expected {self.in_dim} input features, got {f}")
        if y is not None and tuple(y.shape) != (b, self.out_steps, n):
            raise ValueError(
                f"y must have shape {(b, self.out_steps, n)}, got {tuple(y.shape)}"
            )

        x = x.to(dtype=self.adj.dtype)
        if y is not None:
            y = y.to(device=x.device, dtype=x.dtype)

        encoded = self._encode(x)
        last_observed = x[:, -1, :, 0]
        return self._decode(last_observed, encoded, y)


# ---------------------------------------------------------------------------
# Self-test: shapes, finite outputs, gradients in both training modes.
# ---------------------------------------------------------------------------
def _check_parameter_grads(model: nn.Module) -> int:
    missing: list[str] = []
    nonfinite: list[str] = []
    grad_abs_sum = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            missing.append(name)
            continue
        if not torch.isfinite(param.grad).all():
            nonfinite.append(name)
        grad_abs_sum += float(param.grad.detach().abs().sum())
    assert not missing, f"parameters without gradients: {missing}"
    assert not nonfinite, f"non-finite gradients: {nonfinite}"
    assert grad_abs_sum > 0.0, "all parameter gradients are zero"
    return len(missing)


if __name__ == "__main__":
    torch.manual_seed(0)
    nodes, batch, in_steps, out_steps, in_dim = 207, 4, 12, 12, 6

    # Random directed graph with a self-loop on every node; non-negative.
    adj = (torch.rand(nodes, nodes) < 0.05).float()
    adj = adj + torch.eye(nodes, dtype=torch.float32)

    net = DCRNN(nodes, in_steps=in_steps, out_steps=out_steps, in_dim=in_dim,
                adj=adj, seed=0, hidden=64, num_layers=2, dropout=0.0,
                teacher_forcing=0.5)
    num_params = sum(p.numel() for p in net.parameters())
    print(f"Total parameters: {num_params:,} ({num_params / 1e6:.3f}M)")
    assert num_params < 1_000_000, "parameter budget exceeded"
    print(f"adj buffer shape: {tuple(net.adj.shape)}, supports: {tuple(net.supports.shape)}")

    x = torch.randn(batch, in_steps, nodes, in_dim)
    y = torch.randn(batch, out_steps, nodes)

    # ---- training mode: teacher forcing on (y provided) -------------------
    net.train()
    out_train = net(x, t=None, y=y)
    print(f"train mode (y provided) output shape: {tuple(out_train.shape)}")
    assert tuple(out_train.shape) == (batch, out_steps, nodes)
    assert torch.isfinite(out_train).all(), "training output contains NaN/Inf"
    loss_train = out_train.pow(2).mean()
    loss_train.backward()
    _check_parameter_grads(net)
    print("train mode backward: all parameter gradients present and finite")

    # ---- eval mode: fully autoregressive (y=None) -------------------------
    net.zero_grad(set_to_none=True)
    net.eval()
    out_eval = net(x, t=None, y=None)
    print(f"eval mode (y=None) output shape: {tuple(out_eval.shape)}")
    assert tuple(out_eval.shape) == (batch, out_steps, nodes)
    assert torch.isfinite(out_eval).all(), "eval output contains NaN/Inf"
    loss_eval = out_eval.pow(2).mean()
    loss_eval.backward()
    _check_parameter_grads(net)
    print("eval mode backward: all parameter gradients present and finite")

    print("OK")
