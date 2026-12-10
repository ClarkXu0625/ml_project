"""Graph WaveNet (Wu et al., IJCAI 2019) with switchable graph sources.

The layer structure follows the reference implementation (nnzhan/Graph-WaveNet):
dilated gated temporal convolutions, diffusion convolution with K=2 powers of
each support, parameterised skip connections and a BN after every residual add.

``graph_mode`` controls which adjacency the diffusion layers see; this is the
central ablation of the project:

  road     : only the fixed road-network graph (published default)
  learned  : only the self-learned adaptive adjacency, no road graph at all
  both     : road graph + adaptive adjacency
  random   : only a fixed, unweighted random graph whose density is the road graph's
             density *including* its diagonal (so ~13% more off-diagonal edges)
  random_matched : only a fixed random graph with exactly the road graph's number of
             off-diagonal edges, carrying a random permutation of the road graph's
             edge weights and the road graph's diagonal (follow-up control)
  rewireXX : the road graph with XX% of its off-diagonal edges (with their weights)
             moved to random positions that are not road edges; XX in REWIRE_LEVELS.
             Between road (0%) and random_matched (100%) (follow-up control)
  identity : "no spatial mixing" control matched to road/random: the same diffusion
             layers, parameter count, initialisation and dropout (two supports), but
             both supports are the identity, so every sensor only sees itself.
             (Its function class equals "none": the diffusion conv then just maps
             five copies of x through a 1x1 conv.)
  none     : graph convolution switched off entirely (1x1 conv path; fewer parameters)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

REWIRE_LEVELS = (10, 25, 50)
GRAPH_MODES = ("road", "learned", "both", "random", "random_matched", "identity", "none") + \
    tuple(f"rewire{k}" for k in REWIRE_LEVELS)


def random_walk_matrix(a: torch.Tensor, self_loops: bool = True) -> torch.Tensor:
    """P = D^{-1} (A + I): the random-walk transition matrix used by DCRNN/GWN."""
    if self_loops:
        a = a + torch.eye(a.size(0), device=a.device, dtype=a.dtype)
    d = a.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return a / d


def matched_random_graph(adj: torch.Tensor, seed: int) -> torch.Tensor:
    """Random graph with the road graph's edge count, weights and diagonal.

    The off-diagonal non-zeros of ``adj`` are moved to uniformly random
    off-diagonal positions (sampled without replacement) and their weights are
    shuffled; the diagonal is copied unchanged, so after ``random_walk_matrix``
    the only difference from the road graph is *where* the edges are.
    """
    n = adj.size(0)
    off = ~torch.eye(n, dtype=torch.bool)
    weights = adj[off & (adj > 0)]
    g = torch.Generator().manual_seed(seed)
    cand = off.flatten().nonzero().squeeze(1)              # flat off-diagonal positions
    pos = cand[torch.randperm(cand.numel(), generator=g)[:weights.numel()]]
    w = weights[torch.randperm(weights.numel(), generator=g)]
    rnd = torch.zeros(n * n, dtype=adj.dtype)
    rnd[pos] = w
    rnd = rnd.view(n, n)
    rnd = rnd + torch.diag(torch.diagonal(adj))
    return rnd


def rewired_road_graph(adj: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    """Road graph with a fraction ``frac`` of its off-diagonal edges rewired.

    ``round(frac * E)`` of the E off-diagonal edges are picked at random and moved,
    each keeping its weight, to distinct random off-diagonal positions that are not
    road edges. The rest of the road graph and its diagonal are kept, so the edge
    count and the weight distribution do not change.
    """
    n = adj.size(0)
    off = ~torch.eye(n, dtype=torch.bool)
    is_edge = (adj > 0).flatten()
    offf = off.flatten()
    edges = (offf & is_edge).nonzero().squeeze(1)
    empty = (offf & ~is_edge).nonzero().squeeze(1)
    k = int(round(frac * edges.numel()))
    g = torch.Generator().manual_seed(seed)
    move = edges[torch.randperm(edges.numel(), generator=g)[:k]]
    dest = empty[torch.randperm(empty.numel(), generator=g)[:k]]
    flat = adj.flatten().clone()
    w = flat[move].clone()
    flat[move] = 0
    flat[dest] = w
    return flat.view(n, n)


def static_graph(adj: torch.Tensor, mode: str, seed: int) -> torch.Tensor:
    """Fixed adjacency used by STGCN/DCRNN for the graph controls.

    road: unchanged; random_matched / rewireXX: as for Graph WaveNet; identity: only
    the diagonal is kept, so after the models' own normalisation every sensor sees
    only itself (DCRNN supports become I; the STGCN Laplacian becomes 0).
    """
    adj = adj.float().clone()
    if mode == "road":
        return adj
    if mode == "random_matched":
        return matched_random_graph(adj, seed)
    if mode.startswith("rewire") and mode in GRAPH_MODES:
        return rewired_road_graph(adj, int(mode[len("rewire"):]) / 100.0, seed)
    if mode == "identity":
        return torch.diag(torch.diagonal(adj))
    raise ValueError(f"graph mode {mode!r} is not available for fixed-graph models")


class _DiffusionConv(nn.Module):
    """Diffusion convolution: sum over K powers of each support + linear map."""

    def __init__(self, c_in: int, c_out: int, support_len: int, order: int = 2, dropout: float = 0.3):
        super().__init__()
        self.order = order
        self.mlp = nn.Conv2d((order * support_len + 1) * c_in, c_out, kernel_size=(1, 1))
        self.dropout = dropout

    @staticmethod
    def _hop(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N, T), a: (N, N) -> (B, C, N, T)
        return torch.einsum("ncvl,vw->ncwl", x, a).contiguous()

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for a in supports:
            h = self._hop(x, a)
            out.append(h)
            for _ in range(2, self.order + 1):
                h = self._hop(h, a)
                out.append(h)
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes: int, in_steps: int = 12, out_steps: int = 12, in_dim: int = 6,
                 adj: torch.Tensor | None = None, seed: int = 0, graph_mode: str = "road",
                 residual_channels: int = 32, dilation_channels: int = 32,
                 skip_channels: int = 256, end_channels: int = 512,
                 kernel_size: int = 2, blocks: int = 4, layers: int = 2,
                 dropout: float = 0.3, use_bn: bool = True):
        super().__init__()
        if graph_mode not in GRAPH_MODES:
            raise ValueError(f"graph_mode must be one of {GRAPH_MODES}")
        self.num_nodes, self.in_steps, self.out_steps = num_nodes, in_steps, out_steps
        self.graph_mode = graph_mode
        self.kernel_size, self.blocks, self.layers = kernel_size, blocks, layers
        self.gcn_bool = graph_mode != "none"
        self.addaptadj = graph_mode in ("learned", "both")
        self.use_bn = use_bn

        if adj is None:
            adj = torch.eye(num_nodes)
        adj = adj.float().clone()
        static: list[torch.Tensor] = []
        if graph_mode in ("road", "both"):
            p = random_walk_matrix(adj, self_loops=True)
            static = [p, p.t()]
        elif graph_mode == "random":
            density = float((adj > 0).float().mean().item()) or 0.05
            g = torch.Generator().manual_seed(seed)
            rnd = (torch.rand(num_nodes, num_nodes, generator=g) < density).float()
            rnd = rnd * (1.0 - torch.eye(num_nodes))
            p = random_walk_matrix(rnd, self_loops=True)
            static = [p, p.t()]
        elif graph_mode == "random_matched":
            p = random_walk_matrix(matched_random_graph(adj, seed), self_loops=True)
            static = [p, p.t()]
        elif graph_mode.startswith("rewire"):
            p = random_walk_matrix(static_graph(adj, graph_mode, seed), self_loops=True)
            static = [p, p.t()]
        elif graph_mode == "identity":
            eye = torch.eye(num_nodes)
            static = [eye, eye.clone()]
        if static:
            self.register_buffer("static_supports", torch.stack(static), persistent=False)
        self.supports_len = len(static) + (1 if self.addaptadj else 0)
        if self.addaptadj:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10) * 0.1)
            self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes) * 0.1)

        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.graph_convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dilations = []

        receptive_field = 1
        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for l in range(layers):
                self.dilations.append(new_dilation)
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))
                self.residual_convs.append(nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1)))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1)))
                self.bns.append(nn.BatchNorm2d(residual_channels) if use_bn else nn.Identity())
                if self.gcn_bool:
                    self.graph_convs.append(_DiffusionConv(dilation_channels, residual_channels,
                                                           support_len=self.supports_len, order=2,
                                                           dropout=dropout))
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
        self.receptive_field = receptive_field

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, out_steps, kernel_size=(1, 1))

    # ------------------------------------------------------------------
    def _supports(self) -> list[torch.Tensor]:
        supports = []
        if hasattr(self, "static_supports"):
            supports += [s for s in self.static_supports]
        if self.addaptadj:
            adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)
            supports.append(adp)
        return supports

    def forward(self, x, t=None, y=None):
        x = x.permute(0, 3, 2, 1)                        # (B, F, N, T)
        in_len = x.size(3)
        if in_len < self.receptive_field:
            x = F.pad(x, (self.receptive_field - in_len, 0, 0, 0))
        x = self.start_conv(x)
        supports = self._supports() if self.gcn_bool else None

        skip = None
        for i in range(self.blocks * self.layers):
            residual = x
            fil = torch.tanh(self.filter_convs[i](residual))
            gate = torch.sigmoid(self.gate_convs[i](residual))
            x = fil * gate

            s = self.skip_convs[i](x)
            if skip is None:
                skip = s
            else:
                skip = skip[:, :, :, -s.size(3):] + s

            if self.gcn_bool:
                x = self.graph_convs[i](x, supports)
            else:
                x = self.residual_convs[i](x)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bns[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)                           # (B, H, N, 1)
        return x.squeeze(-1)
