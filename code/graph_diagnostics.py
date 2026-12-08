"""Compare the self-learned adaptive adjacency of Graph WaveNet with the road graph.

This speaks directly to the ablation question: if the learned adjacency carries
little of the road graph's structure yet performs similarly, the *layout* of the
road network is not what the model benefits from.

Outputs results/tables/graph_diagnostics.csv and fig7_learned_vs_road.png.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from common import CKPT_DIR, TABLE_DIR
from datasets import TrafficData
from models.gwn import random_walk_matrix

try:
    from scipy.stats import spearmanr
except Exception:  # scipy is optional
    spearmanr = None


def learned_adjacency(path: str) -> np.ndarray:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    e1 = state["nodevec1"]
    e2 = state["nodevec2"]
    adp = torch.softmax(torch.relu(e1 @ e2), dim=1).numpy()
    return adp.astype(np.float64)


def road_adjacency(data: TrafficData) -> np.ndarray:
    a = torch.from_numpy(data.adj).float()
    p = random_walk_matrix(a, self_loops=True)
    return p.numpy().astype(np.float64)


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Fraction of the top-k edges of `b` that are also in the top-k edges of `a`."""
    n = a.shape[0]
    mask = ~np.eye(n, dtype=bool)
    fa = a[mask]
    fb = b[mask]
    ka = np.argpartition(-fa, k)[:k]
    kb = np.argpartition(-fb, k)[:k]
    return len(set(ka.tolist()) & set(kb.tolist())) / k


def analyse(dataset: str, seeds=(1, 2, 3)) -> pd.DataFrame:
    data = TrafficData(dataset)
    road = road_adjacency(data)
    rows = []
    for mode in ("learned", "both", "learned_mask", "both_mask"):
        for seed in seeds:
            path = os.path.join(CKPT_DIR, f"{dataset}_gwn_{mode}_s{seed}.pt")
            if not os.path.exists(path):
                continue
            adp = learned_adjacency(path)
            acc = float(np.corrcoef(adp.ravel(), road.ravel())[0, 1])
            sp = float(spearmanr(adp.ravel(), road.ravel()).statistic) if spearmanr else float("nan")
            n = road.shape[0]
            off = ~np.eye(n, dtype=bool)
            k = int((road[off] > 0).sum())          # off-diagonal road edges only
            row = {
                "dataset": dataset, "graph_mode": mode, "seed": seed,
                "pearson_vs_road": acc, "spearman_vs_road": sp,
                "topk_overlap_vs_road": topk_overlap(adp, road, k),
                # expected overlap if the learned top-k were random off-diagonal pairs
                "topk_overlap_chance": k / float(n * (n - 1)),
                "n_road_edges": k,
                "adp_density": float((adp > 1.0 / n).mean()),
                "adp_self_weight": float(np.diag(adp).mean()),
                "road_self_weight": float(np.diag(road).mean()),
            }
            rows.append(row)
            print(row, flush=True)
    return pd.DataFrame(rows)


def figure(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import FIG_DIR

    datasets = [d for d in ("metr-la", "pems-bay") if d in set(df["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(8.6, 3.4))
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        data = TrafficData(ds)
        road = road_adjacency(data)
        sub = df[(df["dataset"] == ds) & (df["graph_mode"] == "both")]
        if sub.empty:
            sub = df[df["dataset"] == ds]
        path = os.path.join(CKPT_DIR, f"{ds}_gwn_{sub.iloc[0]['graph_mode']}_s{int(sub.iloc[0]['seed'])}.pt")
        if not os.path.exists(path):
            continue
        adp = learned_adjacency(path)
        mask = ~np.eye(road.shape[0], dtype=bool)
        ax.scatter(road[mask], adp[mask], s=1.6, alpha=0.25, color="#1E4FA8", rasterized=True)
        ax.set_xlabel("road-graph transition weight")
        ax.set_ylabel("learned adaptive weight")
        r = sub.iloc[0]["pearson_vs_road"]
        ov = sub.iloc[0]["topk_overlap_vs_road"]
        ax.set_title(f"{data.name}\npearson r = {r:.3f}, top-k overlap = {ov:.2f}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig7_learned_vs_road.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("figure -> fig7_learned_vs_road.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    args = p.parse_args()
    frames = []
    for ds in args.datasets:
        frames.append(analyse(ds))
    if not frames:
        raise SystemExit("no checkpoints found")
    df = pd.concat(frames, ignore_index=True)
    out = os.path.join(TABLE_DIR, "graph_diagnostics.csv")
    df.to_csv(out, index=False)  # overwrite: idempotent
    figure(df)
