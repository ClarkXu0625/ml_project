"""Paired significance of model differences under corrupted inputs.

robustness.py only stores aggregate errors. Here a few mask-trained models are
re-evaluated at one corruption level with exactly the corruption patterns that
robustness.py uses (the RNG depends only on mode, level and repeat, so every
model sees the same dropped readings). Per-entry absolute errors are averaged
over seeds and repeats, and pairs are compared with significance.compare():
relative MAE difference, 95% bootstrap CI over test days, Wilcoxon on daily MAE.

For the outage mode the targets are also split into sensors silenced in the input
window in both repeats ("silenced") and in neither ("live"); sensors whose input
window had no observed reading at all are in neither subset. "all" scores every
observed target (only readings missing in the data are excluded).

Outputs <results>/tables/robust_significance.csv
"""
from __future__ import annotations

import argparse
import os
import zlib

import numpy as np
import pandas as pd
import torch

from common import TABLE_DIR
from datasets import TrafficData
from robustness import ALL_MODELS, REPEATS, corrupt, load_trained
from significance import compare

PAIRS = [("gwn_random_matched_mask", "stid_mask"), ("gwn_road_mask", "stid_mask"),
         ("gwn_both_mask", "stid_mask"), ("gwn_random_matched_mask", "gwn_road_mask")]


@torch.no_grad()
def abs_errors(model, data, device, mode, level, rep):
    """|pred - target| (mph) per test entry, the target mask, and silenced flags."""
    rng = np.random.default_rng(zlib.crc32(f"{mode}|{level}|{rep}".encode()))
    errs, masks, silenced = [], [], []
    for batch in data.iterate("test", batch_size=256):
        x = corrupt(batch["x"], mode, level, rng)
        # a sensor counts as silenced when corruption removed any of its observed readings
        # (outage removes the whole window; partly missing sensors are still flagged)
        # sensors with no observed reading in the window are marked -1 (neither subset)
        had = (batch["x"][..., 1] > 0).any(dim=1)
        sil = ((batch["x"][..., 1] > 0) & (x[..., 1] == 0)).any(dim=1)
        sil = torch.where(had, sil.to(torch.int8), torch.full_like(sil, -1, dtype=torch.int8))
        pred = model(x.to(device), batch["t"].to(device), None).float().cpu().numpy()
        err = np.abs(data.inverse(pred) - data.inverse(batch["y"].numpy()))
        errs.append(err)
        masks.append(batch["ymask"].numpy().astype(bool))
        silenced.append(sil.numpy())
    return np.concatenate(errs), np.concatenate(masks), np.concatenate(silenced)


def analyse(dataset, level, device):
    data = TrafficData(dataset)
    starts = data.split_idx["test"]
    tgt = starts[:, None] + np.arange(data.out_steps)[None, :]
    day_wh = (data.timestamps[tgt] // 86400).astype(np.int64)
    day_wh -= day_wh.min()
    shape = (len(starts), data.out_steps, data.num_nodes)
    day = np.broadcast_to(day_wh[:, :, None], shape)
    n_days = int(day_wh.max()) + 1
    models = sorted({m for pair in PAIRS for m in pair})
    rows = []
    for mode in ("random", "outage"):
        err, mask, sil = {}, None, None
        for name in models:
            acc, n = np.zeros(shape, dtype=np.float64), 0
            for seed in (1, 2, 3):
                model, _, tag = load_trained(dataset, ALL_MODELS[name], device, seed=seed, data=data)
                if model is None:
                    raise SystemExit(f"missing checkpoint {tag}")
                for rep in range(REPEATS):
                    e, m, s = abs_errors(model, data, device, mode, level, rep)
                    acc += e
                    n += 1
                    if mask is None:
                        mask, sil = m, {rep: s}
                    elif not np.array_equal(mask, m):
                        raise ValueError("target mask differs between runs")
                    if rep not in sil:
                        sil[rep] = s
                    elif not np.array_equal(sil[rep], s):
                        raise ValueError("corruption pattern differs between models")
            err[name] = acc / n
            print(f"[{dataset}] {mode} p={level} {name}: mae={err[name][mask].mean():.4f}", flush=True)
        subsets = [("all", mask)]
        if mode == "outage":
            # silenced-ness differs between the two repeats; an entry is "silenced" when
            # it was silenced in both, "live" when in neither (the rest is left out)
            s_both = np.logical_and.reduce([sil[r] == 1 for r in range(REPEATS)])[:, None, :]
            s_none = np.logical_and.reduce([sil[r] == 0 for r in range(REPEATS)])[:, None, :]
            subsets += [("silenced", mask & s_both), ("live", mask & s_none)]
        for a, b in PAIRS:
            for subset, sel in subsets:
                rng = np.random.default_rng(0)
                r = compare(err[a], err[b], np.broadcast_to(sel, shape), day, n_days, rng)
                rows.append({"dataset": dataset, "mode": mode, "level": level, "a": a, "b": b,
                             "subset": subset, **r})
                print(f"[{dataset}] {mode} {subset:8s} {a} vs {b}: {100 * r['rel_diff']:+.1f}% "
                      f"[{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}] p={r['p_wilcoxon']:.2g}",
                      flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    p.add_argument("--level", type=float, default=0.5)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    rows = []
    for ds in args.datasets:
        rows += analyse(ds, args.level, device)
    out = os.path.join(TABLE_DIR, "robust_significance.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
