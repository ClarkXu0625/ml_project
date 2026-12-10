"""Paired significance tests between methods on the saved test predictions.

For a pair (A, B) the per-entry absolute error of each method is averaged over
its seeds (the same entries are scored for both methods, since the masks are
identical). Test errors are strongly autocorrelated in time and space, so the
unit of resampling is the calendar day of the target time:

  rel_diff      (sum err_A - sum err_B) / sum err_B over the subset (negative =
                A better), i.e. the relative MAE difference
  ci_lo, ci_hi  95% bootstrap CI of rel_diff, resampling whole test days
  p_wilcoxon    two-sided Wilcoxon signed-rank test on the daily MAE differences
  days_A_better fraction of test days on which A has the lower MAE
  sensors_A_better  fraction of sensors on which A has the lower MAE

Subsets: all entries, congested (< 0.6 x free-flow speed) and free flow
(> 0.8 x free-flow), with the same definitions as analysis.py.

Outputs <results>/tables/significance.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from analysis import build_conditions, discover_preds
from common import TABLE_DIR
from datasets import TrafficData

PAIRS = [
    ("gwn_both", "stid"),                       # best graph model vs best graph-free
    ("gwn_both", "gwn_road"),
    ("gwn_learned", "gwn_road"),                # learned vs road adjacency
    ("gwn_road", "gwn_random_matched"),         # road topology vs matched random
    ("gwn_road", "gwn_identity"),               # road graph vs no spatial mixing
    ("gwn_random_matched", "gwn_identity"),     # any graph vs no spatial mixing
    ("gwn_learned", "gwn_identity"),
    # identity = same layers/params/dropout as road but I-only supports; its function class
    # equals "none" (5 copies of x into a 1x1 conv), so this pair measures the dropout /
    # parameterisation difference of the graph-conv path, not extra capacity
    ("gwn_identity", "gwn_none"),
    ("gwn_identity", "stid"),
    ("stid", "stid_compact"),
    ("gwn_both_mask", "gwn_both"),              # cost of masking augmentation on clean data
    ("gwn_road_mask", "gwn_road"),
    ("dcrnn", "stid"),
    # round 3: dose-response of rewiring, and the graph controls in STGCN / DCRNN
    ("gwn_road", "gwn_rewire10"), ("gwn_road", "gwn_rewire25"), ("gwn_road", "gwn_rewire50"),
    ("stgcn", "stgcn_random_matched"), ("stgcn", "stgcn_identity"),
    ("stgcn_random_matched", "stgcn_identity"),
    ("dcrnn", "dcrnn_random_matched"), ("dcrnn", "dcrnn_identity"),
    ("dcrnn_random_matched", "dcrnn_identity"),
]
N_BOOT = 2000


def seed_mean_abs_error(files):
    """Mean over seeds of |pred - target| per entry, plus the shared mask."""
    acc, mask = None, None
    for path in files:
        z = np.load(path)
        err = np.abs(z["pred"].astype(np.float32) - z["target"].astype(np.float32))
        m = z["mask"].astype(bool)
        if mask is None:
            mask, acc = m, err
        else:
            if not np.array_equal(mask, m):
                raise ValueError(f"mask mismatch between seed files: {files}")
            acc += err
    return acc / len(files), mask


def compare(err_a, err_b, sel, day, n_days, rng):
    """Statistics for one pair on the entries in `sel` (bool, W x H x N)."""
    ea, eb, d = err_a[sel].astype(np.float64), err_b[sel].astype(np.float64), day[sel]
    sum_a = np.bincount(d, weights=ea, minlength=n_days)
    sum_b = np.bincount(d, weights=eb, minlength=n_days)
    cnt = np.bincount(d, minlength=n_days).astype(np.float64)
    ok = cnt > 0
    sum_a, sum_b, cnt = sum_a[ok], sum_b[ok], cnt[ok]
    rel = sum_a.sum() / sum_b.sum() - 1.0
    idx = rng.integers(0, len(cnt), size=(N_BOOT, len(cnt)))
    boot = sum_a[idx].sum(axis=1) / sum_b[idx].sum(axis=1) - 1.0
    daily = sum_a / cnt - sum_b / cnt
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(daily).pvalue) if np.any(daily != 0) else 1.0
    except Exception:
        p = float("nan")
    return {
        "mae_a": float(sum_a.sum() / cnt.sum()), "mae_b": float(sum_b.sum() / cnt.sum()),
        "rel_diff": float(rel), "ci_lo": float(np.percentile(boot, 2.5)),
        "ci_hi": float(np.percentile(boot, 97.5)), "p_wilcoxon": p,
        "days_A_better": float((daily < 0).mean()), "n_days": int(len(cnt)),
        "n_entries": int(cnt.sum()),
    }


def analyse(dataset: str) -> list[dict]:
    data = TrafficData(dataset)
    cond = build_conditions(data)
    starts = data.split_idx["test"]
    tgt = starts[:, None] + np.arange(data.out_steps)[None, :]
    day_wh = (data.timestamps[tgt] // 86400).astype(np.int64)
    day_wh -= day_wh.min()
    day = np.broadcast_to(day_wh[:, :, None], (len(starts), data.out_steps, data.num_nodes))
    n_days = int(day_wh.max()) + 1
    preds = discover_preds(dataset)
    cache = {}
    rows = []
    rng = np.random.default_rng(0)
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            print(f"[{dataset}] skip {a} vs {b} (missing predictions)")
            continue
        for m in (a, b):
            if m not in cache:
                cache[m] = seed_mean_abs_error(preds[m])
        (err_a, mask_a), (err_b, mask_b) = cache[a], cache[b]
        if not np.array_equal(mask_a, mask_b):
            raise ValueError(f"mask mismatch {a} vs {b}")
        # per-sensor comparison over all scored entries
        sa = (err_a * mask_a).sum(axis=(0, 1)) / np.maximum(mask_a.sum(axis=(0, 1)), 1)
        sb = (err_b * mask_b).sum(axis=(0, 1)) / np.maximum(mask_b.sum(axis=(0, 1)), 1)
        has = mask_a.sum(axis=(0, 1)) > 0
        sensors_a_better = float((sa[has] < sb[has]).mean())
        for subset, sel in (("all", mask_a), ("congested", mask_a & cond["congested"]),
                            ("free", mask_a & cond["free"])):
            r = compare(err_a, err_b, sel, day, n_days, rng)
            row = {"dataset": dataset, "a": a, "b": b, "subset": subset,
                   "n_seeds_a": len(preds[a]), "n_seeds_b": len(preds[b]), **r,
                   "sensors_A_better": sensors_a_better if subset == "all" else float("nan")}
            rows.append(row)
            print(f"[{dataset}] {a:>20s} vs {b:<20s} {subset:9s} "
                  f"{100 * r['rel_diff']:+6.2f}% [{100 * r['ci_lo']:+6.2f}, {100 * r['ci_hi']:+6.2f}] "
                  f"p={r['p_wilcoxon']:.2g} days A better {r['days_A_better']:.2f}", flush=True)
        # keep memory bounded: drop cached methods not needed by later pairs
        later = {m for pair in PAIRS[PAIRS.index((a, b)) + 1:] for m in pair}
        for m in list(cache):
            if m not in later:
                del cache[m]
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    args = p.parse_args()
    rows = []
    for ds in args.datasets:
        rows += analyse(ds)
    if not rows:
        raise SystemExit("no prediction pairs found -- nothing written")
    out = os.path.join(TABLE_DIR, "significance.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
