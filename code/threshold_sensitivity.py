"""Sensitivity of the traffic-state breakdown to its definitions (no retraining).

The default labels (analysis.py) use a per-sensor free-flow speed equal to the
85th percentile of its training-period speeds, free flow = ratio > 0.8 and
congested = ratio < 0.6. Here one definition is varied at a time:

  free-flow percentile  80 / 85 / 90 / 95
  free-flow cut         0.70 / 0.75 / 0.80 / 0.85 / 0.90
  congestion cut        0.50 / 0.55 / 0.60 / 0.65 / 0.70

and for each setting the share of test targets in the state and the relative MAE
difference of a few model pairs are recomputed on the saved test predictions,
with the same seed averaging and day-level bootstrap as significance.py.

Outputs <results>/tables/threshold_sensitivity.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from analysis import discover_preds
from common import DATASETS, TABLE_DIR
from datasets import TrafficData
from significance import compare, seed_mean_abs_error

PAIRS = [("gwn_both", "stid"), ("gwn_road", "gwn_identity"), ("dcrnn", "stid")]
DEFAULT = dict(pct=85, free=0.8, cong=0.6)
SETTINGS = ([dict(DEFAULT, pct=p) for p in (80, 85, 90, 95)]
            + [dict(DEFAULT, free=f) for f in (0.7, 0.75, 0.85, 0.9)]
            + [dict(DEFAULT, cong=c) for c in (0.5, 0.55, 0.65, 0.7)])     # default listed once


def free_flow_speed(data: TrafficData, pct: float) -> np.ndarray:
    """Per-sensor free-flow speed as in datasets.py, for any percentile."""
    train_end = int(round(data.num_steps * DATASETS[data.dataset]["split"][0]))   # as in datasets.py
    obs = np.where(data.mask[:train_end], data.values[:train_end], np.nan)
    q = np.nanpercentile(obs, pct, axis=0)
    q = np.where(np.isfinite(q), q, np.nanmean(obs, axis=0))
    return q.astype(np.float32)


def analyse(dataset: str) -> list[dict]:
    data = TrafficData(dataset)
    starts = data.split_idx["test"]
    tgt = starts[:, None] + np.arange(data.out_steps)[None, :]
    target, tmask = data.values[tgt], data.mask[tgt]
    day_wh = (data.timestamps[tgt] // 86400).astype(np.int64)
    day_wh -= day_wh.min()
    day = np.broadcast_to(day_wh[:, :, None], target.shape)
    n_days = int(day_wh.max()) + 1

    # sanity: the default percentile must reproduce the dataset's own reference speed
    ff85 = free_flow_speed(data, 85)
    if not np.allclose(ff85, data.free_flow_speed, rtol=1e-5, atol=1e-4):
        raise ValueError("free-flow speed recomputation does not match datasets.py")

    preds = discover_preds(dataset)
    errs = {}
    for m in {m for pair in PAIRS for m in pair}:
        if m in preds:
            errs[m] = seed_mean_abs_error(preds[m])
    rows = []
    for s in SETTINGS:
        ff = free_flow_speed(data, s["pct"])
        r = target / ff[None, None, :]
        states = {"free": tmask & (r > s["free"]), "congested": tmask & (r < s["cong"])}
        for state, sel_state in states.items():
            share = float(sel_state.sum() / tmask.sum())
            for a, b in PAIRS:
                if a not in errs or b not in errs:
                    continue
                (ea, ma), (eb, mb) = errs[a], errs[b]
                if not (np.array_equal(ma, mb) and np.array_equal(ma, tmask)):
                    raise ValueError(f"mask mismatch for {a} vs {b}")
                # fixed rng per (setting, pair) so every row is reproducible on its own
                rng = np.random.default_rng(0)
                res = compare(ea, eb, sel_state, day, n_days, rng)
                rows.append({"dataset": dataset, **s, "state": state, "share": share,
                             "a": a, "b": b, **res})
                print(f"[{dataset}] pct={s['pct']} free>{s['free']} cong<{s['cong']} {state:9s} "
                      f"share={share:.3f} {a} vs {b}: {100 * res['rel_diff']:+.1f}% "
                      f"[{100 * res['ci_lo']:+.1f}, {100 * res['ci_hi']:+.1f}]", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    args = p.parse_args()
    rows = []
    for ds in args.datasets:
        rows += analyse(ds)
    out = os.path.join(TABLE_DIR, "threshold_sensitivity.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
