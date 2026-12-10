"""Conditional error analysis from saved test predictions.

Definitions (documented in the report):
  * free-flow reference speed per sensor = 85th percentile of its observed speeds
    during the training period.
  * at each target moment the speed ratio r = speed / free-flow speed labels the
    entry as free-flow (r > 0.8), congested (r < 0.6) or transition (in between).
  * within transitions, onset = ratio falling by more than 0.05 over the previous
    15 minutes, recovery = ratio rising by more than 0.05.

Outputs results/tables/conditional_metrics.csv (long format).
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from common import PRED_DIR, TABLE_DIR, load_json, save_json
from datasets import TrafficData
from metrics import masked_metrics

CONDITION_SPECS = [
    ("state", ["free", "transition", "congested"]),
    ("direction", ["onset", "recovery"]),
    ("hour_band", ["night_0_6", "morning_6_10", "midday_10_16", "evening_16_20", "late_20_24"]),
    ("day_type", ["weekday", "weekend", "holiday"]),
]

MAIN_MODELS = ["last_value", "hist_avg", "lightgbm", "lightgbm_neighbor",
               "lstm", "dlinear", "stid", "stgcn", "gwn_road", "dcrnn"]
ABLATION_MODELS = ["gwn_road", "gwn_learned", "gwn_both", "gwn_random", "gwn_none"]
# follow-up study (results_v2): extra controls and the masking-trained variants;
# methods without prediction files are skipped, so this is harmless for results/.
FOLLOWUP_MODELS = ["gwn_random_matched", "gwn_identity", "stid_compact", "gwn_both_mask",
                   "gwn_road_mask", "gwn_none_mask", "stid_mask", "lstm_mask",
                   "gwn_random_matched_mask", "gwn_learned_mask", "gwn_identity_mask",
                   # round 3: rewired road graphs, graph controls in STGCN / DCRNN
                   "gwn_rewire10", "gwn_rewire25", "gwn_rewire50",
                   "stgcn_random_matched", "stgcn_identity",
                   "dcrnn_random_matched", "dcrnn_identity"]


def discover_preds(dataset: str) -> dict[str, list[str]]:
    """Map method name -> list of prediction files (one per seed)."""
    prefix = dataset + "_"
    found: dict[str, list[str]] = {}
    for path in sorted(glob.glob(os.path.join(PRED_DIR, prefix + "*.npz"))):
        stem = os.path.basename(path)[len(prefix):-4]
        # strip the per-seed suffix
        if "_s" in stem and stem.rsplit("_s", 1)[-1].isdigit():
            method = stem.rsplit("_s", 1)[0]
        else:
            method = stem
        found.setdefault(method, []).append(path)
    return found


def build_conditions(data: TrafficData) -> dict[str, np.ndarray]:
    """Condition labels for every (test window, horizon step, sensor) entry."""
    starts = data.split_idx["test"]
    steps = data.out_steps
    w = len(starts)
    tgt = starts[:, None] + np.arange(steps)[None, :]          # (W, H)
    prev = tgt - 3                                             # 15 minutes earlier
    n = data.num_nodes

    target = data.values[tgt]                                  # (W, H, N)
    tmask = data.mask[tgt]
    prev_v = data.values[prev]
    prev_m = data.mask[prev]
    ff = data.free_flow_speed[None, None, :]
    r = target / ff
    r_prev = np.where(prev_m, prev_v / ff, np.nan)
    delta = r - r_prev

    out = {}
    out["free"] = tmask & (r > 0.8)
    out["congested"] = tmask & (r < 0.6)
    out["transition"] = tmask & (r >= 0.6) & (r <= 0.8)
    out["onset"] = out["transition"] & np.isfinite(delta) & (delta < -0.05)
    out["recovery"] = out["transition"] & np.isfinite(delta) & (delta > 0.05)

    hour = ((data.timestamps[tgt] // 3600) % 24).astype(np.int64)            # (W, H)
    bands = [(0, 6), (6, 10), (10, 16), (16, 20), (20, 24)]
    names = ["night_0_6", "morning_6_10", "midday_10_16", "evening_16_20", "late_20_24"]
    hour_b = np.broadcast_to(hour[:, :, None], (w, steps, n))
    for (lo, hi), name in zip(bands, names):
        out[name] = tmask & (hour_b >= lo) & (hour_b < hi)

    # 1970-01-01 was a Thursday (day-of-week 3 with Monday == 0)
    dow = (((data.timestamps[tgt] // 86400) + 3) % 7).astype(np.int64)
    holiday = data.holiday[tgt]
    dow_b = np.broadcast_to(dow[:, :, None], (w, steps, n))
    hol_b = np.broadcast_to(holiday[:, :, None] > 0.5, (w, steps, n))
    out["weekday"] = tmask & (dow_b < 5) & ~hol_b
    out["weekend"] = tmask & (dow_b >= 5) & ~hol_b
    out["holiday"] = tmask & hol_b
    return out


def _ratio_bins(data: TrafficData) -> np.ndarray:
    """Speed-ratio bin index (0..9) for every test entry; -1 where unknown."""
    starts = data.split_idx["test"]
    tgt = starts[:, None] + np.arange(data.out_steps)[None, :]
    r = data.values[tgt] / data.free_flow_speed[None, None, :]
    edges = np.linspace(0.2, 1.2, 11)
    bins = np.digitize(r, edges) - 1
    bins = np.clip(bins, 0, 9)
    return np.where(data.mask[tgt], bins, -1).astype(np.int8)


def analyse_dataset(dataset: str, include_ablation: bool = True, save: bool = True) -> pd.DataFrame:
    data = TrafficData(dataset)
    conditions = build_conditions(data)
    ratio_bins = _ratio_bins(data)
    preds = discover_preds(dataset)
    models = MAIN_MODELS + (ABLATION_MODELS[1:] + FOLLOWUP_MODELS if include_ablation else [])
    rows = []
    for method in models:
        files = preds.get(method, [])
        if not files:
            continue
        per_condition: dict[tuple, list[float]] = {}
        for path in files:
            z = np.load(path)
            pred = z["pred"].astype(np.float32)
            target = z["target"].astype(np.float32)
            mask = z["mask"].astype(bool)
            for kind, names in CONDITION_SPECS:
                for name in names:
                    sel = mask & conditions[name]
                    if sel.sum() == 0:
                        continue
                    m = masked_metrics(pred[sel], target[sel], np.ones(int(sel.sum()), dtype=bool))
                    per_condition.setdefault((kind, name), []).append(m["mae"])
            # error vs speed ratio decile
            for b in range(10):
                sel = mask & (ratio_bins == b)
                if sel.sum() >= 500:
                    m = masked_metrics(pred[sel], target[sel], np.ones(int(sel.sum()), dtype=bool))
                    per_condition.setdefault(("ratio_bin", str(b)), []).append(m["mae"])
        # entry counts from the first file's masks
        for kind, names in CONDITION_SPECS:
            for name in names:
                vals = per_condition.get((kind, name))
                if not vals:
                    continue
                rows.append({
                    "dataset": dataset, "method": method, "condition_type": kind,
                    "condition": name, "mae_mean": float(np.mean(vals)),
                    "mae_std": float(np.std(vals)), "n_seeds": len(vals),
                })
        for b in range(10):
            vals = per_condition.get(("ratio_bin", str(b)))
            if vals:
                rows.append({
                    "dataset": dataset, "method": method, "condition_type": "ratio_bin",
                    "condition": str(b), "mae_mean": float(np.mean(vals)),
                    "mae_std": float(np.std(vals)), "n_seeds": len(vals),
                })
        print(f"[{dataset}] {method}: {len(files)} seed file(s) analysed", flush=True)

    df = pd.DataFrame(rows)
    if save and not df.empty:
        path = os.path.join(TABLE_DIR, f"conditional_metrics_{dataset}.csv")
        df.to_csv(path, index=False)  # idempotent: one file per dataset
        # entry shares per condition (single method independent)
        first = preds.get(next(iter(preds)), [None])[0]
        if first:
            mask_all = np.load(first)["mask"].astype(bool)
            shares = {name: float((mask_all & conditions[name]).sum() / max(conditions[name].size, 1))
                      for kind, names in CONDITION_SPECS for name in names}
            save_json({"dataset": dataset, "condition_share": shares,
                       "n_entries": int(mask_all.sum())},
                      os.path.join(TABLE_DIR, f"condition_shares_{dataset}.json"))
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    p.add_argument("--no-ablation", action="store_true")
    args = p.parse_args()
    for ds in args.datasets:
        analyse_dataset(ds, include_ablation=not args.no_ablation)
