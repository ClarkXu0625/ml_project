"""Non-neural baselines: last value, historical average, LightGBM (+ neighbours).

All baselines predict in mph and store their test predictions in the same format
as the deep models (results/preds/<tag>.npz) so the conditional-error analysis
can treat every method identically.

Usage (from the ``code`` directory):
    python baselines.py --dataset metr-la --variants all
    python baselines.py --dataset pems-bay --variants last,hist
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from common import (IN_STEPS, PRED_DIR, TABLE_CSV, append_result, save_json)
from datasets import TrafficData
from metrics import masked_metrics, per_horizon_metrics


def _save_preds(tag: str, pred, target, mask, starts) -> None:
    np.savez_compressed(
        os.path.join(PRED_DIR, f"{tag}.npz"),
        pred=np.asarray(pred, dtype=np.float16),
        target=np.asarray(target, dtype=np.float16),
        mask=np.asarray(mask, dtype=bool),
        starts=np.asarray(starts, dtype=np.int64),
    )


def _result_row(dataset: str, family: str, model: str, tag: str, pred, target, mask,
                train_seconds: float = 0.0, params: int = 0) -> dict:
    m = masked_metrics(pred, target, mask)
    ph = per_horizon_metrics(pred, target, mask)
    d = {f"{k}_{r['horizon']}": r[k] for r in ph for k in ("mae", "rmse", "mape")}
    return {
        "dataset": dataset, "family": family, "model": model, "graph_mode": "",
        "seed": 0, "tag": tag, "params": params, "best_epoch": 0, "epochs_run": 0,
        "train_seconds": round(train_seconds, 1),
        "val_mae": float("nan"), "val_rmse": float("nan"),
        "test_mae": m["mae"], "test_rmse": m["rmse"], "test_mape": m["mape"],
        "test_accuracy": m["accuracy"],
        "mae_15": d["mae_15"], "mae_30": d["mae_30"], "mae_60": d["mae_60"],
        "rmse_15": d["rmse_15"], "rmse_30": d["rmse_30"], "rmse_60": d["rmse_60"],
        "mape_15": d["mape_15"], "mape_30": d["mape_30"], "mape_60": d["mape_60"],
        "n_test": int(m["n"]),
    }


def _test_windows(data: TrafficData):
    starts = data.split_idx["test"]
    in_off = np.arange(-IN_STEPS, 0)
    out_off = np.arange(0, data.out_steps)
    in_idx = starts[:, None] + in_off[None, :]
    out_idx = starts[:, None] + out_off[None, :]
    return starts, in_idx, out_idx


def last_value(data: TrafficData) -> dict:
    """Repeat each sensor's most recent observed speed for all 12 horizons."""
    tag = f"{data.dataset}_last_value"
    starts, in_idx, out_idx = _test_windows(data)
    v = data.values[in_idx]                       # (W, T, N)
    m = data.mask[in_idx]
    w, t, n = v.shape
    last = np.full((w, n), data.mean, dtype=np.float32)
    for step in range(t - 1, -1, -1):
        got = m[:, step, :]
        last = np.where(got, v[:, step, :], last)
    pred = np.repeat(last[:, None, :], data.out_steps, axis=1)
    target = data.values[out_idx]
    mask = data.mask[out_idx]
    row = _result_row(data.dataset, "simple", "last_value", tag, pred, target, mask)
    _save_preds(tag, pred, target, mask, starts)
    append_result(TABLE_CSV, row)
    return row


def historical_average(data: TrafficData) -> dict:
    """Mean speed for each (sensor, day-of-week, time-of-day) slot over training."""
    tag = f"{data.dataset}_hist_avg"
    tr_start, tr_end = data.split_bounds["train"]
    # the training period in *timestamps* covers the first 70% of the series
    train_end_idx = int(round(data.num_steps * 0.7))
    tod = data.tod_idx[:train_end_idx]
    dow = data.dow_idx[:train_end_idx]
    vals = data.values[:train_end_idx]
    msk = data.mask[:train_end_idx]

    table = np.zeros((data.num_nodes, 7, 288), dtype=np.float64)
    counts = np.zeros((data.num_nodes, 7, 288), dtype=np.float64)
    slot = dow * 288 + tod
    for n in range(data.num_nodes):
        np.add.at(table[n].reshape(-1), slot, np.where(msk[:, n], vals[:, n], 0.0))
        np.add.at(counts[n].reshape(-1), slot, msk[:, n].astype(np.float64))
    node_mean = np.array([vals[msk[:, n], n].mean() if msk[:, n].any() else data.mean
                          for n in range(data.num_nodes)])
    global_mean = float(vals[msk].mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        table = table / counts
    table = np.where(counts > 0, table, node_mean[:, None, None])
    table = np.where(np.isfinite(table), table, global_mean)

    starts, in_idx, out_idx = _test_windows(data)
    out_tod = data.tod_idx[out_idx]
    out_dow = data.dow_idx[out_idx]
    pred = table[:, out_dow, out_tod].transpose(1, 2, 0)     # (W, H, N)
    target = data.values[out_idx]
    mask = data.mask[out_idx]
    row = _result_row(data.dataset, "simple", "hist_avg", tag, pred, target, mask)
    _save_preds(tag, pred, target, mask, starts)
    append_result(TABLE_CSV, row)
    return row


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------
def _neighbour_series(data: TrafficData) -> np.ndarray:
    """Row-normalised neighbour average speed for every (t, node), NaN when unknown."""
    adj = data.adj.astype(np.float64)
    adj = adj + np.eye(adj.shape[0])
    adj = adj / np.clip(adj.sum(1, keepdims=True), 1e-6, None)
    v = np.where(data.mask, data.values, 0.0).astype(np.float64)
    m = data.mask.astype(np.float64)
    num = adj @ v.T                                     # (N, T)
    den = adj @ m.T
    out = np.where(den > 1e-6, num / np.clip(den, 1e-6, None), np.nan)
    return out.T.astype(np.float32)                     # (T, N)


def _features(data: TrafficData, starts: np.ndarray, neigh: np.ndarray | None,
              static: np.ndarray | None = None) -> np.ndarray:
    in_off = np.arange(-IN_STEPS, 0)
    idx = starts[:, None] + in_off[None, :]            # (W, T)
    v = data.values[idx]                               # (W, T, N)
    m = data.mask[idx]
    v = np.where(m, v, np.nan).transpose(0, 2, 1)      # (W, N, T)
    cov = data.covariates[starts]                      # (W, 4) at forecast origin
    cov = np.broadcast_to(cov[:, None, :], (len(starts), data.num_nodes, 4))
    parts = [v, cov]
    if neigh is not None:
        nv = neigh[idx].transpose(0, 2, 1)             # (W, N, T)
        parts.append(nv)
    if static is not None:
        # per-sensor static descriptors (train mean, free-flow reference, identity)
        parts.append(np.broadcast_to(static[None, :, :], (len(starts), data.num_nodes, static.shape[1])))
    x = np.concatenate(parts, axis=2).reshape(-1, sum(p.shape[2] for p in parts))
    return x.astype(np.float32)


def _static_node_features(data: TrafficData) -> np.ndarray:
    """Per-sensor descriptors so one pooled LightGBM can calibrate sensor levels."""
    train_end = int(round(data.num_steps * 0.7))
    vals, msk = data.values[:train_end], data.mask[:train_end]
    node_mean = np.array([vals[msk[:, n], n].mean() if msk[:, n].any() else data.mean
                          for n in range(data.num_nodes)], dtype=np.float32)
    node_std = np.array([vals[msk[:, n], n].std() if msk[:, n].sum() > 1 else data.std
                         for n in range(data.num_nodes)], dtype=np.float32)
    node_id = np.arange(data.num_nodes, dtype=np.float32)
    return np.stack([node_mean, node_std, data.free_flow_speed, node_id], axis=1)


def lightgbm_baseline(data: TrafficData, use_neighbours: bool = True,
                      max_train_rows: int = 3_000_000, n_estimators: int = 400,
                      num_leaves: int = 63, learning_rate: float = 0.05,
                      n_jobs: int = 8, early_stopping: int = 40) -> dict:
    import lightgbm as lgb

    name = "lightgbm_neighbor" if use_neighbours else "lightgbm"
    tag = f"{data.dataset}_{name}"
    t0 = time.time()
    neigh = _neighbour_series(data) if use_neighbours else None

    train_starts = data.split_idx["train"]
    val_starts = data.split_idx["val"]
    test_starts = data.split_idx["test"]
    # stride the training windows down to a tractable row count
    stride = max(1, int(np.ceil(len(train_starts) * data.num_nodes / max_train_rows)))
    train_starts = train_starts[::stride]
    val_starts = val_starts[::max(1, stride // 2)]

    static = _static_node_features(data)
    x_tr = _features(data, train_starts, neigh, static)
    x_va = _features(data, val_starts, neigh, static)
    x_te = _features(data, test_starts, neigh, static)
    print(f"[{tag}] features: train {x_tr.shape} stride={stride} neigh={use_neighbours}", flush=True)

    out_idx_tr = train_starts[:, None] + np.arange(data.out_steps)[None, :]
    out_idx_va = val_starts[:, None] + np.arange(data.out_steps)[None, :]
    out_idx_te = test_starts[:, None] + np.arange(data.out_steps)[None, :]

    pred_test = np.zeros((len(test_starts), data.out_steps, data.num_nodes), dtype=np.float32)
    base_params = dict(objective="regression_l1", num_leaves=num_leaves,
                       learning_rate=learning_rate, subsample=0.7, subsample_freq=1,
                       colsample_bytree=0.9, min_child_samples=50, n_jobs=n_jobs,
                       verbose=-1, seed=1)
    for h in range(data.out_steps):
        y_tr = data.values[out_idx_tr[:, h]].reshape(-1)
        m_tr = data.mask[out_idx_tr[:, h]].reshape(-1)
        y_va = data.values[out_idx_va[:, h]].reshape(-1)
        m_va = data.mask[out_idx_va[:, h]].reshape(-1)
        dtr = lgb.Dataset(x_tr[m_tr], label=y_tr[m_tr])
        dva = lgb.Dataset(x_va[m_va], label=y_va[m_va], reference=dtr)
        booster = lgb.train(base_params, dtr, num_boost_round=n_estimators,
                            valid_sets=[dva], valid_names=["val"],
                            callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
        pred_test[:, h, :] = booster.predict(x_te, num_iteration=booster.best_iteration).reshape(
            len(test_starts), data.num_nodes)
        if h in (0, 5, 11):
            print(f"[{tag}] horizon {h + 1} done, best_iter={booster.best_iteration}, "
                  f"{time.time() - t0:.0f}s", flush=True)

    rows = _result_row(data.dataset, "lightgbm", name, tag, pred_test,
                       data.values[out_idx_te], data.mask[out_idx_te],
                       train_seconds=time.time() - t0)
    _save_preds(tag, pred_test, data.values[out_idx_te], data.mask[out_idx_te], test_starts)
    append_result(TABLE_CSV, rows)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="metr-la", choices=["metr-la", "pems-bay"])
    p.add_argument("--variants", default="all",
                   help="comma list of last,hist,lightgbm,neighbor or 'all'")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--rounds", type=int, default=400, help="max boosting rounds per horizon")
    p.add_argument("--early-stop", type=int, default=40)
    args = p.parse_args()

    todo = ["last", "hist", "lightgbm", "neighbor"] if args.variants == "all" else args.variants.split(",")
    data = TrafficData(args.dataset)
    results = {}
    for v in todo:
        t0 = time.time()
        if v == "last":
            row = last_value(data)
        elif v == "hist":
            row = historical_average(data)
        elif v == "lightgbm":
            row = lightgbm_baseline(data, use_neighbours=False, n_jobs=args.n_jobs,
                                    n_estimators=args.rounds, early_stopping=args.early_stop)
        elif v == "neighbor":
            row = lightgbm_baseline(data, use_neighbours=True, n_jobs=args.n_jobs,
                                    n_estimators=args.rounds, early_stopping=args.early_stop)
        else:
            raise ValueError(v)
        results[v] = row
        print(f"[{data.dataset}] {v}: test mae={row['test_mae']:.4f} "
              f"rmse={row['test_rmse']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    save_json(results, os.path.join(os.path.dirname(TABLE_CSV), f"baseline_{args.dataset}.json"))


if __name__ == "__main__":
    main()
