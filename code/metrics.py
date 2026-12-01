"""Masked forecasting metrics reported in mph (original units).

All functions expect arrays of shape (..., H, N) where the first trailing axis is
the forecast horizon and the second is the sensor.
"""
from __future__ import annotations

import numpy as np

from common import HORIZON_IDX


def masked_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, mape_floor: float = 1.0) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "accuracy": float("nan"), "n": 0}
    diff = (pred - target)[mask]
    mae = float(np.abs(diff).mean())
    rmse = float(np.sqrt((diff ** 2).mean()))
    # MAPE is unstable on near-zero speeds; floor the denominator at 1 mph.
    denom = np.maximum(target[mask], mape_floor)
    mape = float((np.abs(diff) / denom).mean() * 100.0)
    mean_target = float(target[mask].mean())
    accuracy = float(100.0 * (1.0 - mae / max(mean_target, 1e-6)))
    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "accuracy": accuracy,
        "n": int(mask.sum()),
        "mean_target": mean_target,
    }


def per_horizon_metrics(pred, target, mask, horizons=HORIZON_IDX, minutes=(15, 30, 60)) -> list[dict]:
    out = []
    for h, m in zip(horizons, minutes):
        r = masked_metrics(pred[..., h, :], target[..., h, :], mask[..., h, :])
        r.update({"horizon": int(m), "horizon_idx": int(h)})
        out.append(r)
    return out


def mean_std(values) -> tuple[float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=0))


def summarise_metric_rows(rows: list[dict], keys=("mae", "rmse", "mape")) -> dict:
    out = {}
    for k in keys:
        out[k] = mean_std([r[k] for r in rows])
    return out
