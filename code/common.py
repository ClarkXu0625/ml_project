"""Shared constants and helpers for the CS534 traffic-forecasting experiments."""
from __future__ import annotations

import json
import os
import random

import numpy as np

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CODE_DIR)
DATA_RAW = os.path.join(PROJECT_DIR, "data", "raw")
DATA_PROC = os.path.join(PROJECT_DIR, "data", "processed")
# TRAFFIC_RESULTS lets a follow-up study write to a separate root (e.g. results_v2)
# without touching the original results.
RESULTS = os.path.abspath(os.environ.get("TRAFFIC_RESULTS", os.path.join(PROJECT_DIR, "results")))
CKPT_DIR = os.path.join(RESULTS, "ckpt")
PRED_DIR = os.path.join(RESULTS, "preds")
LOG_DIR = os.path.join(RESULTS, "logs")
FIG_DIR = os.path.join(RESULTS, "figures")
TABLE_DIR = os.path.join(RESULTS, "tables")

for _d in (DATA_PROC, RESULTS, CKPT_DIR, PRED_DIR, LOG_DIR, FIG_DIR, TABLE_DIR):
    os.makedirs(_d, exist_ok=True)

# ----------------------------------------------------------------------------
# Task definition
# ----------------------------------------------------------------------------
IN_STEPS = 12          # previous hour, 5-min resolution
OUT_STEPS = 12         # next hour
HORIZON_IDX = (2, 5, 11)   # 15, 30, 60 minutes ahead (0-based output index)
HORIZON_MIN = (15, 30, 60)

DATASETS = {
    "metr-la": {
        "csv": os.path.join(DATA_RAW, "METR-LA.csv"),
        "npz": os.path.join(DATA_PROC, "metr-la.npz"),
        "num_nodes": 207,
        "sensor_ids": os.path.join(DATA_RAW, "graph_sensor_ids.txt"),
        "distances": None,
        # Official DCRNN adjacency for METR-LA (207 nodes, 1722 edges); using the
        # published matrix keeps our graph comparable to prior work.
        "adj_pkl": os.path.join(DATA_RAW, "adj_mx.pkl"),
        "locations": os.path.join(DATA_RAW, "graph_sensor_locations.csv"),
        "split": (0.7, 0.1, 0.2),
        "display": "METR-LA",
    },
    "pems-bay": {
        "csv": os.path.join(DATA_RAW, "PEMS-BAY.csv"),
        "npz": os.path.join(DATA_PROC, "pems-bay.npz"),
        "num_nodes": 325,
        "sensor_ids": None,
        "distances": None,
        "adj_pkl": os.path.join(DATA_RAW, "adj_mx_bay.pkl"),
        "locations": os.path.join(DATA_RAW, "graph_sensor_locations_bay.csv"),
        "split": (0.7, 0.1, 0.2),
        "display": "PEMS-BAY",
    },
}

# Feature channels fed to every model: value, observed mask, time features.
FEATURE_NAMES = ["speed", "mask", "tod_sin", "tod_cos", "dow_sin", "dow_cos"]
IN_DIM = len(FEATURE_NAMES)

# Slope of the adjacency kernel, from the DCRNN data preparation.
ADJ_THRESHOLD = 0.1

DEFAULT_SEEDS = (1, 2, 3)


# ----------------------------------------------------------------------------
# Seed / io helpers
# ----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # torch not importable in pure-data scripts
        pass


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def append_csv_row(path: str, row: dict) -> None:
    """Append one row to a CSV keyed by the dict keys (creates header if new)."""
    import csv

    _with_file_lock(path, lambda: _append_dict(path, row, list(row.keys())))


def _append_dict(path: str, row: dict, fieldnames: list[str], extrasaction: str = "raise") -> None:
    import csv

    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction=extrasaction)
        if not exists:
            w.writeheader()
        w.writerow(row)


def _with_file_lock(path: str, fn, timeout: float = 120.0) -> None:
    """Serialise appends to ``path`` across processes (several runs write at once)."""
    import time

    lock_path = path + ".lock"
    deadline = time.time() + timeout
    fh = open(lock_path, "a+b")
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                break
            except OSError:
                if time.time() > deadline:
                    raise TimeoutError(f"could not lock {lock_path}")
                time.sleep(0.05)
        try:
            fn()
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        fh.close()


RESULT_FIELDS = [
    "dataset", "family", "model", "graph_mode", "seed", "tag", "params",
    "best_epoch", "epochs_run", "train_seconds",
    "val_mae", "val_rmse",
    "test_mae", "test_rmse", "test_mape", "test_accuracy",
    "mae_15", "mae_30", "mae_60",
    "rmse_15", "rmse_30", "rmse_60",
    "mape_15", "mape_30", "mape_60",
    "n_test",
]


def append_result(path: str, row: dict) -> None:
    """Append one result row using the shared, fixed column schema."""
    missing = [k for k in RESULT_FIELDS if k not in row]
    if missing:
        raise KeyError(f"result row missing fields: {missing}")
    _with_file_lock(path, lambda: _append_dict(path, row, RESULT_FIELDS, extrasaction="ignore"))


TABLE_CSV = os.path.join(TABLE_DIR, "test_metrics.csv")


def tag_name(**kwargs) -> str:
    """Stable run tag, e.g. metr-la_gwn_road_s1."""
    parts = [str(v) for k, v in kwargs.items() if v is not None]
    return "_".join(parts)
