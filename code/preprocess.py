"""Build processed dataset files from the raw Zenodo CSVs.

Outputs ``data/processed/<dataset>.npz`` with:
  values     (T, N) float32   speed in mph, 0 where the reading is missing
  mask       (T, N) bool      True where a reading is present
  timestamps (T,)   int64     seconds since epoch (UTC-naive local time)
  adj        (N, N) float32   raw (un-normalised) road-graph weights
  sensor_ids (N,)   <U20
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd

from common import (ADJ_THRESHOLD, DATA_RAW, DATASETS, save_json)


def _read_series(dataset: str) -> tuple[pd.DataFrame, np.ndarray]:
    spec = DATASETS[dataset]
    df = pd.read_csv(spec["csv"], index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.astype("float32")
    assert df.shape[1] == spec["num_nodes"], (dataset, df.shape)
    # In this canonical format a speed of 0 means "missing reading".
    values = df.to_numpy(dtype=np.float32, copy=True)
    return df, values


def _build_adj_from_distances(dataset: str, sensor_ids: list[str]) -> np.ndarray:
    """DCRNN-style RBF adjacency: exp(-(d/sigma)^2), ridge 0.1 cut-off."""
    spec = DATASETS[dataset]
    dist = pd.read_csv(spec["distances"])
    dist.columns = ["from", "to", "cost"]
    sigma = float(dist["cost"].std())
    ids = sorted(set(dist["from"]))
    idx = {sid: i for i, sid in enumerate(ids)}
    n = len(ids)
    adj = np.zeros((n, n), dtype=np.float32)
    adj[dist["from"].map(idx).to_numpy(), dist["to"].map(idx).to_numpy()] = dist["cost"].to_numpy()
    adj = np.exp(-(adj / sigma) ** 2).astype(np.float32)
    adj[adj < ADJ_THRESHOLD] = 0.0
    np.fill_diagonal(adj, 0.0)

    wanted = list(sensor_ids)
    missing = [s for s in wanted if int(s) not in idx]
    if missing:
        raise ValueError(f"{dataset}: sensors missing from distance file: {missing[:5]}")
    order = [idx[int(s)] for s in wanted]
    return adj[np.ix_(order, order)]


def _build_adj_from_pickle(dataset: str, sensor_ids: list[str]) -> np.ndarray:
    spec = DATASETS[dataset]
    with open(spec["adj_pkl"], "rb") as fh:
        sensor_ids_pkl, id_to_ind, adj_mx = pickle.load(fh, encoding="latin1")
    sensor_ids_pkl = [str(s) for s in sensor_ids_pkl]
    pos = {s: id_to_ind[s] if s in id_to_ind else id_to_ind[int(s)] for s in sensor_ids_pkl}
    base = np.asarray(adj_mx, dtype=np.float32)
    order = [pos[str(s)] for s in sensor_ids]
    return base[np.ix_(order, order)]


def _load_locations(dataset: str, sensor_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (lat, lon) arrays aligned with the CSV column order."""
    spec = DATASETS[dataset]
    path = spec.get("locations")
    if not path or not os.path.exists(path):
        return np.full(len(sensor_ids), np.nan, np.float64), np.full(len(sensor_ids), np.nan, np.float64)
    df = pd.read_csv(path)
    if "sensor_id" not in df.columns:
        # Bay file has neither a header row nor an index column.
        df = pd.read_csv(path, header=None)
        if df.shape[1] == 3:
            df.columns = ["sensor_id", "latitude", "longitude"]
        else:
            df.columns = ["index", "sensor_id", "latitude", "longitude"]
    df["sensor_id"] = df["sensor_id"].astype(str)
    lut = dict(zip(df["sensor_id"], zip(df["latitude"], df["longitude"])))
    lat = np.array([lut[s][0] for s in sensor_ids], dtype=np.float64)
    lon = np.array([lut[s][1] for s in sensor_ids], dtype=np.float64)
    return lat, lon


def build(dataset: str) -> dict:
    spec = DATASETS[dataset]
    df, values = _read_series(dataset)
    sensor_ids = [str(c) for c in df.columns]
    mask = np.isfinite(values) & (values > 0)

    if spec["adj_pkl"] is not None:
        adj = _build_adj_from_pickle(dataset, sensor_ids)
    else:
        adj = _build_adj_from_distances(dataset, sensor_ids)

    timestamps = df.index.to_numpy().astype("datetime64[s]").astype(np.int64)
    lat, lon = _load_locations(dataset, sensor_ids)

    stats = {
        "dataset": dataset,
        "num_steps": int(values.shape[0]),
        "num_nodes": int(values.shape[1]),
        "period": [str(df.index[0]), str(df.index[-1])],
        "missing_rate": float(1.0 - mask.mean()),
        "speed": {
            "mean_observed": float(values[mask].mean()),
            "std_observed": float(values[mask].std()),
            "min_observed": float(values[mask].min()),
            "max_observed": float(values[mask].max()),
        },
        "per_node_missing_rate": {
            "min": float(1.0 - mask.mean(0).max()),
            "mean": float(1.0 - mask.mean(0).mean()),
            "max": float(1.0 - mask.mean(0).min()),
        },
        "graph": {
            "edges": int((adj > 0).sum()),
            "density": float((adj > 0).sum() / (adj.shape[0] * (adj.shape[0] - 1))),
            "row_degree": {
                "min": int((adj > 0).sum(1).min()),
                "mean": float((adj > 0).sum(1).mean()),
                "max": int((adj > 0).sum(1).max()),
            },
            "symmetric": bool(np.allclose(adj, adj.T)),
        },
        "readings_millions": round(float(mask.sum()) / 1e6, 2),
    }

    os.makedirs(os.path.dirname(spec["npz"]), exist_ok=True)
    np.savez_compressed(
        spec["npz"],
        values=values,
        mask=mask,
        timestamps=timestamps,
        adj=adj.astype(np.float32),
        sensor_ids=np.asarray(sensor_ids),
        lat=lat,
        lon=lon,
    )
    meta_path = os.path.join(os.path.dirname(spec["npz"]), f"{dataset}_meta.json")
    save_json(stats, meta_path)
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    import sys

    wanted = sys.argv[1:] or list(DATASETS)
    for name in wanted:
        print(f"=== building {name} ===")
        build(name)
