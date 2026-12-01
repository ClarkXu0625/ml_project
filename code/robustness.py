"""Input-masking robustness of the trained deep models (no retraining).

Two corruption modes are applied to the *test* inputs only:
  random : each (sample, sensor, step) observation is dropped with probability p
  outage : a random p fraction of sensors is silenced for the whole prediction window

Dropped observations are replaced by the training mean (0 in scaled space) and
their observed-mask channel is zeroed, which is exactly what the models saw for
naturally missing readings during training.

Outputs results/tables/robustness.csv
"""
from __future__ import annotations

import argparse
import os
import zlib

import numpy as np
import pandas as pd
import torch

from common import CKPT_DIR, IN_DIM, IN_STEPS, OUT_STEPS, TABLE_DIR
from datasets import TrafficData
from metrics import masked_metrics, per_horizon_metrics
from models import build_model

DEFAULT_MODELS = {
    "gwn_road": dict(model="gwn", graph_mode="road"),
    "gwn_none": dict(model="gwn", graph_mode="none"),
    "stid": dict(model="stid"),
    "lstm": dict(model="lstm"),
}
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5)
REPEATS = 2


def method_tag(dataset: str, spec: dict, seed: int = 1) -> str:
    parts = [dataset, spec["model"]]
    if spec.get("graph_mode"):
        parts.append(spec["graph_mode"])
    parts.append(f"s{seed}")
    return "_".join(parts)


def load_trained(dataset: str, spec: dict, device: str, seed: int = 1, data: TrafficData | None = None):
    data = data or TrafficData(dataset)
    tag = method_tag(dataset, spec, seed)
    path = os.path.join(CKPT_DIR, f"{tag}.pt")
    if not os.path.exists(path):
        return None, None, tag
    ckpt = torch.load(path, map_location=device, weights_only=False)
    kwargs = dict(ckpt.get("model_kwargs", {}))
    kwargs.pop("graph_mode", None) if spec["model"] != "gwn" else None
    if spec["model"] == "gwn":
        kwargs["graph_mode"] = spec.get("graph_mode", "road")
    model = build_model(spec["model"], data.num_nodes, IN_STEPS, OUT_STEPS, IN_DIM,
                        adj=torch.from_numpy(data.adj), seed=ckpt["args"].get("seed", 1), **kwargs)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt.get("args", {}), tag


def corrupt(x: torch.Tensor, mode: str, level: float, rng: np.random.Generator) -> torch.Tensor:
    x = x.clone()
    if mode == "random":
        drop = rng.random(tuple(x.shape[:3])) < level          # (B,T,N)
        drop_t = torch.from_numpy(drop)
        x[..., 0] = torch.where(drop_t, torch.zeros_like(x[..., 0]), x[..., 0])
        x[..., 1] = torch.where(drop_t, torch.zeros_like(x[..., 1]), x[..., 1])
    elif mode == "outage":
        b, t, n = x.shape[:3]
        keep = rng.random((b, 1, n)) >= level
        keep_t = torch.from_numpy(keep)
        x[..., 0] = x[..., 0] * keep_t
        x[..., 1] = x[..., 1] * keep_t
    return x


@torch.no_grad()
def evaluate_corrupted(model, data: TrafficData, device: str, mode: str, level: float,
                       rng: np.random.Generator, batch_size: int = 256) -> dict:
    preds, targets, masks = [], [], []
    for batch in data.iterate("test", batch_size=batch_size):
        x = corrupt(batch["x"], mode, level, rng) if level > 0 else batch["x"]
        t = batch["t"].to(device)
        pred = model(x.to(device), t, None)
        preds.append(pred.float().cpu().numpy())
        targets.append(batch["y"].numpy())
        masks.append(batch["ymask"].numpy())
    pred = data.inverse(np.concatenate(preds))
    target = data.inverse(np.concatenate(targets))
    mask = np.concatenate(masks).astype(bool)
    m = masked_metrics(pred, target, mask)
    ph = per_horizon_metrics(pred, target, mask)
    d = {f"{k}_{r['horizon']}": r[k] for r in ph for k in ("mae", "rmse", "mape")}
    row = {"mae": m["mae"], "rmse": m["rmse"], "mape": m["mape"]}
    row.update(d)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--seed", type=int, default=1, help="which trained seed to evaluate")
    p.add_argument("--short", action="store_true", help="only gwn/stid, one repeat")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for ds in args.datasets:
        data = TrafficData(ds)
        for name in args.models:
            spec = DEFAULT_MODELS[name]
            model, _, tag = load_trained(ds, spec, device, seed=args.seed, data=data)
            if model is None:
                print(f"[skip] {tag} (no checkpoint)")
                continue
            repeats = 1 if args.short else REPEATS
            for mode in ("random", "outage"):
                for level in (0.0,) + LEVELS:
                    for rep in range(1 if level == 0.0 else repeats):
                        # zlib.crc32, not hash(): Python's string hash is salted
                        # per process, which would make the corruption pattern
                        # (and therefore the table) irreproducible.
                        rng = np.random.default_rng(zlib.crc32(f"{mode}|{level}|{rep}".encode()))
                        m = evaluate_corrupted(model, data, device, mode, level, rng)
                        row = {"dataset": ds, "model": name, "mode": mode,
                               "level": level, "repeat": rep, **m}
                        rows.append(row)
                        print(f"[{ds}] {name:8s} {mode:6s} p={level:.1f} rep{rep} "
                              f"mae={m['mae']:.4f} mae60={m['mae_60']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(TABLE_DIR, "robustness.csv")
    df.to_csv(out, index=False)  # overwrite: idempotent rerun
    print(f"wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
