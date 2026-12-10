"""Aggregate per-run metrics into the paper tables (mean +- std over seeds)."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from common import TABLE_DIR, TABLE_CSV

BAD_PREFIXES = ("smoke_", "timing_")
METRICS = ["mae", "rmse", "mape"]


def load_runs() -> pd.DataFrame:
    df = pd.read_csv(TABLE_CSV)
    if "tag" in df.columns:
        df = df[~df["tag"].astype(str).str.startswith(BAD_PREFIXES)]
        # a re-run of the same tag supersedes the earlier row(s)
        df = df.drop_duplicates(subset=["tag"], keep="last")
    return df


def method_name(row) -> str:
    if row["family"] == "deep":
        name = str(row["model"])
        gm = row.get("graph_mode")
        if isinstance(gm, str) and gm and (row["model"] == "gwn" or gm != "road"):
            name = f"{row['model']}_{gm}"     # e.g. gwn_road, stgcn_identity
        # runs trained with input-masking augmentation (train.py --train-mask-max)
        if "_mask_s" in str(row.get("tag", "")):
            name += "_mask"
        return name
    return str(row["model"])


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df.apply(method_name, axis=1)
    keys = ["dataset", "method", "family", "model", "graph_mode"]
    grouped = df.groupby(keys, dropna=False)
    rows = []
    for key, g in grouped:
        row = dict(zip(keys, key))
        row["n_seeds"] = int(g["seed"].nunique())
        row["params"] = int(g["params"].iloc[0])
        row["train_seconds"] = float(g["train_seconds"].mean())
        for metric in METRICS:
            for h in (15, 30, 60):
                col = f"{metric}_{h}"
                row[f"{col}"] = float(g[col].mean())
                row[f"{col}_std"] = float(g[col].std(ddof=0))
            row[f"{metric}"] = float(g[f"test_{metric}"].mean())
            row[f"{metric}_std"] = float(g[f"test_{metric}"].std(ddof=0))
            # mean over the three reported horizons (the number papers quote)
            per_h = g[[f"{metric}_{h}" for h in (15, 30, 60)]].to_numpy()
            row[f"{metric}_avg3"] = float(np.nanmean(per_h))
            row[f"{metric}_avg3_std"] = float(np.nanstd(per_h.mean(axis=1), ddof=0))
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {"simple": 0, "lightgbm": 1, "deep": 2}
    out["_fam"] = out["family"].map(order).fillna(3)
    out = out.sort_values(["dataset", "_fam", "method"]).drop(columns="_fam")
    return out


def to_markdown(agg: pd.DataFrame, metric: str = "mae") -> str:
    lines = []
    for ds, g in agg.groupby("dataset", sort=False):
        lines.append(f"\n### {ds} ({metric.upper()}, mean over seeds)\n")
        head = ("| method | family | 15 min | 30 min | 60 min | avg (15/30/60) | all 12 |\n"
                "|---|---|---|---|---|---|---|\n")
        body = []
        for _, r in g.iterrows():
            cells = []
            for h in (15, 30, 60):
                cells.append(f"{r[f'{metric}_{h}']:.3f}")
            cells.append(f"{r[f'{metric}_avg3']:.3f}")
            cells.append(f"{r[metric]:.3f}")
            body.append(f"| {r['method']} | {r['family']} | " + " | ".join(cells) + " |")
        lines.append(head + "\n".join(body))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", default="mae")
    args = p.parse_args()
    df = load_runs()
    agg = aggregate(df)
    out_csv = os.path.join(TABLE_DIR, "main_results.csv")
    agg.to_csv(out_csv, index=False)
    md = to_markdown(agg, args.metric)
    with open(os.path.join(TABLE_DIR, "main_results.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
