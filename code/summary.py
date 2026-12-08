"""Turn the result tables into a single human-readable summary.

Reads results/tables/*.csv and writes results/RESULTS.md: the main tables, the
graph ablation, the conditional breakdown, the missing-data curves, and one
short answer per question posed in the proposal. Everything in the text is
computed from the files -- nothing is typed in by hand, so re-running it after
more experiments finishes updates the whole document.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from common import (DATASETS, RESULTS, TABLE_DIR, TABLE_CSV)

OUT = os.path.join(RESULTS, "RESULTS.md")

GRAPH_FREE = ["stid", "lstm", "dlinear"]
GRAPH_BASED = ["gwn_road", "gwn_both", "stgcn", "dcrnn"]
SIMPLE = ["last_value", "hist_avg", "lightgbm", "lightgbm_neighbor"]


def load(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def pct(a, b):
    """relative change from b to a, in percent (positive = a is smaller/better)."""
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return float("nan")
    return 100.0 * (b - a) / b


def main_table(main: pd.DataFrame) -> str:
    lines = ["| method | family | MAE 15 | MAE 30 | MAE 60 | MAE avg | RMSE avg | MAPE avg | seeds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in main.iterrows():
        lines.append(
            f"| {r['method']} | {r['family']} | {fmt(r['mae_15'])} | {fmt(r['mae_30'])} | "
            f"{fmt(r['mae_60'])} | {fmt(r.get('mae_avg3'))} | {fmt(r.get('rmse_avg3'))} | "
            f"{fmt(r.get('mape_avg3'), 2)} | {int(r['n_seeds'])} |")
    return "\n".join(lines)


def best_of(main: pd.DataFrame, methods: list[str]) -> tuple[str, float]:
    sub = main[main["method"].isin(methods)]
    if sub.empty:
        return "n/a", float("nan")
    idx = sub["mae"].idxmin()
    return str(sub.loc[idx, "method"]), float(sub.loc[idx, "mae"])


def section_answers(main: pd.DataFrame, cond: pd.DataFrame, rob: pd.DataFrame) -> str:
    out = []
    for ds, g in main.groupby("dataset", sort=False):
        ds_label = DATASETS[ds]["display"]
        gfree_name, gfree = best_of(g, GRAPH_FREE)
        gbase_name, gbase = best_of(g, GRAPH_BASED)
        lgb = g[g["method"] == "lightgbm_neighbor"]
        lgb_mae = float(lgb["mae"].iloc[0]) if not lgb.empty else float("nan")
        out.append(f"\n### {ds_label}\n")
        out.append(
            f"* Best graph-free model: **{gfree_name}** (MAE {fmt(gfree)} mph); "
            f"best graph-based model: **{gbase_name}** (MAE {fmt(gbase)} mph). "
            f"The graph buys {fmt(pct(gbase, gfree), 1)}% MAE over the best graph-free model.")
        if np.isfinite(lgb_mae):
            out.append(
                f"* A pooled LightGBM with neighbour-speed features reaches MAE {fmt(lgb_mae)} mph, "
                f"i.e. {fmt(pct(gbase, lgb_mae), 1)}% worse than {gbase_name} and "
                f"{fmt(pct(gfree, lgb_mae), 1)}% worse than {gfree_name}.")

        ab = g[g["method"].str.startswith("gwn_")]
        if len(ab) >= 2:
            road = ab[ab["method"] == "gwn_road"]
            if not road.empty:
                base = float(road["mae"].iloc[0])
                parts = []
                for m in ["gwn_both", "gwn_learned", "gwn_random_matched", "gwn_random",
                          "gwn_identity", "gwn_none"]:
                    row = ab[ab["method"] == m]
                    if row.empty:
                        continue
                    v = float(row["mae"].iloc[0])
                    parts.append(f"{m.replace('gwn_', '')} {fmt(v)} ({fmt(pct(v, base), 1)}%)")
                if parts:
                    out.append(
                        "* Graph WaveNet with the other graph sources, MAE and change vs the "
                        "road graph in brackets (positive = lower error than the road graph): "
                        + "; ".join(parts) + ".")

        if not cond.empty:
            c = cond[cond["dataset"] == ds]
            for better, worse, label in (("gwn_road", "stid", "GWN(road) vs STID"),
                                         ("gwn_road", "gwn_none", "GWN(road) vs GWN(none)")):
                sub = c[c["condition_type"] == "state"]
                a = sub[(sub["method"] == better)].set_index("condition")["mae_mean"]
                b = sub[(sub["method"] == worse)].set_index("condition")["mae_mean"]
                common = a.index.intersection(b.index)
                if len(common) == 0:
                    continue
                deltas = {k: float(b[k] - a[k]) for k in common}
                best = max(deltas, key=deltas.get)
                worst = min(deltas, key=deltas.get)
                out.append(
                    f"* {label} by traffic state: gain is largest under **{best}** "
                    f"({fmt(deltas[best], 2)} mph) and smallest under **{worst}** "
                    f"({fmt(deltas[worst], 2)} mph).")

        if not rob.empty:
            r = rob[rob["dataset"] == ds]
            if not r.empty:
                for mode, label in (("random", "random input dropout"),
                                    ("outage", "whole-sensor outage")):
                    bits = []
                    for m in ["gwn_both", "gwn_both_mask", "gwn_road", "gwn_road_mask", "gwn_identity",
                              "gwn_identity_mask", "stid", "stid_mask", "lstm", "lstm_mask"]:
                        g2 = r[(r["model"] == m) & (r["mode"] == mode)]
                        if g2.empty:
                            continue
                        base = g2[g2["level"] == 0.0]["mae_60"]
                        top = g2[np.isclose(g2["level"], 0.5)]["mae_60"]
                        if base.empty or top.empty:
                            continue
                        bits.append(f"{fmt(float(top.mean()), 2)} for {m} "
                                    f"(+{fmt(float(top.mean() - base.mean()), 2)})")
                    if bits:
                        out.append(f"* 60-min MAE at 50% {label}: " + "; ".join(bits) + ".")
    return "\n".join(out)


def main():
    main_df = load(os.path.join(TABLE_DIR, "main_results.csv"))
    cond_files = sorted(glob.glob(os.path.join(TABLE_DIR, "conditional_metrics*.csv")))
    cond = (pd.concat([pd.read_csv(p) for p in cond_files], ignore_index=True)
            if cond_files else pd.DataFrame())
    rob = load(os.path.join(TABLE_DIR, "robustness.csv"))
    runs = load(TABLE_CSV)
    runs = runs[~runs["tag"].astype(str).str.startswith(("smoke_", "timing_"))] if not runs.empty else runs

    lines = ["# Experiment results", "",
             "*Auto-generated by `code/summary.py` from `results/tables/*.csv`.*", ""]

    if not runs.empty:
        runs = runs.drop_duplicates(subset=["tag"], keep="last")
        per = runs.groupby(["dataset", "family", "model"]).size()
        lines += ["## 1. What was run", "",
                  f"{len(runs)} runs, {int(runs['tag'].nunique())} unique tags.", "",
                  "| dataset | family | model | runs |", "|---|---|---|---|"]
        for (ds, fam, model), n in per.items():
            lines.append(f"| {ds} | {fam} | {model} | {n} |")
        lines.append("")

    if not main_df.empty:
        lines += ["## 2. Main comparison", ""]
        for ds, g in main_df.groupby("dataset", sort=False):
            lines += [f"### {DATASETS[ds]['display']}", "", main_table(g), ""]

    lines += ["## 3. Answers to the proposal questions", ""]
    if not main_df.empty:
        lines.append(section_answers(main_df, cond, rob))
    else:
        lines.append("(no aggregated results yet)")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
