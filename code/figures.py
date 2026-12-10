"""Figures and report tables from the aggregated experiment outputs.

Every figure is written to results/figures/ as PNG (200 dpi) and PDF, and the
long tables are also rendered as markdown into results/tables/.

Run after aggregate.py / analysis.py / robustness.py:
    python figures.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATASETS, DATA_PROC, FIG_DIR, LOG_DIR, PRED_DIR, TABLE_DIR, load_json
from datasets import TrafficData

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    # Liberation Sans is metric-compatible with Arial, the slide deck's font.
    "font.family": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
})

NAVY = "#1E4FA8"
DARK = "#0E3F8C"
GREY = "#8C97A8"
ORANGE = "#C77C2E"
GREEN = "#2E8B57"
RED = "#B6403A"
LIGHT = "#E8EFF8"

# Slide-deck palette (coursework/presentation/build_deck.js THEME), so the report figures
# and the slides use the same colours: amber = graph-based models, teal =
# graph-free models, grey = baselines and the no-neighbour control, purple =
# random-graph control, red = congestion / historical-average reference.
AMBER = "#E08A00"
AMBER_DARK = "#A35F00"
AMBER_LIGHT = "#F2C27A"
TEAL = "#0F7C8C"
SLATE = "#2E3B4A"
STEEL = "#8A96A3"
SILVER = "#B8C0C8"
PURPLE = "#5B4B8A"
BRAKE = "#C8323C"

FAMILY_COLORS = {"simple": GREY, "lightgbm": ORANGE, "deep": NAVY}
METHOD_COLORS = {
    "last_value": "#6B7785", "hist_avg": "#E59A9F",  # light red: hist. average is red everywhere
    "lightgbm": "#D3D8DD", "lightgbm_neighbor": STEEL,
    "lstm": "#6FB3BD", "dlinear": "#A5D0D6", "stid": TEAL,
    "stgcn": "#E6B85C", "gwn_road": AMBER_DARK, "dcrnn": "#7A4A00",
    "gwn_learned": "#C9A227", "gwn_both": AMBER, "gwn_random": "#8F82B5",
    "gwn_none": "#5E6B78", "gwn_random_matched": PURPLE, "gwn_identity": STEEL,
    "stid_compact": "#5FA8B2",
}
MODEL_LABEL = {
    "last_value": "Last value", "hist_avg": "Hist. average",
    "lightgbm": "LightGBM", "lightgbm_neighbor": "LightGBM + nbrs",
    "lstm": "LSTM", "dlinear": "DLinear", "stid": "STID",
    "stgcn": "STGCN", "gwn_road": "GWN (road)",
    "dcrnn": "DCRNN", "gwn_learned": "GWN (learned)",
    "gwn_both": "GWN (road + learned)",
    "gwn_random": "GWN (random)", "gwn_none": "GWN (no graph)",
    "gwn_random_matched": "GWN (matched random)", "gwn_identity": "GWN (identity)",
    "stid_compact": "STID (compact)",
}
MODEL_LABEL.update({f"{k}_mask": f"{v}, mask-trained" for k, v in list(MODEL_LABEL.items())})
DATASET_LABEL = {"metr-la": "METR-LA", "pems-bay": "PEMS-BAY"}
# main comparison shows the published Graph WaveNet configuration (road +
# adaptive adjacency); the other graph sources live in the ablation figure.
MAIN_ORDER = ["last_value", "hist_avg", "lightgbm", "lightgbm_neighbor",
              "lstm", "dlinear", "stid", "stgcn", "gwn_both", "dcrnn"]


def _save(fig, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {name}.png")


def load_main() -> pd.DataFrame:
    path = os.path.join(TABLE_DIR, "main_results.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["method"] = df["method"].astype(str)
    return df


# ---------------------------------------------------------------------------
def fig_main_bars(main: pd.DataFrame) -> None:
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(main["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(9.2, 3.4), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        sub = main[main["dataset"] == ds]
        methods = [m for m in MAIN_ORDER if m in set(sub["method"])]
        vals = [float(sub[sub["method"] == m]["mae"].iloc[0]) for m in methods]
        errs = [float(sub[sub["method"] == m]["mae_std"].iloc[0]) for m in methods]
        colors = []
        for m in methods:
            fam = sub[sub["method"] == m]["family"].iloc[0]
            colors.append(FAMILY_COLORS.get(fam, NAVY))
        x = np.arange(len(methods))
        ax.bar(x, vals, color=colors, yerr=errs, capsize=2.2, error_kw={"elinewidth": 0.8})
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in methods], rotation=42, ha="right", fontsize=7.5)
        ax.set_ylabel("MAE (mph, all horizons)")
        ax.set_title(DATASET_LABEL.get(ds, ds))
        best = int(np.nanargmin(vals))
        ax.annotate(f"{vals[best]:.2f}", (x[best], vals[best]), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=7, color=colors[best], fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    labels = ["simple", "LightGBM", "deep"]
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.tight_layout()
    _save(fig, "fig1_main_mae")


def fig_horizon_lines(main: pd.DataFrame, methods=("last_value", "hist_avg", "lightgbm_neighbor",
                                                   "lstm", "stid", "gwn_both", "dcrnn")) -> None:
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(main["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(9.2, 3.2), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    horizons = np.array([15, 30, 60])
    for ax, ds in zip(axes, datasets):
        sub = main[main["dataset"] == ds]
        for m in methods:
            g = sub[sub["method"] == m]
            if g.empty:
                continue
            y = np.array([g[f"mae_{h}"].iloc[0] for h in horizons])
            yerr = np.array([g[f"mae_{h}_std"].iloc[0] for h in horizons])
            ax.plot(horizons, y, marker="o", ms=4, lw=1.6, color=METHOD_COLORS.get(m, NAVY),
                    label=MODEL_LABEL.get(m, m))
            ax.fill_between(horizons, y - yerr, y + yerr, color=METHOD_COLORS.get(m, NAVY), alpha=0.12, lw=0)
        ax.set_xticks(horizons)
        ax.set_xlabel("forecast horizon (min)")
        ax.set_ylabel("MAE (mph)")
        ax.set_title(DATASET_LABEL.get(ds, ds))
    axes[-1].legend(fontsize=7.2, loc="upper left", ncol=2)
    fig.tight_layout()
    _save(fig, "fig2_mae_horizon")


def fig_ablation(main: pd.DataFrame) -> None:
    """What each graph source buys over no graph at all.

    Top row: absolute MAE per horizon.  Bottom row: the same numbers with the
    no-graph variant (``gwn_none``) subtracted, which is the effect size of the
    spatial component.  Modes are ordered by how much graph information they
    carry.
    """
    # gwn_random (Bernoulli, unweighted, ~13% denser) is superseded by the
    # edge-count- and weight-matched random graph; it stays in the tables.
    modes = ["gwn_none", "gwn_identity", "gwn_random_matched", "gwn_road", "gwn_learned", "gwn_both"]
    short = {"gwn_none": "none\n(no graph)", "gwn_identity": "identity\ngraph",
             "gwn_random_matched": "matched\nrandom", "gwn_random": "random\ngraph",
             "gwn_road": "road\ngraph", "gwn_learned": "learned\nadjacency",
             "gwn_both": "road +\nlearned"}
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(main["dataset"])]
    if not datasets:
        return
    fig, axes = plt.subplots(2, len(datasets), figsize=(9.2, 5.4), sharex="col")
    if len(datasets) == 1:
        axes = axes[:, None]
    width = 0.26
    alphas = (0.55, 0.75, 0.95)
    for col, ds in enumerate(datasets):
        sub = main[main["dataset"] == ds]
        present = [m for m in modes if m in set(sub["method"])]
        x = np.arange(len(present))
        base = sub[sub["method"] == "gwn_none"]
        for row in (0, 1):
            ax = axes[row, col]
            for j, (h, alpha) in enumerate(zip((15, 30, 60), alphas)):
                vals, errs = [], []
                for m in present:
                    g = sub[sub["method"] == m]
                    v = float(g[f"mae_{h}"].iloc[0]) if not g.empty else np.nan
                    e = float(g[f"mae_{h}_std"].iloc[0]) if not g.empty else 0.0
                    if row == 1:
                        v = v - float(base[f"mae_{h}"].iloc[0])
                    vals.append(v)
                    errs.append(e)
                ax.bar(x + (j - 1) * width, vals, width, color=NAVY, alpha=alpha,
                       yerr=errs, capsize=2, error_kw={"elinewidth": 0.7},
                       label=f"+{h} min")
            if row == 1:
                stid = sub[sub["method"] == "stid"]
                if not stid.empty:
                    d = float(stid["mae_avg3"].iloc[0]) - float(base["mae_avg3"].iloc[0])
                    ax.axhline(d, color=GREEN, lw=1.0, ls="--")
                    ax.text(0.02, d, f" STID (graph-free) {d:+.2f}", color=GREEN,
                            fontsize=6.8, va="bottom", ha="left",
                            transform=ax.get_yaxis_transform(),
                            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0))
                ax.axhline(0, color="#333333", lw=0.8)
                ax.set_ylabel("ΔMAE vs no graph (mph)")
                ax.set_title(f"{DATASET_LABEL.get(ds, ds)} — effect of the spatial component",
                             fontsize=9)
            else:
                ax.set_ylabel("MAE (mph)")
                ax.set_title(DATASET_LABEL.get(ds, ds))
            ax.set_xticks(x)
            ax.set_xticklabels([short.get(m, m) for m in present], fontsize=7.5)
            if row == 1:
                ax.set_ylim(top=max(0.35, ax.get_ylim()[1]))
    axes[0, 0].legend(fontsize=7.5, title="horizon", title_fontsize=7.5,
                      loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    _save(fig, "fig3_graph_ablation")


def fig_conditional(cond: pd.DataFrame, methods=("hist_avg", "lightgbm_neighbor", "stid", "gwn_both")) -> None:
    if cond.empty:
        return
    states = ["free", "transition", "congested"]
    dirs = ["onset", "recovery"]
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(cond["dataset"])]
    fig, axes = plt.subplots(2, len(datasets), figsize=(9.4, 5.2), sharey="row")
    if len(datasets) == 1:
        axes = axes[:, None]
    width = 0.8 / max(len(methods), 1)
    for col, ds in enumerate(datasets):
        for row, (kind, names) in enumerate((("state", states), ("direction", dirs))):
            ax = axes[row, col]
            sub = cond[(cond["dataset"] == ds) & (cond["condition_type"] == kind)]
            x = np.arange(len(names))
            for j, m in enumerate(methods):
                g = sub[sub["method"] == m]
                vals = []
                for nm in names:
                    row_g = g[g["condition"] == nm]
                    vals.append(float(row_g["mae_mean"].iloc[0]) if not row_g.empty else np.nan)
                ax.bar(x + (j - (len(methods) - 1) / 2) * width, vals, width,
                       color=METHOD_COLORS.get(m, NAVY), label=MODEL_LABEL.get(m, m))
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=8)
            if row == 0:
                ax.set_title(DATASET_LABEL.get(ds, ds))
            ax.set_ylabel("MAE (mph)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    _save(fig, "fig4_conditional_state")


def fig_ratio_curve(cond: pd.DataFrame, methods=("last_value", "hist_avg", "stid", "gwn_both", "dcrnn")) -> None:
    if cond.empty:
        return
    sub_all = cond[cond["condition_type"] == "ratio_bin"]
    if sub_all.empty:
        return
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(cond["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(9.2, 3.2), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    centers = np.linspace(0.2, 1.2, 10) + 0.05
    for ax, ds in zip(axes, datasets):
        for m in methods:
            g = sub_all[(sub_all["dataset"] == ds) & (sub_all["method"] == m)]
            if g.empty:
                continue
            g = g.copy()
            g["bin"] = g["condition"].astype(int)
            g = g.sort_values("bin")
            ax.plot(centers[g["bin"].to_numpy()], g["mae_mean"].to_numpy(), marker="o", ms=3.2, lw=1.4,
                    color=METHOD_COLORS.get(m, NAVY), label=MODEL_LABEL.get(m, m))
        ax.axvline(0.6, color=RED, lw=0.7, ls="--")
        ax.axvline(0.8, color=RED, lw=0.7, ls="--")
        ax.text(0.605, ax.get_ylim()[1] * 0.92, "congested", color=RED, fontsize=6.5, rotation=90, va="top")
        ax.text(0.805, ax.get_ylim()[1] * 0.92, "free flow", color=RED, fontsize=6.5, rotation=90, va="top")
        ax.set_xlabel("speed / free-flow reference speed")
        ax.set_ylabel("MAE (mph)")
        ax.set_title(DATASET_LABEL.get(ds, ds))
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "fig5_error_vs_speed_ratio")


def _delta(cond: pd.DataFrame, ds: str, better: str, worse: str,
           pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """MAE(worse) - MAE(better) per (condition_type, condition); positive = graph helps."""
    sub = cond[cond["dataset"] == ds]
    vals, errs = [], []
    for kind, nm in pairs:
        k = sub[sub["condition_type"] == kind]
        a = k[(k["method"] == better) & (k["condition"] == nm)]
        b = k[(k["method"] == worse) & (k["condition"] == nm)]
        if a.empty or b.empty:
            vals.append(np.nan)
            errs.append(0.0)
            continue
        vals.append(float(b["mae_mean"].iloc[0] - a["mae_mean"].iloc[0]))
        errs.append(float(np.hypot(a["mae_std"].iloc[0], b["mae_std"].iloc[0])))
    return np.array(vals), np.array(errs)


def fig_graph_gain(cond: pd.DataFrame) -> None:
    """The central question: where does the graph buy error reduction?

    Left column: gain of the graph model over the strongest graph-free model
    (STID) per traffic state (including congestion onset and recovery).  Right
    column: the same gain as a function of the speed ratio, i.e. how congested
    the target moment is.  A second, cleaner pair compares Graph WaveNet with
    and without its graph (`road` vs `none`).
    """
    if cond.empty:
        return
    pairs_cond = [("state", "free"), ("state", "transition"), ("state", "congested"),
                  ("direction", "onset"), ("direction", "recovery")]
    labels = ["free", "transition", "congested", "onset", "recovery"]
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(cond["dataset"])]
    pairs = [("gwn_both", "stid", "Graph WaveNet vs STID", NAVY),
             ("gwn_both", "gwn_none", "Graph WaveNet vs GWN(none)", GREEN)]
    fig, axes = plt.subplots(2, len(datasets), figsize=(9.4, 5.6))
    if len(datasets) == 1:
        axes = axes[:, None]
    for c, ds in enumerate(datasets):
        ax = axes[0, c]
        x = np.arange(len(labels))
        width = 0.36
        for j, (better, worse, label, color) in enumerate(pairs):
            vals, errs = _delta(cond, ds, better, worse, pairs_cond)
            if np.all(np.isnan(vals)):
                continue
            ax.bar(x + (j - 0.5) * width, vals, width, yerr=errs, capsize=2,
                   error_kw={"elinewidth": 0.7}, color=color, label=label)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("MAE reduction (mph)")
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)} — by traffic state")
        ax.legend(fontsize=6.8)

        ax = axes[1, c]
        sub = cond[(cond["dataset"] == ds) & (cond["condition_type"] == "ratio_bin")]
        centers = np.linspace(0.2, 1.2, 10) + 0.05
        for better, worse, label, color in pairs:
            g = sub[sub["method"] == better]
            h = sub[sub["method"] == worse]
            if g.empty or h.empty:
                continue
            m = g.merge(h, on="condition", suffixes=("_a", "_b"))
            m["bin"] = m["condition"].astype(int)
            m = m.sort_values("bin")
            ax.plot(centers[m["bin"].to_numpy()],
                    (m["mae_mean_b"] - m["mae_mean_a"]).to_numpy(),
                    marker="o", ms=3.4, lw=1.5, color=color, label=label)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.axvline(0.6, color=RED, lw=0.7, ls="--")
        ax.axvline(0.8, color=RED, lw=0.7, ls="--")
        ax.set_xlabel("speed / free-flow reference speed")
        ax.set_ylabel("MAE reduction (mph)")
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)} — by congestion level")
    fig.tight_layout()
    _save(fig, "fig7_graph_gain")


def fig_training_curves(datasets_only=None, model_choices=("lstm", "dlinear", "stid", "stgcn",
                                                           "gwn_both", "dcrnn")) -> None:
    """Validation MAE per epoch, seed 1, one panel per dataset."""
    import glob

    files = sorted(glob.glob(os.path.join(LOG_DIR, "*_s1.json")))
    if not files:
        return
    curves: dict[str, dict[str, list]] = {}
    for path in files:
        stem = os.path.basename(path)[:-5]
        if stem.startswith(("smoke_", "timing_")):
            continue
        ds = stem.split("_s1")[0].split("_")
        dataset = ds[0]
        method = "_".join(ds[1:]) if len(ds) > 2 else ds[1]
        method = method.replace("-", "-")
        if method not in model_choices:
            continue
        log = load_json(path)
        hist = log.get("history") or []
        if not hist:
            continue
        curves.setdefault(dataset, {})[method] = [h["val_mae"] for h in hist]
    if not curves:
        return
    datasets = [d for d in ("metr-la", "pems-bay") if d in curves]
    fig, axes = plt.subplots(1, len(datasets), figsize=(9.2, 3.0), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        for m in model_choices:
            y = curves[ds].get(m)
            if not y:
                continue
            ax.plot(np.arange(1, len(y) + 1), y, lw=1.4, color=METHOD_COLORS.get(m, NAVY),
                    label=MODEL_LABEL.get(m, m))
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation MAE (mph)")
        ax.set_title(DATASET_LABEL.get(ds, ds))
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "fig8_training_curves")


def _per_sensor_mae(path: str) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    z = np.load(path)
    pred = z["pred"].astype(np.float32)
    target = z["target"].astype(np.float32)
    mask = z["mask"].astype(bool)
    err = np.abs(pred - target)
    n = mask.sum(axis=(0, 1))
    tot = np.where(mask, err, 0.0).sum(axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = tot / np.clip(n, 1, None)
    return np.where(n > 0, out, np.nan)


def fig_spatial(fig_spec=("gwn_both", "stid")) -> None:
    """Sensor-level error maps: where on the freeway network the graph helps."""
    better, worse = fig_spec
    datasets = [d for d in ("metr-la", "pems-bay")]
    rows = []
    for ds in datasets:
        e_b = _per_sensor_mae(os.path.join(PRED_DIR, f"{ds}_{better}_s1.npz"))
        e_w = _per_sensor_mae(os.path.join(PRED_DIR, f"{ds}_{worse}_s1.npz"))
        if e_b is None:
            continue
        rows.append((ds, e_b, e_w))
    if not rows:
        return
    fig, axes = plt.subplots(2, len(rows), figsize=(9.4, 6.4))
    if len(rows) == 1:
        axes = axes[:, None]
    for c, (ds, e_b, e_w) in enumerate(rows):
        data = TrafficData(ds)
        lon, lat = data.lon, data.lat

        ax = axes[0, c]
        sc = ax.scatter(lon, lat, c=e_b, s=16, cmap="viridis", linewidths=0)
        ax.set_aspect(1.25)  # latitude/longitude aspect at ~34N
        ax.set_title(f"{DATASET_LABEL[ds]} — {MODEL_LABEL.get(better, better)} MAE per sensor",
                     pad=10)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="MAE (mph)")

        ax = axes[1, c]
        if e_w is not None:
            d = e_w - e_b
            lim = float(np.nanpercentile(np.abs(d), 98)) or 1.0
            sc = ax.scatter(lon, lat, c=d, s=16, cmap="coolwarm", vmin=-lim, vmax=lim,
                            linewidths=0)
            ax.set_title(f"MAE({MODEL_LABEL.get(worse, worse)}) − MAE({MODEL_LABEL.get(better, better)})"
                         "\nred = graph model is better")
            fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="ΔMAE (mph)")
            share = float(np.nanmean(d > 0))
            ax.text(0.02, 0.02, f"{share*100:.0f}% of sensors improve", transform=ax.transAxes,
                    fontsize=7.5, color="#333333")
        ax.set_aspect(1.25)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    _save(fig, "fig9_spatial_error")


def fig_robustness(rob: pd.DataFrame) -> None:
    """All-step MAE under test-time input removal, normal vs mask-trained.

    Each model's seeds are first averaged over the repeats of a level; points
    are the mean over seeds and error bars the s.d. over seeds.  Dashed lines:
    trained on clean inputs; solid: trained with input masking (``_mask``).
    The grey dotted line is the historical average, which uses no recent input.
    """
    if rob.empty:
        return
    datasets = [d for d in ("metr-la", "pems-bay") if d in set(rob["dataset"])]
    # (key, label, colour, also plot the clean-trained run?).  Learned only and
    # matched random are shown mask-trained only, to keep the panels readable.
    models = [("gwn_both", MODEL_LABEL["gwn_both"], AMBER, True),
              ("gwn_learned", MODEL_LABEL["gwn_learned"], METHOD_COLORS["gwn_learned"], False),
              ("gwn_road", MODEL_LABEL["gwn_road"], AMBER_DARK, True),
              ("gwn_random_matched", MODEL_LABEL["gwn_random_matched"], PURPLE, False),
              ("stid", "STID", TEAL, True),
              ("gwn_identity", MODEL_LABEL["gwn_identity"], STEEL, True)]
    # one marker per model, so overlapping lines stay identifiable (also in greyscale)
    markers = {"gwn_both": "o", "gwn_learned": "^", "gwn_road": "s",
               "gwn_random_matched": "D", "stid": "v", "gwn_identity": "P"}
    hist = {}
    main_path = os.path.join(TABLE_DIR, "main_results.csv")
    if os.path.exists(main_path):
        mr = pd.read_csv(main_path)
        for ds in datasets:
            h = mr[(mr["dataset"] == ds) & (mr["method"] == "hist_avg")]
            if not h.empty:
                hist[ds] = float(h["mae"].iloc[0])
    modes = [("random", "random readings removed"), ("outage", "sensors silenced (outage)")]
    fig, axes = plt.subplots(len(modes), len(datasets), figsize=(9.2, 4.7), sharex=True)
    if len(datasets) == 1:
        axes = axes[:, None]
    for r, (mode, mode_label) in enumerate(modes):
        for c, ds in enumerate(datasets):
            ax = axes[r, c]
            sub = rob[(rob["dataset"] == ds) & (rob["mode"] == mode)]
            for key, label, color, show_clean in models:
                for suffix, ls, mfc, tag in (("", "--", "white", ""), ("_mask", "-", color, ", mask-trained")):
                    if suffix == "" and not show_clean:
                        continue
                    g = sub[sub["model"] == key + suffix]
                    if g.empty:
                        continue
                    per_seed = g.groupby(["level", "seed"])["mae"].mean()
                    agg = per_seed.groupby("level").agg(["mean", "std"]).sort_index()
                    ax.errorbar(agg.index * 100, agg["mean"], yerr=agg["std"].fillna(0),
                                marker=markers[key], ms=3.6, lw=1.3, ls=ls, mfc=mfc, capsize=2, color=color,
                                label=label + tag)
            if ds in hist:
                ax.axhline(hist[ds], color=BRAKE, lw=1.0, ls=":")
                ax.text(0.01, hist[ds], " hist. average", color=BRAKE, fontsize=6.8, va="bottom",
                        transform=ax.get_yaxis_transform())
            ax.set_ylabel("MAE, all steps (mph)")
            ax.set_title(f"{DATASET_LABEL.get(ds, ds)} — {mode_label}", fontsize=9)
            if r == len(modes) - 1:
                ax.set_xlabel("% of test inputs removed")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=markers[k], ms=3.6, lw=1.6, label=lab) for k, lab, c, _ in models]
    handles += [Line2D([], [], color=SLATE, marker="o", ms=3.2, lw=1.3, ls="--", mfc="white",
                       label="trained on clean inputs"),
                Line2D([], [], color=SLATE, marker="o", ms=3.2, lw=1.3, label="mask-trained")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "fig6_robustness")


def fig_eda() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4))
    colors = {"metr-la": SLATE, "pems-bay": STEEL}
    for ds in ("metr-la", "pems-bay"):
        data = TrafficData(ds)
        dt = pd.to_datetime(data.timestamps, unit="s")
        hour = dt.hour.to_numpy()
        dow = dt.day_of_week.to_numpy()
        r = np.where(data.mask, data.values / data.free_flow_speed[None, :], np.nan)
        ax = axes[0, 0]
        ax.hist(r[np.isfinite(r)], bins=60, range=(0.2, 1.4), density=True, histtype="step",
                lw=1.4, color=colors[ds], label=DATASET_LABEL[ds])
        ax.axvline(0.6, color=BRAKE, lw=0.8, ls="--")
        ax.axvline(0.8, color=BRAKE, lw=0.8, ls="--")
        ax.set_xlabel("speed / free-flow reference speed")
        ax.set_ylabel("density")
        ax.set_title("(a) Speed ratio distribution")
        ax.legend(fontsize=7)

        ax = axes[0, 1]
        for wd, ls, lab in ((np.isin(dow, [0, 1, 2, 3, 4]), "-", "weekday"),
                            (np.isin(dow, [5, 6]), "--", "weekend")):
            prof = []
            for h in range(24):
                sel = wd & (hour == h)
                if not sel.any():
                    prof.append(np.nan)
                    continue
                sub, sub_mask = data.values[sel], data.mask[sel]
                prof.append(float(sub[sub_mask].mean()) if sub_mask.any() else np.nan)
            ax.plot(range(24), prof, ls=ls, lw=1.5, color=colors[ds], label=f"{DATASET_LABEL[ds]} {lab}")
        ax.set_xlabel("hour of day")
        ax.set_ylabel("mean speed (mph)")
        ax.set_title("(b) Daily speed profile")
        ax.legend(fontsize=6.5)

        ax = axes[1, 0]
        missing = [float(1 - data.mask[hour == h].mean()) if (hour == h).any() else np.nan for h in range(24)]
        ax.plot(range(24), np.array(missing) * 100, lw=1.5, color=colors[ds], label=DATASET_LABEL[ds])
        ax.set_xlabel("hour of day")
        ax.set_ylabel("missing readings (%)")
        ax.set_title("(c) Missing rate by hour")
        ax.legend(fontsize=7)

        ax = axes[1, 1]
        cong = [float((r[hour == h] < 0.6).mean() * 100) if (hour == h).any() else np.nan for h in range(24)]
        ax.plot(range(24), cong, lw=1.5, color=colors[ds], label=DATASET_LABEL[ds])
        ax.set_xlabel("hour of day")
        ax.set_ylabel("congested readings (%)")
        ax.set_title("(d) Congestion share by hour")
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "fig0_data_overview")


# ---------------------------------------------------------------------------
def dataset_table() -> None:
    """Table 1 of the report: dataset and graph statistics."""
    rows = []
    for ds, spec in DATASETS.items():
        path = os.path.join(DATA_PROC, f"{ds}_meta.json")
        if not os.path.exists(path):
            continue
        m = load_json(path)
        rows.append({
            "dataset": DATASET_LABEL.get(ds, ds),
            "period": " - ".join(m["period"][:1] + m["period"][-1:]),
            "sensors": m["num_nodes"],
            "time_steps": m["num_steps"],
            "readings_millions": m["readings_millions"],
            "missing_rate_pct": round(m["missing_rate"] * 100, 2),
            "mean_speed_mph": round(m["speed"]["mean_observed"], 2),
            "std_speed_mph": round(m["speed"]["std_observed"], 2),
            "graph_edges": m["graph"]["edges"],
            "graph_density_pct": round(m["graph"]["density"] * 100, 2),
            "mean_degree": round(m["graph"]["row_degree"]["mean"], 2),
        })
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(TABLE_DIR, "table_dataset.csv"), index=False)


def write_tables(main: pd.DataFrame, cond: pd.DataFrame, rob: pd.DataFrame) -> None:
    if not main.empty:
        rows = []
        for ds, g in main.groupby("dataset", sort=False):
            for _, r in g.iterrows():
                rows.append({
                    "dataset": DATASET_LABEL.get(ds, ds),
                    "method": MODEL_LABEL.get(r["method"], r["method"]),
                    "family": r["family"],
                    "mae15": f"{r['mae_15']:.3f}",
                    "mae30": f"{r['mae_30']:.3f}",
                    "mae60": f"{r['mae_60']:.3f}",
                    "mae": f"{r['mae']:.3f}",
                    "rmse": f"{r['rmse']:.3f}",
                    "mape": f"{r['mape']:.2f}",
                })
        pd.DataFrame(rows).to_csv(os.path.join(TABLE_DIR, "table_main.csv"), index=False)
    if not cond.empty:
        states = cond[cond["condition_type"].isin(["state", "direction"])]
        if not states.empty:
            piv = states.pivot_table(index=["dataset", "method"], columns=["condition_type", "condition"],
                                     values="mae_mean")
            piv.columns = [f"{a}_{b}" for a, b in piv.columns]
            piv.round(3).to_csv(os.path.join(TABLE_DIR, "table_conditional.csv"))
    if not rob.empty:
        agg = (rob.groupby(["dataset", "model", "mode", "level"])[["mae", "mae_15", "mae_30", "mae_60"]]
               .mean().reset_index())
        agg.round(3).to_csv(os.path.join(TABLE_DIR, "table_robustness.csv"), index=False)


def main():
    main_df = load_main()
    import glob

    cond_files = sorted(glob.glob(os.path.join(TABLE_DIR, "conditional_metrics*.csv")))
    cond = (pd.concat([pd.read_csv(p) for p in cond_files], ignore_index=True)
            if cond_files else pd.DataFrame())
    rob_path = os.path.join(TABLE_DIR, "robustness.csv")
    rob = pd.read_csv(rob_path) if os.path.exists(rob_path) else pd.DataFrame()
    if not main_df.empty:
        fig_main_bars(main_df)
        fig_horizon_lines(main_df)
        fig_ablation(main_df)
    if not cond.empty:
        fig_conditional(cond)
        fig_ratio_curve(cond)
        fig_graph_gain(cond)
    if not rob.empty:
        fig_robustness(rob)
    try:
        fig_training_curves()
    except Exception as exc:
        print(f"[warn] training-curve figure failed: {exc}")
    try:
        fig_spatial()
    except Exception as exc:
        print(f"[warn] spatial figure failed: {exc}")
    try:
        fig_eda()
    except Exception as exc:  # EDA only needs the processed data
        print(f"[warn] EDA figure failed: {exc}")
    try:
        dataset_table()
    except Exception as exc:
        print(f"[warn] dataset table failed: {exc}")
    write_tables(main_df, cond, rob)


if __name__ == "__main__":
    main()
