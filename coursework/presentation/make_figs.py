"""Explanatory figures for slides 1-5 (real METR-LA data; illustrations, not results).

Run from code/:  ../.venv/bin/python ../coursework/presentation/make_figs.py
Writes PNGs to coursework/presentation/figs/.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
from datasets import TrafficData                       # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#1C2530", "#2E3B4A", "#DDE2E7"
AMBER, TEAL, RED, GREEN, GREY, PURPLE = "#E08A00", "#0F7C8C", "#C8323C", "#3E8E5A", "#8A96A3", "#5B4B8A"
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 11, "axes.edgecolor": GREY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})

d = TrafficData("metr-la")
ts = pd.to_datetime(d.timestamps, unit="s")
off = (d.adj > 0) & ~np.eye(d.num_nodes, dtype=bool)
ratio = np.where(d.mask, d.values / d.free_flow_speed[None], np.nan)


def save(fig, name, transparent=False):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.03, transparent=transparent)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ sensor map
def sensor_map(t_idx, name, dark=False, w=4.6, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h))
    i, j = np.nonzero(off)
    segs = [[(d.lon[a], d.lat[a]), (d.lon[b], d.lat[b])] for a, b in zip(i, j)]
    ax.add_collection(LineCollection(segs, colors="#5A6B7D" if dark else "#B9C2CB", linewidths=0.6, zorder=1))
    r = ratio[t_idx]
    ok = ~np.isnan(r)                  # sensors without a reading are drawn hollow
    cols = np.where(r[ok] > 0.8, GREEN, np.where(r[ok] < 0.6, RED, AMBER))   # analysis.py thresholds
    ax.scatter(d.lon[ok], d.lat[ok], c=cols, s=22,
               edgecolors="#1C2530" if dark else "white", linewidths=0.5, zorder=2)
    ax.scatter(d.lon[~ok], d.lat[~ok], s=18, facecolors="none", edgecolors=GREY, linewidths=0.8, zorder=2)
    ax.set_aspect(1 / np.cos(np.deg2rad(d.lat.mean())))
    ax.axis("off")
    save(fig, name, transparent=dark)


T_RUSH = int(np.nonzero(ts == pd.Timestamp("2012-05-17 17:40"))[0][0])
sensor_map(T_RUSH, "map_rush.png")
sensor_map(T_RUSH, "map_rush_dark.png", dark=True, w=5.2, h=4.2)

# ------------------------------------------------------------------ input / forecast window
# Test-period example (chosen by scanning for a road neighbour that slows down inside the
# input window while the target is still free-flowing): sensor index 136, neighbour 93.
idx = np.nonzero(ts.normalize() == pd.Timestamp("2012-06-04"))[0]
now = int(np.nonzero(ts == pd.Timestamp("2012-06-04 16:30"))[0][0])
tgt, nbr = 136, 93
assert off[nbr, tgt] or off[tgt, nbr]


def window_fig():
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    hrs = (ts[idx] - ts[idx][0]).total_seconds() / 3600
    sel = (hrs >= 14) & (hrs <= 19)
    h = hrs[sel]
    tn = (ts[now] - ts[idx][0]).total_seconds() / 3600
    ax.axvspan(tn - 1, tn, color=TEAL, alpha=0.13, lw=0)
    ax.axvspan(tn, tn + 1, color=AMBER, alpha=0.16, lw=0)
    v_n = np.where(d.mask[idx][sel, nbr], d.values[idx][sel, nbr], np.nan)
    v_t = np.where(d.mask[idx][sel, tgt], d.values[idx][sel, tgt], np.nan)
    ax.plot(h, v_n, color=GREY, lw=1.5, label="neighbouring sensor")
    ax.plot(h, v_t, color="#9FB9BE", lw=1.6, label="our sensor")
    inp = (h >= tn - 1 - 1e-9) & (h <= tn + 1e-9)
    out = (h >= tn - 1e-9) & (h <= tn + 1 + 1e-9)
    ax.plot(h[inp], v_t[inp], color=TEAL, lw=2.6, label="input")
    ax.plot(h[out], v_t[out], color=AMBER, lw=2.6, ls=(0, (3, 1.5)), label="to forecast")
    ax.axvline(tn, color=INK, lw=1)
    ax.text(tn - 0.5, 84, "past 60 min", ha="center", va="top", fontsize=9.5, color=TEAL, fontweight="bold")
    ax.text(tn + 0.5, 84, "next 60 min", ha="center", va="top", fontsize=9.5, color="#A86600", fontweight="bold")
    ax.set_ylim(0, 86)
    ax.set_xlim(14, 19)
    ax.set_xticks([14, 15, 16, 17, 18, 19])
    ax.set_xticklabels(["2 pm", "3 pm", "4 pm", "5 pm", "6 pm", "7 pm"])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("speed (mph)")
    ax.legend(loc="lower left", fontsize=8.5, frameon=False, ncol=1)
    save(fig, "window.png")


window_fig()

# ------------------------------------------------------------------ schematic road network
# Two freeways crossing at node 3. Road edges join consecutive sensors on a freeway.
NODES = np.array([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0),
                  (1.4, 2.0), (2.2, 1.0), (3.8, -1.0), (4.6, -2.0)], float)
ROADS = [[0, 1, 2, 3, 4, 5, 6], [7, 8, 3, 9, 10]]
ROAD_E = [(r[i], r[i + 1]) for r in ROADS for i in range(len(r) - 1)]
g = np.random.default_rng(7)
W = g.uniform(0.35, 1.0, len(ROAD_E))              # edge weights (line width)
nN, mE = len(NODES), len(ROAD_E)
pairs = [(a, b) for a in range(nN) for b in range(a + 1, nN)]
road_set = {tuple(sorted(e)) for e in ROAD_E}
non_road = [p for p in pairs if p not in road_set]
RAND_E = [pairs[i] for i in np.random.default_rng(11).choice(len(pairs), mE, replace=False)]
RAND_W = np.random.default_rng(12).permutation(W)   # same weights, shuffled
LEARN_E = [non_road[i] for i in np.random.default_rng(5).choice(len(non_road), mE - 1, replace=False)] + [(4, 5)]
LEARN_W = np.random.default_rng(6).uniform(0.35, 1.0, mE)


def base(ax, node_cols=None, sizes=None):
    for r in ROADS:
        ax.plot(NODES[r, 0], NODES[r, 1], color="#E9ECEF", lw=9, solid_capstyle="round", zorder=0)
    ax.scatter(NODES[:, 0], NODES[:, 1], s=sizes if sizes is not None else 60,
               c=node_cols if node_cols is not None else GREY, edgecolors="white", linewidths=1, zorder=3)
    ax.set_xlim(-0.4, 6.4)
    ax.set_ylim(-2.4, 2.4)
    ax.set_aspect("equal")
    ax.axis("off")


def edges(ax, E, Wt, col, curved=False):
    for (a, b), w in zip(E, Wt):
        rad = 0.25 if curved else 0.0
        ax.annotate("", xy=NODES[b], xytext=NODES[a],
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8 + 2.6 * w,
                                    connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4), zorder=2)


fig, axes = plt.subplots(1, 5, figsize=(10, 2.1))
for ax, (name, E, Wt, col) in zip(axes, [
        ("none", [], [], GREY), ("random", RAND_E, RAND_W, PURPLE), ("road", ROAD_E, W, AMBER),
        ("learned", LEARN_E, LEARN_W, TEAL), ("road + learned", None, None, None)]):
    base(ax)
    if E is None:
        edges(ax, ROAD_E, W, AMBER)
        edges(ax, LEARN_E, LEARN_W, TEAL, curved=True)
    else:
        edges(ax, E, Wt, col, curved=(name in ("random", "learned")))
save(fig, "graph_swap.png")

# What each model family sees when forecasting sensor 5 (dark).
TGT = 5
fig, axes = plt.subplots(1, 2, figsize=(5.2, 1.9))
cols = ["#D5DAE0"] * nN
cols[TGT] = INK
sz = [60] * nN
sz[TGT] = 150
base(axes[0], cols, sz)
hood = [4, 6, 3]
cols2 = [GREY] * nN
for v in hood:
    cols2[v] = AMBER
cols2[TGT] = INK
base(axes[1], cols2, sz)
for a, b in [(4, 5), (6, 5), (3, 4)]:
    axes[1].annotate("", xy=NODES[b], xytext=NODES[a],
                     arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2.6, mutation_scale=14,
                                     shrinkA=5, shrinkB=7), zorder=2)
save(fig, "what_models_see.png")

# ------------------------------------------------------------------ traffic states on one sensor-day
fig, ax = plt.subplots(figsize=(3.7, 1.75))
hrs = (ts[idx] - ts[idx][0]).total_seconds() / 3600
v = np.where(d.mask[idx, tgt], d.values[idx, tgt], np.nan)
ff = d.free_flow_speed[tgt]
ax.axhspan(0.8 * ff, 80, color=GREEN, alpha=0.10, lw=0)
ax.axhspan(0.6 * ff, 0.8 * ff, color=AMBER, alpha=0.13, lw=0)
ax.axhspan(0, 0.6 * ff, color=RED, alpha=0.10, lw=0)
r = v / ff
c = np.where(r > 0.8, GREEN, np.where(r < 0.6, RED, AMBER))
ax.scatter(hrs, v, c=c, s=5, lw=0)
ymax = max(np.nanmax(v), ff) + 4
ax.set_ylim(0, ymax)
for y, lab, col in [((0.8 * ff + ymax) / 2, "free flow  > 0.8 × sensor's free-flow speed", GREEN),
                    (0.7 * ff, "transition", "#A86600"),
                    (0.3 * ff, "congested  < 0.6 ×", RED)]:
    ax.text(0.3, y, lab, va="center", fontsize=8.5, color=col, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax.set_xlim(0, 24)
ax.set_xticks([0, 6, 12, 18, 24])
ax.set_xticklabels(["0h", "6h", "12h", "18h", "24h"])
ax.set_ylabel("speed (mph)")
save(fig, "traffic_states.png")

# ------------------------------------------------------------------ missing-input patterns (schematic)
g = np.random.default_rng(3)
N, T, p = 10, 12, 0.3
clean = np.ones((N, T))
rnd = (g.random((N, T)) >= p).astype(float)
out = np.ones((N, T))
out[g.choice(N, int(round(p * N)), replace=False)] = 0
fig, axes = plt.subplots(1, 3, figsize=(3.6, 1.75))
cm = matplotlib.colors.ListedColormap(["#F1F3F5", TEAL])
for ax, M, t in zip(axes, [clean, rnd, out], ["all observed", "random\nreadings", "whole\nsensors"]):
    ax.imshow(M, cmap=cm, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, T, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(t, fontsize=9, color=INK, pad=3)
axes[0].set_ylabel("sensors", fontsize=9)
for ax in axes:
    ax.set_xlabel("12 steps", fontsize=8.5)
save(fig, "missing_patterns.png")

# Split dates for the timeline on slide 3.
for ds in ("metr-la", "pems-bay"):
    dd = TrafficData(ds)
    t2 = pd.to_datetime(dd.timestamps, unit="s")
    print(ds, {k: (str(t2[a].date()), str(t2[b].date())) for k, (a, b) in dd.split_bounds.items()})
print("target sensor", d.sensor_ids[tgt], "neighbour", d.sensor_ids[nbr])
