"""Experiment orchestrator: run every model / seed / dataset combination.

Each run is a separate ``train.py`` subprocess so a crash cannot poison the rest
and memory is released between runs. Logs go to results/logs/<tag>.out.txt.

Examples (from the ``code`` directory):
    python run_all.py --stage graphfree
    python run_all.py --stage graph --seeds 1 2 3 --epochs 100
    python run_all.py --stage ablation --datasets metr-la
    python run_all.py --stage baselines
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from common import CKPT_DIR, DATASETS, LOG_DIR

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

STAGES = {
    "graphfree": [
        ("lstm", {}),
        ("dlinear", {}),
        ("stid", {}),
    ],
    "graph": [
        ("gwn", {"graph_mode": "road"}),
        ("stgcn", {}),
        ("dcrnn", {}),
    ],
    "ablation": [
        ("gwn", {"graph_mode": "learned"}),
        ("gwn", {"graph_mode": "both"}),
        ("gwn", {"graph_mode": "random"}),
        ("gwn", {"graph_mode": "none"}),
    ],
}

# Per-model epoch budgets, used when --epochs is not given explicitly.
EPOCHS = {
    "lstm": 100,
    "dlinear": 100,
    "stid": 100,
    "gwn": 100,
    "stgcn": 100,
    "dcrnn": 60,
}
SAVE_PREDS = True


def run_one(dataset: str, model: str, kwargs: dict, seed: int, epochs: int, force: bool,
            dry_run: bool, num_threads: int = 6) -> bool:
    parts = [dataset, model]
    if kwargs.get("graph_mode"):
        parts.append(kwargs["graph_mode"])
    parts.append(f"s{seed}")
    tag = "_".join(parts)
    ckpt = os.path.join(CKPT_DIR, f"{tag}.pt")
    log_path = os.path.join(LOG_DIR, f"{tag}.out.txt")
    if os.path.exists(ckpt) and not force:
        print(f"[skip] {tag} (checkpoint exists)")
        return True
    cmd = [PYTHON, "train.py", "--dataset", dataset, "--model", model, "--seed", str(seed),
           "--epochs", str(epochs if epochs else EPOCHS.get(model, 100)),
           "--num-threads", str(num_threads),
           "--tag", tag]
    if SAVE_PREDS:
        cmd.append("--save-preds")
    for k, v in kwargs.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    print(f"[run ] {' '.join(cmd[1:])}", flush=True)
    if dry_run:
        return True
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=CODE_DIR, stdout=fh, stderr=subprocess.STDOUT)
    ok = proc.returncode == 0
    print(f"[{'ok  ' if ok else 'FAIL'}] {tag} {time.time() - t0:.0f}s", flush=True)
    if not ok:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            tail = fh.readlines()[-15:]
        print("".join(tail))
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["baselines", "graphfree", "graph", "ablation"])
    p.add_argument("--datasets", nargs="+", default=["metr-la", "pems-bay"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--models", nargs="+", default=None, help="optional model filter")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--num-threads", type=int, default=6, help="torch CPU threads per run")
    args = p.parse_args()

    if args.stage == "baselines":
        for ds in args.datasets:
            print(f"[run ] baselines {ds}", flush=True)
            if not args.dry_run:
                proc = subprocess.run([PYTHON, "baselines.py", "--dataset", ds, "--variants", "all",
                                       "--n-jobs", str(args.n_jobs)], cwd=CODE_DIR)
                if proc.returncode != 0:
                    print(f"[FAIL] baselines {ds}")
        return

    todo = STAGES[args.stage]
    if args.models:
        todo = [(m, kw) for m, kw in todo if m in args.models]
    t0 = time.time()
    n_ok = n_fail = 0
    for ds in args.datasets:
        for model, kwargs in todo:
            for seed in args.seeds:
                ok = run_one(ds, model, kwargs, seed, args.epochs, args.force, args.dry_run,
                             args.num_threads)
                n_ok += int(ok)
                n_fail += int(not ok)
    print(f"=== stage {args.stage}: {n_ok} ok, {n_fail} failed, {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
