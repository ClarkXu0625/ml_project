"""Parallel experiment runner.

The GPU is idle most of the time during a single run (kernel-launch bound, ~5%
SM utilisation), so running several independent training jobs at once costs
almost nothing and cuts the wall-clock of the whole matrix by ~3x.  Each job is
still a separate ``train.py`` subprocess with its own log, checkpoint and
prediction file; only the scheduling is concurrent.

Usage (from the ``code`` directory):
    python run_parallel.py --jobs 3               # run everything still missing
    python run_parallel.py --jobs 3 --dry-run     # list the plan
    python run_parallel.py --jobs 3 --only gwn    # a single model family

Completed runs are detected through ``results/ckpt/<tag>.pt`` so the runner can
be interrupted and restarted at any time.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from common import CKPT_DIR, LOG_DIR, PRED_DIR

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

# (priority, dataset, model, kwargs, seeds, epochs)
# Priority is only used to order the queue; it does not affect correctness.
# The graph ablation comes first: it is the experiment the whole question turns
# on, and everything else is already finished.  PEMS-BAY DCRNN is last and runs
# a single seed (325 nodes, fp32, ~2 min/epoch); METR-LA DCRNN has two.
PLAN = [
    ("ablation", "metr-la", "gwn", {"graph_mode": "none"}, (1, 2), 60),
    ("ablation", "metr-la", "gwn", {"graph_mode": "learned"}, (1, 2), 60),
    ("ablation", "metr-la", "gwn", {"graph_mode": "both"}, (1, 2), 60),
    ("ablation", "metr-la", "gwn", {"graph_mode": "random"}, (1, 2), 60),
    ("ablation", "pems-bay", "gwn", {"graph_mode": "none"}, (1, 2), 60),
    ("ablation", "pems-bay", "gwn", {"graph_mode": "learned"}, (1, 2), 60),
    ("ablation", "pems-bay", "gwn", {"graph_mode": "both"}, (1, 2), 60),
    ("ablation", "pems-bay", "gwn", {"graph_mode": "random"}, (1, 2), 60),
    ("main", "pems-bay", "dcrnn", {}, (1,), 50),
    # completed earlier (kept here so the plan stays a complete description)
    ("main", "metr-la", "gwn", {"graph_mode": "road"}, (1, 2, 3), 60),
    ("main", "pems-bay", "gwn", {"graph_mode": "road"}, (1, 2, 3), 60),
    ("main", "metr-la", "stid", {}, (1, 2, 3), 60),
    ("main", "metr-la", "dlinear", {}, (1, 2, 3), 60),
    ("main", "metr-la", "lstm", {}, (1, 2, 3), 60),
    ("main", "pems-bay", "stid", {}, (1, 2, 3), 60),
    ("main", "pems-bay", "dlinear", {}, (1, 2, 3), 60),
    ("main", "pems-bay", "lstm", {}, (1, 2, 3), 60),
    ("main", "metr-la", "stgcn", {}, (1, 2, 3), 60),
    ("main", "pems-bay", "stgcn", {}, (1, 2, 3), 60),
    ("main", "metr-la", "dcrnn", {}, (1, 2), 50),
]


def tag_of(dataset, model, kwargs, seed):
    parts = [dataset, model]
    if kwargs.get("graph_mode"):
        parts.append(kwargs["graph_mode"])
    parts.append(f"s{seed}")
    return "_".join(parts)


def build_jobs(only=None, datasets=None):
    jobs = []
    for stage, ds, model, kw, seeds, epochs in PLAN:
        if only and model not in only:
            continue
        if datasets and ds not in datasets:
            continue
        for seed in seeds:
            jobs.append({"stage": stage, "dataset": ds, "model": model, "kwargs": kw,
                         "seed": seed, "epochs": epochs,
                         "tag": tag_of(ds, model, kw, seed)})
    return jobs


def is_done(job) -> bool:
    return os.path.exists(os.path.join(CKPT_DIR, job["tag"] + ".pt")) and \
        os.path.exists(os.path.join(LOG_DIR, job["tag"] + ".json"))


def last_progress(tag: str) -> str:
    """Last epoch line of a running job, for the heartbeat message."""
    path = os.path.join(LOG_DIR, tag + ".out.txt")
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in reversed(fh.readlines()):
                if "epoch" in line:
                    return line.strip()
    except OSError:
        pass
    return "(no output yet)"


def launch(job, num_threads: int):
    cmd = [PYTHON, "train.py", "--dataset", job["dataset"], "--model", job["model"],
           "--seed", str(job["seed"]), "--epochs", str(job["epochs"]),
           "--num-threads", str(num_threads), "--tag", job["tag"], "--save-preds"]
    for k, v in job["kwargs"].items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    log_path = os.path.join(LOG_DIR, job["tag"] + ".out.txt")
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=CODE_DIR, stdout=fh, stderr=subprocess.STDOUT)
    return proc, fh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3, help="max concurrent training jobs")
    p.add_argument("--num-threads", type=int, default=4, help="torch threads per job")
    p.add_argument("--only", nargs="+", default=None, help="filter by model name")
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--stage", default=None, help="main / ablation")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    jobs = build_jobs(args.only, args.datasets)
    if args.stage:
        jobs = [j for j in jobs if j["stage"] == args.stage]
    pending = [j for j in jobs if not is_done(j)]
    done = len(jobs) - len(pending)
    print(f"{len(jobs)} jobs in plan, {done} already complete, {len(pending)} to run",
          flush=True)
    if args.dry_run:
        for j in pending:
            print(f"  {j['tag']:34s} {j['model']:8s} {j['epochs']}ep seed{j['seed']}")
        return

    queue_log = os.path.join(LOG_DIR, "queue_parallel.txt")
    with open(queue_log, "a", encoding="utf-8") as fh:
        fh.write(f"# start {time.strftime('%Y-%m-%d %H:%M:%S')} jobs={args.jobs} "
                 f"pending={len(pending)}\n")

    running = []
    t_start = time.time()
    last_beat = time.time()
    n_ok = n_fail = 0
    while pending or running:
        while pending and len(running) < args.jobs:
            job = pending.pop(0)
            proc, fh = launch(job, args.num_threads)
            running.append({"job": job, "proc": proc, "fh": fh, "t0": time.time()})
            print(f"[start] {job['tag']} ({len(running)} running, {len(pending)} queued)",
                  flush=True)

        time.sleep(5)
        # heartbeat: a long run prints nothing for up to an hour, which makes the
        # console look frozen even though the GPU is busy.
        if time.time() - last_beat >= 300:
            last_beat = time.time()
            for item in running:
                tag = item["job"]["tag"]
                print(f"[beat ] {tag} running {(time.time()-item['t0'])/60:.0f} min | "
                      f"{last_progress(tag)}", flush=True)
        for item in list(running):
            rc = item["proc"].poll()
            if rc is None:
                continue
            item["fh"].close()
            running.remove(item)
            dt = time.time() - item["t0"]
            ok = rc == 0
            if not ok:
                # A few models (all LSTM runs so far) abort inside CUDA teardown
                # *after* the metrics row, json log and prediction file are all
                # written.  Judge those by their artifacts, not by the exit code.
                ok = is_done(item["job"]) and os.path.exists(
                    os.path.join(PRED_DIR, item["job"]["tag"] + ".npz"))
                if ok:
                    print(f"[note] {item['job']['tag']} exited with code {rc} after "
                          f"writing all artifacts (teardown crash) -- counted as ok")
            n_ok += int(ok)
            n_fail += int(not ok)
            print(f"[{'ok  ' if ok else 'FAIL'}] {item['job']['tag']} {dt/60:.1f} min", flush=True)
            if not ok:
                tail = ""
                try:
                    with open(os.path.join(LOG_DIR, item["job"]["tag"] + ".out.txt"),
                              encoding="utf-8", errors="replace") as fh:
                        tail = "".join(fh.readlines()[-12:])
                except OSError:
                    pass
                print(tail, flush=True)
            with open(queue_log, "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {item['job']['tag']} "
                         f"{'ok' if ok else 'FAIL'} {dt/60:.1f}min\n")

    total = (time.time() - t_start) / 60
    msg = f"=== {n_ok} ok, {n_fail} failed, {total:.0f} min wall clock ==="
    print(msg, flush=True)
    with open(queue_log, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


if __name__ == "__main__":
    main()
