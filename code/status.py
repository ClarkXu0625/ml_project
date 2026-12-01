"""One-glance progress report for the experiment matrix."""
from __future__ import annotations

import glob
import json
import os
import time

from common import CKPT_DIR, LOG_DIR, TABLE_CSV

import run_parallel


def training_processes() -> list[tuple[int, float, str]]:
    """Live run_parallel.py / train.py processes as (pid, minutes_old, cmdline)."""
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for p in psutil.process_iter(["pid", "cmdline", "create_time"]):
        cl = " ".join(p.info["cmdline"] or [])
        if " -c " in cl or "process_iter" in cl:
            continue
        if "run_parallel.py" in cl or "train.py" in cl:
            out.append((p.info["pid"], (time.time() - p.info["create_time"]) / 60, cl))
    return out


def main():
    jobs = run_parallel.build_jobs()
    done = [j for j in jobs if run_parallel.is_done(j)]
    pending = [j for j in jobs if not run_parallel.is_done(j)]
    procs = training_processes()
    print(f"jobs: {len(done)}/{len(jobs)} complete, {len(pending)} pending")
    if procs:
        print(f"processes: {len(procs)} alive")
        for pid, mins, cl in procs:
            print(f"  pid {pid} {mins:6.1f} min  {cl[:70]}")
    else:
        print("processes: NONE -- the queue is not running (crash, reboot or "
              "the background task was closed)")

    # Logs are written per epoch, so the newest one tells us how far the last
    # job got -- but only trust it as "running" when a process actually exists.
    newest = None
    for path in glob.glob(os.path.join(LOG_DIR, "*.out.txt")):
        if os.path.basename(path).startswith(("smoke_", "timing_")):
            continue
        age = time.time() - os.path.getmtime(path)
        if newest is None or age < newest[2]:
            tag = os.path.basename(path)[:-8]
            last = ""
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in reversed(fh.readlines()):
                    if "epoch" in line:
                        last = line.strip()
                        break
            newest = (tag, last, age)
    if newest:
        tag, last, age = newest
        state = "running" if (procs and age < 300) else "STALLED/dead"
        print(f"\nlast log: {tag} ({int(age)}s ago, {state})")
        print(f"  {last}")

    if os.path.exists(TABLE_CSV):
        import pandas as pd
        df = pd.read_csv(TABLE_CSV)
        df = df[~df["tag"].astype(str).str.startswith(("smoke_", "timing_"))]
        df = df.drop_duplicates(subset=["tag"], keep="last")
        print(f"\n{len(df)} scored runs")
        deep = df[df["family"] == "deep"]
        if not deep.empty:
            print(deep[["tag", "test_mae", "mae_15", "mae_30", "mae_60", "best_epoch"]]
                  .to_string(index=False))


if __name__ == "__main__":
    main()
