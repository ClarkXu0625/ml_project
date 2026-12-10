"""Follow-up experiment runner (multi-GPU, shared server).

Runs the follow-up matrix into a separate results root so the original study's
results stay untouched:

  * every deep model, 3 seeds, epoch cap 200 (early stopping patience 10)
  * STID as published (``stid``) and our earlier compact STID (``stid_compact``)
  * Graph WaveNet with seven graph modes, incl. ``random_matched`` and ``identity``
  * round 3: GWN with partly rewired road graphs (``rewire10/25/50``), and STGCN /
    DCRNN with the ``random_matched`` and ``identity`` graphs
  * input-masking-trained variants (``--train-mask-max 0.5``) of gwn_both,
    gwn_road, gwn_none, stid, lstm, gwn_random_matched, gwn_learned, gwn_identity

Scheduling: jobs are spread over the GPUs, at most ``max_per_gpu`` of ours per GPU.
Before every launch the GPU's current memory use is read from nvidia-smi and the
job is only started if  used + (estimates of our jobs launched in the last 3 min,
which may not have allocated yet) + this job's estimate  stays below
total - headroom.  ``max_per_gpu`` and ``headroom_gb`` can be changed while the
runner is alive by editing <results>/logs/followup_control.json (the file is
rewritten from the command line at start-up).

Safety: one runner per results root (file lock); refuses to start while a
train.py for a pending tag is still alive; SIGTERM terminates the children;
a failed job is retried once on a different GPU; a GPU with 3 fast failures in
a row is taken out of rotation; hung jobs are killed.

Usage (from the ``code`` directory):
    python run_followup.py --results ../results_v2 --dry-run
    python run_followup.py --results ../results_v2 --gpus 0 1 2 3 --max-per-gpu 6
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
SEEDS = (1, 2, 3)
EPOCHS = 200

DEEP = [("dcrnn", None), ("gwn", "both"), ("gwn", "learned"), ("gwn", "road"),
        ("gwn", "random"), ("gwn", "random_matched"), ("gwn", "identity"), ("gwn", "none"),
        ("stgcn", None),
        ("lstm", None), ("stid", None), ("stid_compact", None), ("dlinear", None)]
MASKED = [("gwn", "both"), ("gwn", "road"), ("gwn", "none"), ("stid", None), ("lstm", None),
          # round 2: attribute outage robustness (road vs random vs learned vs self-only)
          ("gwn", "random_matched"), ("gwn", "learned"), ("gwn", "identity")]

# round 3 (reviewer feedback): partially rewired road graphs for GWN, and the graph
# controls (matched random, identity) on the other two graph models
DEEP += [("gwn", "rewire10"), ("gwn", "rewire25"), ("gwn", "rewire50"),
         ("stgcn", "random_matched"), ("stgcn", "identity"),
         ("dcrnn", "random_matched"), ("dcrnn", "identity")]

# Rough relative cost (minutes per run on the original RTX 4060 Ti) -- only used to
# start the longest jobs first so the tail of the night is short.
COST = {"dcrnn": 300, "gwn": 60, "stgcn": 45, "lstm": 25, "stid": 12, "stid_compact": 10,
        "dlinear": 4}
# Per-job GPU memory reservation in GB (measured peaks + CUDA context + slack).
MEM_GB = {"dcrnn": 8, "gwn": 5, "stgcn": 5, "lstm": 8, "stid": 3, "stid_compact": 3,
          "dlinear": 3}


def tag_of(ds, model, gm, mask):
    parts = [ds, model] + ([gm] if gm else []) + (["mask"] if mask else [])
    return "_".join(parts)


def build_jobs():
    jobs = []
    for ds in ("pems-bay", "metr-la"):
        for model, gm in DEEP:
            for s in SEEDS:
                jobs.append(dict(dataset=ds, model=model, graph_mode=gm, mask=0.0, seed=s))
        for model, gm in MASKED:
            for s in SEEDS:
                jobs.append(dict(dataset=ds, model=model, graph_mode=gm, mask=0.5, seed=s))
    for j in jobs:
        j["tag"] = tag_of(j["dataset"], j["model"], j["graph_mode"], j["mask"]) + f"_s{j['seed']}"
        size = 1.6 if j["dataset"] == "pems-bay" else 1.0
        j["cost"] = COST[j["model"]] * size
    jobs.sort(key=lambda j: (-j["cost"], j["seed"], j["tag"]))   # longest first
    return jobs


def gpu_mem(gpu: int):
    out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         check=True, timeout=60).stdout.strip().split(",")
    return float(out[0]) / 1024.0, float(out[1]) / 1024.0      # GB


def read_control(path, defaults):
    try:
        with open(path, encoding="utf-8") as fh:
            c = json.load(fh)
        return {k: type(v)(c.get(k, v)) for k, v in defaults.items()}
    except (OSError, ValueError, TypeError):
        return dict(defaults)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="results root for the follow-up")
    p.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--max-per-gpu", type=int, default=6)
    p.add_argument("--headroom-gb", type=float, default=8.0)
    p.add_argument("--num-threads", type=int, default=2)
    p.add_argument("--max-hours-per-job", type=float, default=9.0,
                   help="kill a job that runs longer than this (hung process)")
    p.add_argument("--only", nargs="+", default=None, help="exact tags to run")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    results = os.path.abspath(args.results)
    env = dict(os.environ, TRAFFIC_RESULTS=results, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    ckpt_dir, log_dir = os.path.join(results, "ckpt"), os.path.join(results, "logs")
    pred_dir = os.path.join(results, "preds")
    for d in (ckpt_dir, log_dir, pred_dir, os.path.join(results, "tables")):
        os.makedirs(d, exist_ok=True)

    def is_done(job):
        return all(os.path.exists(x) for x in (
            os.path.join(ckpt_dir, job["tag"] + ".pt"),
            os.path.join(log_dir, job["tag"] + ".json"),
            os.path.join(pred_dir, job["tag"] + ".npz")))

    def artifact_age(job):
        try:
            return time.time() - os.path.getmtime(os.path.join(pred_dir, job["tag"] + ".npz"))
        except OSError:
            return 0.0

    jobs = build_jobs()
    if args.only:
        jobs = [j for j in jobs if j["tag"] in set(args.only)]
    pending = [j for j in jobs if not is_done(j)]
    print(f"{len(jobs)} jobs in plan, {len(jobs) - len(pending)} complete, "
          f"{len(pending)} to run", flush=True)
    if args.dry_run:
        for j in pending:
            print(f"  {j['tag']:40s} cost~{j['cost']:.0f} mem~{MEM_GB[j['model']]}GB")
        return

    # one runner per results root: a second copy would relaunch running tags and
    # two processes would write the same checkpoint
    lock_fh = open(os.path.join(log_dir, "run_followup.lock"), "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another run_followup.py is already running on this results root")
    live = subprocess.run(["pgrep", "-af", "train.py"], capture_output=True, text=True).stdout
    alive = [j["tag"] for j in pending if f"--tag {j['tag']} " in live]
    if alive:
        sys.exit("train.py still running for: " + ", ".join(alive))

    control_path = os.path.join(log_dir, "followup_control.json")
    defaults = {"max_per_gpu": args.max_per_gpu, "headroom_gb": args.headroom_gb}
    with open(control_path, "w", encoding="utf-8") as fh:     # CLI values win at start-up
        json.dump(defaults, fh, indent=2)
    queue_log = os.path.join(log_dir, "queue_followup.txt")

    def log(msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(queue_log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    running = []           # dicts: job, proc, fh, gpu, t0
    attempts = {}          # tag -> failed attempts so far
    failed_gpu = {}        # tag -> gpu of its last failed attempt
    quick_fails = {g: 0 for g in args.gpus}
    disabled = set()

    def shutdown(signum, frame):
        log(f"signal {signum}: terminating {len(running)} child jobs")
        for r in running:
            r["proc"].terminate()
        sys.exit(1)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def try_launch(job, ctl) -> bool:
        need = MEM_GB[job["model"]]
        gpus = [g for g in args.gpus if g not in disabled and g != failed_gpu.get(job["tag"])]
        if not gpus:                       # only the GPU it failed on is left
            gpus = [g for g in args.gpus if g not in disabled]
        for g in sorted(gpus, key=lambda g: sum(r["gpu"] == g for r in running)):
            ours = [r for r in running if r["gpu"] == g]
            if len(ours) >= ctl["max_per_gpu"]:
                continue
            try:
                used, total = gpu_mem(g)
            except Exception as exc:       # nvidia-smi hiccup or hang: try later
                log(f"[warn ] nvidia-smi failed for gpu {g}: {exc}")
                continue
            fresh = sum(MEM_GB[r["job"]["model"]] for r in ours if time.time() - r["t0"] < 180)
            if used + fresh + need > total - ctl["headroom_gb"]:
                continue
            cmd = [PYTHON, "train.py", "--dataset", job["dataset"], "--model", job["model"],
                   "--seed", str(job["seed"]), "--epochs", str(EPOCHS), "--patience", "10",
                   "--num-threads", str(args.num_threads), "--tag", job["tag"], "--save-preds"]
            if job["graph_mode"]:
                cmd += ["--graph-mode", job["graph_mode"]]
            if job["mask"]:
                cmd += ["--train-mask-max", str(job["mask"])]
            out_path = os.path.join(log_dir, job["tag"] + ".out.txt")
            if attempts.get(job["tag"]) and os.path.exists(out_path):
                os.replace(out_path, out_path + f".attempt{attempts[job['tag']]}")
            fh = open(out_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=CODE_DIR, stdout=fh, stderr=subprocess.STDOUT,
                                    env=dict(env, CUDA_VISIBLE_DEVICES=str(g)))
            running.append({"job": job, "proc": proc, "fh": fh, "gpu": g, "t0": time.time()})
            pending.remove(job)
            log(f"[start] {job['tag']} gpu{g} (gpu mem {used:.1f}+{fresh:.0f}+{need} of "
                f"{total:.0f} GB; ours on gpu {len(ours) + 1}; {len(pending)} queued)")
            return True
        return False

    log(f"start: {len(pending)} pending, gpus={args.gpus}, results={results}, control={defaults}")
    last_ctl = dict(defaults)
    n_ok = n_fail = 0
    last_beat = 0.0
    stalled_since = None
    t_start = time.time()
    while pending or running:
        ctl = read_control(control_path, defaults)
        if ctl != last_ctl:
            log(f"control changed: {ctl}")
            last_ctl = dict(ctl)
        # ---- launch as many jobs as the limits allow (first that fits) -------
        launched = True
        while pending and launched:
            launched = any(try_launch(job, ctl) for job in list(pending))
        if pending and not running:
            stalled_since = stalled_since or time.time()
            if time.time() - stalled_since > 1800:
                log(f"[warn ] nothing running and nothing fits for 30 min "
                    f"(disabled gpus: {sorted(disabled)})")
                stalled_since = time.time()
        else:
            stalled_since = None

        time.sleep(10)
        # ---- heartbeat -------------------------------------------------------
        if time.time() - last_beat >= 600:
            last_beat = time.time()
            mems = []
            for g in args.gpus:
                try:
                    u, t = gpu_mem(g)
                    mems.append(f"gpu{g} {u:.0f}/{t:.0f}GB x{sum(r['gpu'] == g for r in running)}")
                except Exception:
                    mems.append(f"gpu{g} ?")
            log(f"[beat ] {len(running)} running, {len(pending)} queued, {n_ok} ok, "
                f"{n_fail} failed, {(time.time() - t_start) / 3600:.1f} h | " + " | ".join(mems))
        # ---- reap finished (or hung) jobs ------------------------------------
        for r in list(running):
            job = r["job"]
            rc = r["proc"].poll()
            if rc is None:
                age = time.time() - r["t0"]
                # artifacts written >10 min ago but the process never exited
                # (CUDA teardown hang), or the job exceeded its wall-time limit
                done_hang = is_done(job) and artifact_age(job) > 600
                if not (done_hang or age > args.max_hours_per_job * 3600):
                    continue
                log(f"[kill ] {job['tag']} (done_hang={done_hang}, {age / 3600:.1f} h)")
                r["proc"].kill()
                r["proc"].wait()
                rc = r["proc"].returncode
            r["fh"].close()
            running.remove(r)
            ok = is_done(job)    # judge by artifacts (LSTM can crash in CUDA teardown)
            dt = (time.time() - r["t0"]) / 60
            if ok:
                n_ok += 1
                quick_fails[r["gpu"]] = 0
                log(f"[ok   ] {job['tag']} gpu{r['gpu']} {dt:.1f} min (rc={rc})")
                continue
            attempts[job["tag"]] = attempts.get(job["tag"], 0) + 1
            failed_gpu[job["tag"]] = r["gpu"]
            if dt < 5:
                quick_fails[r["gpu"]] += 1
                if quick_fails[r["gpu"]] >= 3 and r["gpu"] not in disabled:
                    disabled.add(r["gpu"])
                    log(f"[warn ] gpu{r['gpu']} disabled after 3 quick failures in a row")
            else:
                quick_fails[r["gpu"]] = 0
            try:
                with open(os.path.join(log_dir, job["tag"] + ".out.txt"),
                          encoding="utf-8", errors="replace") as fh:
                    tail = "".join(fh.readlines()[-8:])
            except OSError:
                tail = ""
            if attempts[job["tag"]] < 2:
                log(f"[retry] {job['tag']} rc={rc} after {dt:.1f} min on gpu{r['gpu']}\n{tail}")
                pending.append(job)
            else:
                n_fail += 1
                log(f"[FAIL ] {job['tag']} rc={rc} after {dt:.1f} min\n{tail}")
    log(f"=== done: {n_ok} ok, {n_fail} failed, {(time.time() - t_start) / 3600:.1f} h ===")


if __name__ == "__main__":
    main()
