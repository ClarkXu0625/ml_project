"""Unified training / evaluation entry point for the deep forecasting models.

Usage (from the ``code`` directory):
    python train.py --dataset metr-la --model gwn --seed 1 --epochs 100

Writes:
    results/ckpt/<tag>.pt                 best checkpoint
    results/logs/<tag>.json               epoch history and config
    results/preds/<tag>.npz               test predictions (with --save-preds)
    results/tables/test_metrics.csv       one appended result row
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (CKPT_DIR, IN_DIM, IN_STEPS, LOG_DIR, OUT_STEPS, PRED_DIR,
                    TABLE_CSV, append_result, load_json, save_json, set_seed)
from datasets import TrafficData
from metrics import masked_metrics, per_horizon_metrics
from models import build_model
from models.gwn import static_graph

MODEL_DEFAULTS = {
    "lstm": dict(hidden=64, num_layers=2, dropout=0.1),
    "dlinear": dict(kernel_size=3),
    # published STID: 4 x 32-d embeddings concatenated, 3 MLP layers, dropout 0.15
    "stid": dict(embed_dim=32, num_blocks=3, dropout=0.15, fusion="concat", expansion=1),
    # the compact variant used in the first study (embeddings summed, 32-d, 2 blocks)
    "stid_compact": dict(embed_dim=32, num_blocks=2, dropout=0.1, fusion="add", expansion=2),
    "gwn": dict(residual_channels=32, dilation_channels=32, skip_channels=64,
                end_channels=128, kernel_size=2, blocks=4, layers=2, dropout=0.3),
    "stgcn": dict(channels=(64, 64), kernel_size=3, cheb_k=3, dropout=0.1),
    "dcrnn": dict(hidden=64, num_layers=2, teacher_forcing=0.5),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="metr-la", choices=["metr-la", "pems-bay"])
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--graph-mode", default=None,
                   help="for gwn: road/learned/both/random/random_matched/identity/none/rewireXX; "
                        "for stgcn/dcrnn: road/random_matched/identity/rewireXX")
    p.add_argument("--train-mask-max", type=float, default=0.0,
                   help="input-masking augmentation: each training sample is corrupted with "
                        "p ~ U(0, max), as random dropout or whole-sensor outage (50/50); 0 = off")
    p.add_argument("--tag", default=None)
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit-train-batches", type=int, default=0)
    p.add_argument("--max-eval-batches", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=8)
    return p.parse_args(argv)


def masked_l1(pred, target, mask):
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp_min(1.0)


def mask_augment(x: torch.Tensor, p_max: float, gen: torch.Generator) -> torch.Tensor:
    """Simulate missing inputs on a training batch (same corruption as robustness.py).

    Per sample: a rate p ~ U(0, p_max) and a mode, random (each sensor-step dropped
    independently) or outage (each sensor dropped for the whole input window), with
    equal probability. Dropped entries get speed 0 (the training mean in scaled
    space) and mask 0, which is how naturally missing readings are encoded.
    Targets are untouched.
    """
    b, t, n, _ = x.shape
    dev = x.device
    p = torch.rand(b, 1, 1, device=dev, generator=gen) * p_max
    outage = torch.rand(b, 1, 1, device=dev, generator=gen) < 0.5
    u_rand = torch.rand(b, t, n, device=dev, generator=gen)
    u_out = torch.rand(b, 1, n, device=dev, generator=gen).expand(b, t, n)
    drop = torch.where(outage, u_out, u_rand) < p
    x = x.clone()
    x[..., 0] = x[..., 0].masked_fill(drop, 0.0)
    x[..., 1] = x[..., 1].masked_fill(drop, 0.0)
    return x


def build_tag(args) -> str:
    if args.tag:
        return args.tag
    parts = [args.dataset, args.model]
    if args.graph_mode:
        parts.append(args.graph_mode)
    if args.train_mask_max > 0:
        parts.append("mask")
    parts.append(f"s{args.seed}")
    return "_".join(parts)


@torch.no_grad()
def evaluate(model, data: TrafficData, split: str, device: str, batch_size: int = 256,
             max_batches: int = 0):
    model.eval()
    preds, targets, masks, starts = [], [], [], []
    for i, batch in enumerate(data.iterate(split, batch_size=batch_size, shuffle=False)):
        if max_batches and i >= max_batches:
            break
        x = batch["x"].to(device, non_blocking=True)
        t = batch["t"].to(device, non_blocking=True)
        pred = model(x, t, None)
        preds.append(pred.float().cpu().numpy())
        targets.append(batch["y"].numpy())
        masks.append(batch["ymask"].numpy())
        starts.append(batch["start"].numpy())
    pred = np.concatenate(preds)
    target = np.concatenate(targets)
    mask = np.concatenate(masks).astype(bool)
    starts = np.concatenate(starts)

    pred_mph = data.inverse(pred).astype(np.float32)
    target_mph = data.inverse(target).astype(np.float32)
    metrics = masked_metrics(pred_mph, target_mph, mask)
    per_h = per_horizon_metrics(pred_mph, target_mph, mask)
    return {
        "metrics": metrics,
        "per_horizon": per_h,
        "pred": pred_mph,
        "target": target_mph,
        "mask": mask,
        "starts": starts,
    }


def train(args) -> dict:
    set_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    tag = build_tag(args)

    data = TrafficData(args.dataset, IN_STEPS, OUT_STEPS)
    adj = torch.from_numpy(data.adj)
    kwargs = dict(MODEL_DEFAULTS.get(args.model, {}))
    if args.model == "gwn":
        kwargs["graph_mode"] = args.graph_mode or "road"
    elif args.model in ("stgcn", "dcrnn"):
        if args.graph_mode:
            adj = static_graph(adj, args.graph_mode, args.seed)
    elif args.graph_mode:
        raise ValueError(f"--graph-mode is not supported for {args.model}")
    if args.model == "dcrnn" and "teacher_forcing" not in kwargs:
        kwargs["teacher_forcing"] = 0.5
    model = build_model(args.model, data.num_nodes, IN_STEPS, OUT_STEPS, IN_DIM,
                        adj=adj, seed=args.seed, **kwargs)
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] model={args.model} params={params/1e3:.1f}K device={device} "
          f"train={data.n_samples('train')} val={data.n_samples('val')} test={data.n_samples('test')}",
          flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    # bf16 autocast pays off for the convolutional models but slows the
    # step-by-step DCGRU cell loop down, so DCRNN runs in fp32.
    use_amp = bool(args.amp) and device == "cuda" and args.model != "dcrnn"

    ckpt_path = os.path.join(CKPT_DIR, f"{tag}.pt")
    mask_gen = None
    if args.train_mask_max > 0:
        mask_gen = torch.Generator(device=device).manual_seed(args.seed * 7919 + 17)
    history = []
    best_val = math.inf
    best_epoch = -1
    bad = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, n_batches = 0.0, 0
        epoch_start = time.time()
        for i, batch in enumerate(data.iterate("train", args.batch_size, shuffle=True,
                                              seed=args.seed * 1000 + epoch)):
            if args.limit_train_batches and i >= args.limit_train_batches:
                break
            x = batch["x"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            ymask = batch["ymask"].to(device, non_blocking=True)
            if mask_gen is not None:
                x = mask_augment(x, args.train_mask_max, mask_gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(x, t, y)
                loss = masked_l1(pred.float(), y, ymask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            ep_loss += float(loss.detach())
            n_batches += 1

        val = evaluate(model, data, "val", device, batch_size=256,
                       max_batches=args.max_eval_batches)
        val_mae = val["metrics"]["mae"]
        sched.step(val_mae)
        dt = time.time() - epoch_start
        history.append({"epoch": epoch, "train_loss": ep_loss / max(n_batches, 1),
                        "val_mae": val_mae, "val_rmse": val["metrics"]["rmse"],
                        "lr": opt.param_groups[0]["lr"], "seconds": dt})
        improved = val_mae < best_val - 1e-4
        if improved:
            best_val, best_epoch, bad = val_mae, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mae": val_mae,
                        "args": vars(args), "model_kwargs": kwargs}, ckpt_path)
        else:
            bad += 1
        print(f"[{tag}] epoch {epoch:3d} loss={ep_loss / max(n_batches, 1):.4f} "
              f"val_mae={val_mae:.4f} best={best_val:.4f}@{best_epoch} "
              f"lr={opt.param_groups[0]['lr']:.1e} {dt:.1f}s", flush=True)
        if bad >= args.patience:
            print(f"[{tag}] early stop at epoch {epoch} (best {best_epoch})", flush=True)
            break

    train_seconds = time.time() - t0
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, data, "test", device, batch_size=256)
    tm, th = test["metrics"], test["per_horizon"]
    ph = {f"{k}_{r['horizon']}": r[k] for r in th for k in ("mae", "rmse", "mape")}

    row = {
        "dataset": args.dataset, "family": "deep", "model": args.model,
        "graph_mode": args.graph_mode or ("road" if args.model == "gwn" else ""),
        "seed": args.seed, "tag": tag, "params": params,
        "best_epoch": best_epoch, "epochs_run": len(history),
        "train_seconds": round(train_seconds, 1),
        "val_mae": best_val, "val_rmse": history[best_epoch - 1]["val_rmse"] if best_epoch > 0 else float("nan"),
        "test_mae": tm["mae"], "test_rmse": tm["rmse"], "test_mape": tm["mape"],
        "test_accuracy": tm["accuracy"],
        "mae_15": ph["mae_15"], "mae_30": ph["mae_30"], "mae_60": ph["mae_60"],
        "rmse_15": ph["rmse_15"], "rmse_30": ph["rmse_30"], "rmse_60": ph["rmse_60"],
        "mape_15": ph["mape_15"], "mape_30": ph["mape_30"], "mape_60": ph["mape_60"],
        "n_test": int(tm["n"]),
    }
    append_result(TABLE_CSV, row)
    save_json({"args": vars(args), "model_kwargs": kwargs, "params": params,
               "history": history, "best_epoch": best_epoch, "val_mae": best_val,
               "test": {"metrics": tm, "per_horizon": th}, "row": row},
              os.path.join(LOG_DIR, f"{tag}.json"))
    if args.save_preds:
        np.savez_compressed(
            os.path.join(PRED_DIR, f"{tag}.npz"),
            pred=test["pred"].astype(np.float16),
            target=test["target"].astype(np.float16),
            mask=test["mask"].astype(bool),
            starts=test["starts"].astype(np.int64),
        )
    print(f"[{tag}] TEST mae={tm['mae']:.4f} rmse={tm['rmse']:.4f} mape={tm['mape']:.2f}% "
          f"| 15/30/60 mae={ph['mae_15']:.4f}/{ph['mae_30']:.4f}/{ph['mae_60']:.4f} "
          f"| {train_seconds:.0f}s", flush=True)
    if torch.cuda.is_available():
        print(f"[{tag}] peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    return row


if __name__ == "__main__":
    train(parse_args())
