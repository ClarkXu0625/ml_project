import time
import torch
import numpy as np

from common import IN_DIM, IN_STEPS, OUT_STEPS
from datasets import TrafficData
from models import build_model

torch.set_num_threads(8)
dev = "cuda"
data = TrafficData("metr-la")
adj = torch.from_numpy(data.adj)

kw = dict(residual_channels=32, dilation_channels=32, skip_channels=64,
          end_channels=128, kernel_size=2, blocks=4, layers=2, dropout=0.3,
          graph_mode="road")
model = build_model("gwn", data.num_nodes, IN_STEPS, OUT_STEPS, IN_DIM, adj=adj, seed=1, **kw).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def masked_l1(pred, target, mask):
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp_min(1.0)


def bench_iters(bs, n=20, amp=True, dtype=torch.bfloat16):
    batches = []
    for i, b in enumerate(data.iterate("train", bs, shuffle=False)):
        batches.append(b)
        if i >= n:
            break
    # warmup
    for b in batches[:2]:
        x = b["x"].to(dev); y = b["y"].to(dev); m = b["ymask"].to(dev)
        with torch.autocast("cuda", dtype=dtype, enabled=amp):
            loss = masked_l1(model(x, None, y).float(), y, m)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for b in batches[2:]:
        x = b["x"].to(dev); y = b["y"].to(dev); m = b["ymask"].to(dev)
        with torch.autocast("cuda", dtype=dtype, enabled=amp):
            loss = masked_l1(model(x, None, y).float(), y, m)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / (len(batches) - 2)
    return dt


t0 = time.time()
n = 0
for b in data.iterate("train", 64, shuffle=True):
    n += 1
    if n >= 21:
        break
print(f"data assembly: {(time.time()-t0)/20*1000:.1f} ms/batch")

for bs in (64, 128, 256):
    for amp in (True,):
        dt = bench_iters(bs, amp=amp)
        iters_per_epoch = int(np.ceil(data.n_samples('train') / bs))
        print(f"bs={bs} amp={amp}: {dt*1000:.1f} ms/iter -> {dt*iters_per_epoch:.1f} s/epoch "
              f"(mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB)")
        torch.cuda.reset_peak_memory_stats()
