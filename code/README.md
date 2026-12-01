# When Do Graph Neural Networks Actually Help?

Code for the CS 534 final project: a controlled error analysis of freeway traffic
forecasting on METR-LA and PEMS-BAY.

The question is not "which model wins the leaderboard" but **when the road graph
actually helps, and when simple or graph-free models are enough**. To answer it
we compare simple baselines, graph-free deep models and graph-based deep models
under one identical data pipeline, then ablate the graph inside Graph WaveNet and
break the errors down by traffic condition.

## Layout

```
code/                    all experiment code (run from this directory)
  common.py              paths, task constants, result-row schema
  get_data.py            downloads the raw files (~167 MB) and checks MD5s
  preprocess.py          raw CSV -> data/processed/<dataset>.npz (values, mask, graph)
  datasets.py            windowing, 70/10/20 split, train-only scaling, covariates, batching
  metrics.py             masked MAE / RMSE / MAPE, per-horizon helpers
  baselines.py           last value, historical average, LightGBM (+/- neighbour speeds)
  train.py               unified trainer/evaluator for all deep models
  models/                LSTM, DLinear, STID, STGCN, DCRNN, Graph WaveNet
  run_parallel.py        the experiment matrix; skips runs that already finished
  run_all.py             older sequential driver, same jobs
  status.py              one-glance progress (jobs done, live process, last epoch)
  aggregate.py           per-run CSV -> mean/std tables
  analysis.py            conditional error analysis (traffic state, time, day type)
  robustness.py          input-masking robustness of trained models (no retraining)
  figures.py             all report figures + markdown/CSV tables
  summary.py             results/tables/*.csv -> results/RESULTS.md
data/raw/                downloaded CSVs, adjacency pickles, sensor locations
data/processed/          cache built by preprocess.py
results/
  ckpt/                  best checkpoint per run
  logs/                  per-epoch history (json, per run .out.txt) + queue log
  preds/                 test predictions (fp16) for analysis/figures
  tables/                test_metrics.csv (per run), main_results.*, conditional, robustness
  figures/               PNG + PDF figures
  RESULTS.md             auto-generated summary of every table
```

What is **not** in the repository, because it is large and regenerable:

| excluded | size | how to get it back |
|---|---|---|
| `data/raw/`, `data/processed/` | 167 MB + 30 MB | `python get_data.py && python preprocess.py` |
| `results/ckpt/` | 23 MB | retrain (~20 GPU-hours for the whole matrix) |
| `results/preds/` | 2.1 GB | retrain with `--save-preds`; only needed to redo `analysis.py`/`figures.py` |

Tables, figures and the per-run JSON logs *are* tracked, so the numbers can be
checked without retraining anything.


## Data

* METR-LA: 207 loop detectors, Los Angeles, 2012-03-01 .. 2012-06-27, 34,272 steps, 5-minute speeds, 8.1% missing readings.
* PEMS-BAY: 325 sensors, San Francisco Bay Area, 2017-01-01 .. 2017-06-30, 52,116 steps, 0.003% missing.
* Raw series from the canonical archive (Zenodo record 5146275); the road
  graphs are the published DCRNN matrices (`adj_mx.pkl` 207 nodes / 1722 edges,
  `adj_mx_bay.pkl` 325 nodes / 2694 edges) so the graph matches prior work.
* A speed of 0 in this canonical format means "missing"; the mask channel tells
  every model which readings exist, and all metrics ignore missing targets.

## Task

Previous 60 min (12 x 5-min steps) -> next 60 min (12 steps), all sensors at
once. Inputs per step: standardised speed, observed-mask, sin/cos time of day,
sin/cos day of week. Features are standardised with training-period statistics
only. Split: chronological 70/10/20 over the window starts.

## Models

| family | models | notes |
|---|---|---|
| simple | last value, historical average (sensor x day-of-week x time-of-day) | deterministic |
| LightGBM | 12 pooled boosters, +/- neighbour-speed features and per-sensor descriptors | per-horizon models |
| graph-free | LSTM, DLinear, STID | no explicit spatial information |
| graph-based | STGCN, DCRNN, Graph WaveNet | road graph in the model |

Graph WaveNet is additionally re-trained with five graph sources (`--graph-mode`):
`road` (fixed road graph), `learned` (only the self-learned adaptive adjacency),
`both` (road + adaptive, the published model), `random` (fixed random graph with
the road graph's density), `none` (graph convolution switched off).

## Reproducing

```powershell
# 1. environment (Python 3.13 + CUDA 12.8 wheels)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn lightgbm matplotlib seaborn psutil

# 2. raw data (~167 MB, MD5-checked) and the processed cache
cd code
..\.venv\Scripts\python.exe get_data.py
..\.venv\Scripts\python.exe preprocess.py

# 3. non-neural baselines
..\.venv\Scripts\python.exe baselines.py --dataset metr-la --variants all
..\.venv\Scripts\python.exe baselines.py --dataset pems-bay --variants all

# 4. deep models (single run)
..\.venv\Scripts\python.exe train.py --dataset metr-la --model gwn --graph-mode both --seed 1 --epochs 60 --save-preds

# 5. the full matrix used for the results (skips runs that already finished;
#    --jobs 1 is fastest on 8 GB of VRAM, see the note below)
..\.venv\Scripts\python.exe run_parallel.py --jobs 1 --num-threads 8

# 6. tables and figures
..\.venv\Scripts\python.exe aggregate.py
..\.venv\Scripts\python.exe analysis.py
..\.venv\Scripts\python.exe robustness.py
..\.venv\Scripts\python.exe figures.py
..\.venv\Scripts\python.exe summary.py
```

`run_parallel.py` can be killed and restarted at any point: a run counts as done
only when both its checkpoint and its JSON log exist. `status.py` prints how many
jobs are finished, whether a training process is actually alive, and the last
epoch written to disk.

On an 8 GB card, running two training jobs concurrently is *slower* than one at a
time (measured: 17 s/epoch alone vs 26 s/epoch with two, plus intermittent VRAM
pressure at ~2.5 GB per job). Use `--jobs 1` and let it run.

Training recipe (identical for every deep model): Adam, lr 1e-3,
ReduceLROnPlateau (factor 0.5, patience 4), batch 64, at most 60 epochs
(Graph WaveNet ablation: 2 seeds), early stopping on validation masked MAE with
patience 10, masked L1 loss. Seeds are 1/2/3 for the main table except DCRNN:
2 seeds on METR-LA and 1 on PEMS-BAY (it runs at ~2 min/epoch on the 325-sensor
graph and is the most expensive baseline). The ablation uses seeds 1/2.
DCRNN runs in fp32 (bf16 autocast is slower for its step-by-step cells); the
convolutional models use bf16 autocast.

## Deviations from the published recipes (honest list)

* Epoch budget capped at 60 with early stopping instead of the 100 epochs used
  by the original Graph WaveNet/DCRNN papers, to fit the compute budget; all
  models are treated identically.
* Graph WaveNet uses 32/32/64/128 channels (residual/dilation/skip/end) instead
  of 32/32/256/512 to keep the single-GPU run time reasonable.
* DCRNN is trained without scheduled-sampling annealing (fixed teacher-forcing
  probability 0.5) and with 2 stacked layers.
* STGCN uses LayerNorm in the residual block, 2 ST-Conv blocks and kernel 3.
* MAPE floors the denominator at 1 mph (near-zero speeds make MAPE unstable);
  this makes our MAPE slightly higher than papers that do not floor.
* LightGBM is a single model pooled over sensors with per-sensor descriptor
  features (mean, std, free-flow reference, sensor id), not one model per sensor.

## Environment used

Windows 11, i7-12700K, 32 GB RAM, RTX 4060 Ti 8 GB, PyTorch 2.11.0+cu128,
Python 3.13.
