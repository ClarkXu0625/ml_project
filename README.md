# When Do Graph Neural Networks Actually Help?

A controlled comparison of graph-free and graph-based models for freeway speed
forecasting on METR-LA and PEMS-BAY. The question is not which model tops the
leaderboard, but **when the road graph earns its keep** — so every model is
trained under one identical data pipeline, and Graph WaveNet is additionally
re-trained with five different graph sources.

CS 534 (Machine Learning), Emory University, Fall 2026 — Heng Sun, Yilin Xu.

## Headline numbers

Mean masked MAE in mph over the 15/30/60-minute horizons, test split:

| model | METR-LA | PEMS-BAY |
|---|---|---|
| Graph WaveNet (road + learned adjacency) | **3.08** | **1.61** |
| STID (graph-free) | 3.22 | 1.67 |
| DCRNN | 3.25 | 1.78 |
| STGCN | 3.38 | 1.74 |
| LightGBM + neighbour speeds | 3.44 | 1.81 |
| GWN without any graph | 3.63 | 1.84 |

The graph buys ~4% MAE overall, almost all of it in congested conditions, and
most of that gain comes from the *learned* adjacency rather than the road
network. `results/RESULTS.md` has the full breakdown.

## Layout

```
code/            all experiment code (see code/README.md for the details)
data/raw/        raw CSVs + adjacency pickles   (not in git, 167 MB)
data/processed/  preprocessed arrays            (not in git, built by preprocess.py)
results/
  tables/        per-run and aggregated metrics (tracked)
  figures/       fig0-fig9, PNG + PDF          (tracked)
  logs/          per-run config + epoch history (tracked)
  ckpt/, preds/  checkpoints and predictions    (not in git, 23 MB + 2.1 GB)
  RESULTS.md     auto-generated summary         (tracked)
```

## Reproducing

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn lightgbm matplotlib seaborn psutil
cd code
..\.venv\Scripts\python.exe get_data.py     # ~167 MB, MD5-checked
..\.venv\Scripts\python.exe preprocess.py
..\.venv\Scripts\python.exe baselines.py --dataset metr-la --variants all
..\.venv\Scripts\python.exe run_parallel.py --jobs 1 --num-threads 8
..\.venv\Scripts\python.exe aggregate.py
..\.venv\Scripts\python.exe analysis.py
..\.venv\Scripts\python.exe robustness.py
..\.venv\Scripts\python.exe figures.py
..\.venv\Scripts\python.exe summary.py
```

The full matrix is 57 runs (~20 GPU-hours on one RTX 4060 Ti). `run_parallel.py`
resumes: it skips any run whose checkpoint and log already exist.

## Data

Speed series and the PEMS-BAY adjacency come from Zenodo record
[5146275](https://doi.org/10.5281/zenodo.5146275) (CC-BY-4.0); the METR-LA
adjacency, sensor locations and distance tables come from the
[DCRNN repository](https://github.com/liyaguang/DCRNN). In this format a speed of
0 means "missing reading"; the mask channel tells the models which readings
exist and all metrics ignore missing targets.

## Use of AI tools

Per the course policy we disclose where AI assistance was used. Heng Sun used an
AI coding assistant (WorkBuddy) for the following, and reviewed and can explain
all of it:

* **Code**: the data pipeline, the six model implementations, the training and
  evaluation harness, the analysis/figure scripts.
* **Experiments**: the runs were executed on Heng Sun's machine (RTX 4060 Ti);
  every number in `results/` is produced by those runs, and `results/logs/`
  keeps the per-run configuration and epoch history.
* **Writing**: the report text is written by the two authors; the assistant was
  used for language editing and for checking numbers against the result files.

The proposal, the results and the written report are our own work; the code is
kept here so the numbers can be reproduced.
