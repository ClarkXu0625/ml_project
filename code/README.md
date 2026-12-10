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
  run_followup.py        multi-GPU runner for the full results_v2 matrix (resumable)
  post_followup.sh       post-processing for results_v2 (robustness ... significance)
  significance.py        paired day-level bootstrap + Wilcoxon tests between methods
  graph_diagnostics.py   overlap of learned adjacencies with the road graph
  threshold_sensitivity.py  traffic-state results under other threshold choices
  robust_significance.py    paired tests of mask-trained models under 50% input removal
  figures.py             all report figures + markdown/CSV tables
  summary.py             results/tables/*.csv -> results/RESULTS.md
data/raw/                downloaded CSVs, adjacency pickles, sensor locations
data/processed/          cache built by preprocess.py
results/ (original study; results_v2/ has the same structure)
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

Graph WaveNet is additionally re-trained with several graph sources (`--graph-mode`):
`road` (fixed road graph), `learned` (only the self-learned adaptive adjacency),
`both` (road + adaptive, the published model), `random` (fixed random graph with
the road graph's density), `random_matched` (random graph with the road graph's
edge count and weights), `rewire10/25/50` (road graph with 10/25/50% of its edges
moved at random), `identity` (same layers as road, each sensor sees only itself)
and `none` (graph convolution switched off). STGCN and DCRNN accept
`random_matched`, `identity` and `rewireXX`. `--train-mask-max 0.5` trains with
randomly masked inputs.

## Reproducing

See the top-level `README.md` for the full command sequence that rebuilds
`results_v2/` (the results used in the report). In short: `get_data.py`,
`preprocess.py`, `baselines.py`, then `run_followup.py` (all 168 deep-model runs,
multi-GPU, resumable), `post_followup.sh` (robustness, aggregation, analysis,
figures, significance), and the two extra analyses `threshold_sensitivity.py` and
`robust_significance.py`. Set `TRAFFIC_RESULTS=../results_v2` for scripts run by hand.

Training recipe (identical for every deep model): Adam, lr 1e-3,
ReduceLROnPlateau (factor 0.5, patience 4), batch 64, gradient clipping 5, masked
L1 loss, early stopping on validation masked MAE (patience 10) within at most 200
epochs, 3 seeds. DCRNN runs in fp32; the other models use bf16 autocast.

The original single-pass study (`results/`, 60-epoch cap, fewer seeds) was run
with `run_parallel.py` on one RTX 4060 Ti; it is kept for reference only.

## Deviations from the published recipes (honest list)

* Epoch budget capped at 200 with early stopping (patience 10); every run
  stopped early. (The original study in `results/` used a cap of 60.)
* Graph WaveNet uses 32/32/64/128 channels (residual/dilation/skip/end) instead
  of 32/32/256/512 to keep the single-GPU run time reasonable.
* DCRNN is trained without scheduled-sampling annealing (fixed teacher-forcing
  probability 0.5) and with 2 stacked layers.
* STGCN uses LayerNorm in the residual block, 2 ST-Conv blocks and kernel 3.
* MAPE floors the denominator at 1 mph (near-zero speeds make MAPE unstable);
  this makes our MAPE slightly higher than papers that do not floor.
* LightGBM is a single model pooled over sensors with per-sensor descriptor
  features (mean, std, free-flow reference, sensor id), not one model per sensor.

## Environment used (original study)

Windows 11, i7-12700K, 32 GB RAM, RTX 4060 Ti 8 GB, PyTorch 2.11.0+cu128,
Python 3.13.
