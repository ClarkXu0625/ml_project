# When Do Graph Neural Networks Actually Help?

A controlled error analysis of freeway speed forecasting on METR-LA and PEMS-BAY.
Instead of chasing the leaderboard, we ask **how much the road graph helps, and in
which traffic conditions**. Every model is trained under one data pipeline and
training recipe; the graph is then varied inside Graph WaveNet (and checked in
STGCN and DCRNN), errors are broken down by traffic state, and inputs are removed
at test time, with and without training on masked inputs.

CS 534 (Machine Learning), Emory University, Fall 2026 — Heng Sun, Yilin Xu.

## Headline numbers

Test masked MAE (mph) averaged over all 12 forecast steps (5–60 min), mean of 3 seeds
for the deep models (`results_v2/`):

| model | METR-LA | PEMS-BAY |
|---|---|---|
| Graph WaveNet (road + learned adjacency) | **3.018** | **1.553** |
| Graph WaveNet, road graph only | 3.081 | 1.589 |
| STID (graph-free, sensor embeddings) | 3.107 | 1.563 |
| DCRNN | 3.136 | 1.661 |
| Graph WaveNet, matched random graph | 3.146 | 1.588 |
| STGCN | 3.306 | 1.662 |
| LightGBM + neighbour speeds | 3.367 | 1.749 |
| Graph WaveNet, identity graph (no cross-sensor mixing) | 3.531 | 1.767 |
| LSTM (per sensor) | 3.549 | 1.771 |
| Historical average | 4.186 | 2.631 |

* Graph WaveNet beats STID by 2.9% on METR-LA; the 0.6% gap on PEMS-BAY is not
  significant (paired bootstrap over test days). Its advantage lies in congestion.
* Inside Graph WaveNet the road graph is worth 10–13% against a parameter-matched
  identity graph, but a random graph with the road graph's edge count recovers most
  of it (also in STGCN and DCRNN): information from other sensors matters more
  than the road layout.
* Trained with masked inputs, graph models and STID degrade far less when sensors
  fail, and graph models end up most robust.

`results_v2/RESULTS.md` has every table; the report is in `coursework/report/`.

## Layout

```
code/              all experiment code (see code/README.md for module details)
data/raw/          raw CSVs + adjacency pickles     (not in git, ~167 MB; get_data.py)
data/processed/    preprocessed arrays              (not in git; preprocess.py)
results_v2/        the results used in the report (3 seeds, all controls)
  tables/          per-run and aggregated metrics, significance, robustness (tracked)
  figures/         report figures, PNG + PDF        (tracked)
  logs/            per-run config + epoch history   (tracked)
  ckpt/, preds/    checkpoints and test predictions (not in git, 78 MB + 6.3 GB)
  RESULTS.md       auto-generated summary           (tracked)
results/           the original single-pass study (kept for reference)
coursework/        everything that is not code or results
  proposal/        project proposal (LaTeX + PDF)
  spotlight/       spotlight slides and scripts
  presentation/    final presentation slides, slide figures, build scripts
  report/          final report (separate git repo synced with Overleaf; not in this repo)
  course_briefs/   assignment descriptions
requirements.txt   Python dependencies
```

## Reproducing the results

Tested on Linux, Python 3.12, PyTorch 2.11 (CUDA 12.8), RTX PRO 6000 GPUs.

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
pip install -r requirements.txt

# 2. data (~167 MB, MD5-checked) and the processed cache
cd code
python get_data.py
python preprocess.py

# all results below go to results_v2/
export TRAFFIC_RESULTS="$(cd .. && pwd)/results_v2"

# 3. non-neural baselines (last value, historical average, LightGBM +/- neighbours)
python baselines.py --dataset metr-la --variants all
python baselines.py --dataset pems-bay --variants all

# 4. every deep-model run: 168 jobs (all models and graph variants, 3 seeds,
#    both datasets, incl. the mask-trained models), spread over the GPUs.
#    Resumable: finished runs (checkpoint + log + predictions) are skipped.
python run_followup.py --results ../results_v2 --gpus 0 1 2 3 --max-per-gpu 6

# 5. robustness test, aggregation, conditional analysis, figures, summary,
#    significance tests and learned-graph diagnostics
bash post_followup.sh ../results_v2

# 6. extra analyses used in the report
python threshold_sensitivity.py       # traffic-state threshold sensitivity
python robust_significance.py         # paired tests under 50% input removal

# 7. report tables (from the ml_project root)
cd .. && python coursework/report/scripts/make_tables.py
```

A single run, e.g. Graph WaveNet with a matched random graph (into a scratch root, so the
reported runs in `results_v2/` are not overwritten):

```bash
cd code
TRAFFIC_RESULTS=../results_scratch python train.py --dataset metr-la --model gwn \
    --graph-mode random_matched --seed 1 --epochs 200 --patience 10 --save-preds
```

Graph modes (`--graph-mode`): for `gwn` — `road`, `learned`, `both`, `random`,
`random_matched`, `identity`, `none`, `rewire10`/`rewire25`/`rewire50`; for `stgcn`
and `dcrnn` — `random_matched`, `identity`, `rewireXX` (omit the flag for the road graph).
`--train-mask-max 0.5` trains with masked inputs.

Training recipe (all deep models): Adam, lr 1e-3 halved by ReduceLROnPlateau
(patience 4), batch 64, gradient clipping 5, masked L1 loss, early stopping on
validation MAE (patience 10) within at most 200 epochs. On 4 shared RTX PRO 6000
GPUs the whole matrix takes roughly a night; the longest single runs (DCRNN on
PEMS-BAY) take about 4.5 hours. Deviations from the published model recipes are listed
in the report (Methods) and in `code/README.md`.

## Data

Speed series and the PEMS-BAY adjacency come from Zenodo record
[5146275](https://doi.org/10.5281/zenodo.5146275) (CC-BY-4.0); the METR-LA
adjacency, sensor locations and distance tables come from the
[DCRNN repository](https://github.com/liyaguang/DCRNN). In this format a speed of
0 means "missing reading"; the mask channel tells the models which readings
exist and all metrics ignore missing targets.
