# Detailed Plan: Freeway Traffic Forecasting in California

**Team:** Heng Sun, Yilin Xu
**Compute:** 1–2 NVIDIA RTX PRO 6000 GPUs (96 GB each)
**Project type:** application
**Builds on:** Idea #5 in `project_ideas.md`

> **Note:** All dataset numbers below come from the original papers. Check them against the downloaded files before they go into the proposal.

---

## 0. Dataset choice and compliance with the course rules

| Requirement | Status |
|---|---|
| Benchmark from a major venue, 2016 or later | PEMS-BAY and METR-LA: **ICLR 2018** (DCRNN). PEMS04 and PEMS08: **AAAI 2019** (ASTGCN). |
| Not from Kaggle or UCI | Downloaded from the authors' official GitHub repos (Google Drive links). The underlying data comes from Caltrans PeMS and LA Metro. |
| samples × features ≥ 1M | PEMS-BAY ≈ 17M readings; METR-LA ≈ 7.1M (see Section 4) |

We ruled out these candidates:

- **LargeST** (NeurIPS 2023) and **XTraffic** (NeurIPS 2025): distributed only through Kaggle.
- **Georgia / Atlanta:** no traffic-forecasting benchmark from a major venue exists.

---

## 1. Project title (working)

**When Do Graph Neural Networks Actually Help? An Error Analysis of Freeway Traffic Forecasting in Los Angeles and the San Francisco Bay Area**

## 2. Overview and motivation

- Short-term traffic forecasts, 15–60 minutes ahead, feed navigation apps, ramp metering, incident response and congestion pricing. Better forecasts reduce delays, fuel use and emissions.
- Traffic is a **spatiotemporal** signal:
  - a slowdown spreads upstream along the freeway, so conditions at one sensor depend on its neighbors on the road;
  - traffic follows strong daily and weekly cycles;
  - it is disrupted by incidents, weather and holidays.
- Since DCRNN (Li et al., ICLR 2018), many **graph neural network (GNN)** models have been proposed and claim steadily lower average error. Recent work, however, shows that **simple models without a road graph can match them** (e.g., STID, CIKM 2022). Reports also rarely look at *where and when* models fail, even though the hard moments (congestion onset, incidents) are exactly when forecasts matter most.
- **Our goal:** apply representative forecasting models to real California freeway data and give an operations-oriented answer to two questions:
  1. How much does the road graph actually help?
  2. Under which traffic conditions do current models still fail?

## 3. Related work (check every citation)

| Work | Venue | What it did |
|---|---|---|
| Li et al., **DCRNN** | ICLR 2018 | Introduced METR-LA and PEMS-BAY. Models traffic as diffusion on a directed road graph inside an encoder-decoder GRU, a type of recurrent neural network (RNN). |
| Yu et al., **STGCN** | IJCAI 2018 | Graph convolutions combined with gated temporal convolutions, which are faster to train than RNNs. |
| Guo et al., **ASTGCN** | AAAI 2019 | Released PEMS04 and PEMS08. Adds spatial and temporal attention, and inputs from the recent hour, the same time yesterday and the same time last week. |
| Wu et al., **Graph WaveNet** | IJCAI 2019 | Learns an extra "adaptive" graph from data and uses dilated temporal convolutions. |
| Bai et al., **AGCRN** | NeurIPS 2020 | Learns the graph entirely from data and gives each sensor its own parameters. |
| Shao et al., **STID** | CIKM 2022 | A simple MLP plus learned sensor, time-of-day and day-of-week embeddings matches complex GNNs with no graph. |
| Liu et al., **STAEformer** | CIKM 2023 | A plain Transformer with learned spatiotemporal embeddings reaches top results. |
| Zeng et al., **DLinear** | AAAI 2023 | A linear model that is a strong non-graph baseline for time-series forecasting. |
| Jiang & Luo, *GNNs for Traffic Forecasting: A Survey* | Expert Systems with Applications 2022 | Survey of GNN traffic models and datasets. |
| Shao et al., **BasicTS** benchmark | IEEE TKDE 2024 | Fair re-evaluation of many forecasting models under one shared protocol. |

**How our work differs:**

1. We compare GNN and non-GNN models under one controlled protocol.
2. We focus on *conditional* error analysis (congestion, rush hour, weekends and holidays, individual sensors, missing data), not only the overall average.
3. We test whether conclusions hold across two cities (LA and the Bay Area) and across speed versus flow data.

## 4. Datasets

### 4.1 Main datasets: traffic speed

| | **PEMS-BAY** (main) | **METR-LA** (second) |
|---|---|---|
| Region | San Francisco Bay Area freeways | Los Angeles County freeways |
| Data source | Caltrans PeMS | LA Metro (loop detectors) |
| Sensors (nodes) | 325 | 207 |
| Period | Jan 1 – May 31, 2017 | Mar 1 – Jun 30, 2012 |
| Interval | 5 min | 5 min |
| Time steps | 52,116 | 34,272 |
| Readings (sensors × steps) | ≈ 16.9M | ≈ 7.1M |
| Measurement | Average speed (mph) | Average speed (mph) |
| Missing data | Very little | **Substantial** (stored as 0) |
| Files | `pems-bay.h5`, `adj_mx_bay.pkl`, `graph_sensor_locations_bay.csv` | `metr-la.h5`, `adj_mx.pkl`, `graph_sensor_locations.csv` |

- **Download:** <https://github.com/liyaguang/DCRNN>, which links to the data on Google Drive.
- **Road graph:** DCRNN builds each graph from **road-network driving distances** between sensors and keeps only sensor pairs that are close. Each edge has a direction and a weight that decays with distance. Each sensor has a latitude and longitude, which we will use for maps.
- **Input features per time step:** the speed itself, the time of day, and optionally the day of week.

### 4.2 Optional extension: traffic flow

| | **PEMS04** | **PEMS08** |
|---|---|---|
| Region | Caltrans District 4 (Bay Area) | Caltrans District 8 (San Bernardino) |
| Sensors | 307 | 170 |
| Period | Jan – Feb 2018 | Jul – Aug 2016 |
| Time steps (5 min) | 16,992 | 17,856 |
| Channels | flow, occupancy, speed | flow, occupancy, speed |

- **Source:** ASTGCN (AAAI 2019); download from the official ASTGCN / STSGCN GitHub repos.
- **Purpose:** check whether our findings hold when the target is vehicle *counts* instead of speed.

### 4.3 Things to examine during exploratory analysis

- The share of missing values for each sensor and over time. METR-LA's zeros mean missing, not zero speed.
- Daily and weekly patterns (rush-hour dips), and how much they differ between sensors.
- Congestion events (speed below about 40 mph): how often, how long, and where.
- How strongly sensors are correlated with each other, compared with their distance on the road graph.
- Holidays inside each period: Memorial Day for both cities; Presidents' Day for PEMS-BAY.

## 5. Experimental protocol (the standard setup, so our results compare with published work)

- **Task:** given the past **12 steps (1 hour)** of every sensor, predict the next **12 steps (1 hour)**.
- **Splits:** **70% / 10% / 20%** train / validation / test, in time order, as in DCRNN.
- **Normalization:** z-score each sensor, using statistics computed on the training set only.
- **Metrics:** **MAE, RMSE and MAPE at 15, 30 and 60 minutes ahead** (steps 3, 6 and 12), plus the average over all steps. Missing values are excluded when computing errors (the standard "masked" metrics).
- **Seeds:** at least 3 per deep model; report mean ± std.

## 6. Models

We span four levels of complexity so that we can *attribute* gains to specific design choices.

| Level | Model | Uses the road graph? | Why include it |
|---|---|---|---|
| Naive | **Historical average** (same time and weekday in training); **last value** | No | Lower bound |
| Classical ML | **LightGBM**, with lag, time-of-day and day-of-week features, one model per horizon | No | Strong tabular baseline |
| Deep, no graph | **LSTM** (each sensor separately), **DLinear**, **STID** | No | Tests whether the graph is needed |
| Deep, with graph | **DCRNN**, **STGCN**, **Graph WaveNet** | Yes (fixed; Graph WaveNet also learns one) | Representative GNNs |
| *(Stretch)* | **AGCRN** or **STAEformer** | Learned / none | Recent strong models |

- **Implementation:** use the official repos, or a unified framework such as **BasicTS** or **LibCity**, which already include these models and datasets. A unified framework guarantees identical data processing for every model. Our own code covers LightGBM, the evaluation harness and the analysis.
- **Compute:** at most about 1 GPU-hour per training run at this scale, so a full sweep of models × datasets × 3 seeds fits easily on 1–2 GPUs.

## 7. Analyses (the main contribution)

**Question 1: how much does the road graph help?**
- Compare STID, LSTM and LightGBM against DCRNN, STGCN and Graph WaveNet at each horizon. We expect the graph's advantage to grow at longer horizons, as congestion spreads along the freeway.
- Ablation: run Graph WaveNet with (a) the fixed road graph, (b) only the learned graph, (c) a random graph, and (d) no graph.

**Question 2: where and when do models fail?**
- **By traffic condition:** error during free flow, during congestion, and during the **transitions** (congestion starting or clearing). We define transitions by sudden speed drops or recoveries in the ground truth.
- **By time:** error by hour of day and by weekday versus weekend, with holidays as a special case.
- **By sensor:** map each sensor's error onto the freeway network using its latitude and longitude, and find the hardest sensors. Then ask what makes them hard: interchanges, high variability, or missing data.
- **Example cases:** plot forecasts against ground truth for a few congestion events.

**Question 3: do the conclusions generalize?**
- Compare LA (METR-LA, 2012) with the Bay Area (PEMS-BAY, 2017): do the model rankings and failure patterns match?
- *(Optional)* Speed versus flow, using PEMS04/08.
- *(Optional)* Transfer: apply a model that works on any set of sensors (e.g., the LSTM), trained on one city, to the other city without retraining.

**Question 4: robustness to missing data**
- At test time, randomly blank out 10–50% of sensor readings, or entire sensors, and measure how much worse each model gets. In real deployments, sensors fail.

## 8. Expected results and deliverables

**What success means:** the goal is **not** to beat the published results. These benchmarks have been tuned by many research groups for years, and the course asks for applying ML to a real-world task and finding insights in the data. Success means a correct, controlled comparison plus clear, evidence-backed findings about *when and why* forecasting models work or fail. A negative result, such as "the road graph barely helps", is still a valid result.

### 8.1 Deliverables

1. **Final report:** the main deliverable, following the course format.
2. **Oral presentation and defense.**
3. **Code repository** (not required, but helps the defense):
   - data loading;
   - the masked-metric evaluation;
   - training scripts for every model;
   - notebooks that regenerate every table and figure.
4. *(Stretch, only if the analysis is done early)* **An interactive demo:** a map of freeway sensors colored by predicted versus actual speed, with a time slider. For the presentation only; it is not part of the grade.

### 8.2 Expected tables

| Table | Content | Purpose |
|---|---|---|
| T1: Dataset statistics | Sensors, edges, time steps, missing rate, congestion share, for each dataset | Describe the data |
| T2: Reproduction | MAE / RMSE / MAPE at 15, 30 and 60 min for all models, with published numbers alongside where available | Show our pipeline is correct |
| T3: Graph ablation | Graph WaveNet with the road graph / learned graph / random graph / no graph | Question 1 |
| T4: Error by condition | MAE during free flow, congestion, congestion starting and congestion clearing, for each model | Question 2 |
| T5: Missing-data robustness | MAE as 0–50% of sensors are blanked out | Question 4 |

### 8.3 Expected figures

- **F1:** daily and weekly speed patterns, and the share of missing data per sensor (exploratory analysis).
- **F2:** each model's error versus how far ahead it predicts (15 / 30 / 60 min).
- **F3:** a **map of error per sensor** on the LA and Bay Area freeway networks.
- **F4:** error by hour of day, weekday versus weekend, with holidays highlighted.
- **F5:** forecast versus ground truth during 2–3 congestion events (a good model and a weak model side by side).
- **F6:** how each model degrades as sensors go missing.

### 8.4 Example findings (format only; the actual numbers depend on the experiments)

- "Graph-based models reduce 60-minute MAE by X% on average, but by Y% at the start of congestion, so the road graph matters most when traffic changes."
- "STID, which uses no road graph, comes within Z% of Graph WaveNet, so much of the reported gain comes from learning each sensor's own patterns rather than from the graph."
- "About 10% of sensors account for most of the error, and most of them sit near freeway interchanges."
- "Model rankings agree between LA and the Bay Area, but errors are higher on METR-LA, partly because of its missing data."
- **Practical takeaway:** which model a traffic agency should use for each forecast horizon, and which situations remain unreliable.

## 9. Timeline (adjust to course deadlines)

| Week | Heng Sun | Yilin Xu |
|---|---|---|
| 1 | Download the data and verify the statistics in Section 4; exploratory analysis | Literature review; draft the proposal (LaTeX) |
| 2 | Data pipeline and masked-metric evaluation harness | Historical average, last value, LightGBM baselines |
| 3 | Set up BasicTS/LibCity; train DCRNN, STGCN, Graph WaveNet | LSTM, DLinear, STID |
| 4 | Graph ablations (Question 1) | Condition- and time-based error analysis (Question 2) |
| 5 | Missing-data robustness (Question 4) | Per-sensor maps and example cases; METR-LA vs. PEMS-BAY (Question 3) |
| 6 | Optional PEMS04/08 and transfer | Figures and tables |
| 7 | Final report and presentation (both) | |

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Our results differ from the published numbers | Use a unified framework (BasicTS/LibCity); report our reproduced numbers next to the paper's numbers |
| METR-LA's missing data distorts errors | Use masked metrics; analyze missing data explicitly as a finding |
| GNNs show no advantage | That is a valid and interesting application result; explain *why* using the analyses in Section 7 |
| Too many models for the time we have | Core set: historical average, LightGBM, LSTM, STID, DCRNN, Graph WaveNet. Everything else is a stretch goal. |
| Datasets are heavily studied | Our contribution is the error analysis and controlled comparison, not a new best score |

## 11. Immediate next steps

1. [ ] Download `metr-la.h5`, `pems-bay.h5` and the adjacency and location files from the DCRNN repo; confirm the sizes match Section 4.
2. [ ] Optionally confirm with the instructor that METR-LA / PEMS-BAY (ICLR 2018) are acceptable.
3. [ ] Choose between BasicTS and LibCity, and confirm it reproduces the published DCRNN / Graph WaveNet numbers on PEMS-BAY.
4. [ ] Check every citation in Section 3 (authors, title, venue, year) and add them to `proposal_latex/references.bib`.
5. [ ] Fill in `proposal_latex/main.tex` from Sections 1–8.

---

### Sources

- [DCRNN (official repo, data links)](https://github.com/liyaguang/DCRNN)
- [LargeST: excluded, Kaggle-only](https://github.com/liuxu77/LargeST)
- [XTraffic: excluded, Kaggle-only](https://arxiv.org/abs/2407.11477v1)
