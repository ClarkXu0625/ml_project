# CS 534 Final Project: Candidate Application Ideas

**Team:** Heng Sun, Yilin Xu
**Compute:** 1–2 NVIDIA RTX PRO 6000 GPUs (96 GB each)

**Requirements we must meet:** a benchmark dataset from a major venue (2016 or later), samples × features ≥ 1M, not from Kaggle or UCI, and a scope suited to a 2-person team.

**Project type:** application. Each idea applies existing ML methods to a real-world problem. We compare strong baselines and analyze the data and the errors to find insights, rather than invent a new algorithm. Every idea fine-tunes pretrained models or trains mid-sized models, so each run takes hours on one GPU.

> **Note:** Dataset sizes are from the original papers. Check them against the official sources before they go into the proposal.

---

## 1. Detecting diseases in chest X-rays

- **Problem:** Radiologists face growing workloads. An automatic first read of chest X-rays could flag urgent cases, but models must work across patients and hold up despite noisy labels.
- **Dataset:** ChestX-ray14 (Wang et al., CVPR 2017).
  - 112,120 frontal chest X-rays from 30,805 patients.
  - 14 disease labels, multi-label (one image can show several diseases).
  - 1024×1024 grayscale images. Free download from the NIH.
  - The labels were mined automatically from radiology reports, so some are wrong.
- **Related work:**
  - Wang et al. (CVPR 2017) introduced the dataset and an ImageNet-pretrained CNN baseline.
  - CheXNet (Rajpurkar et al., 2017) trained a DenseNet-121 and compared it with radiologists on pneumonia.
  - CheXpert (Irvin et al., AAAI 2019) is a larger, related dataset with uncertainty labels.
  - Self-supervised and medical-specific pretrained models are newer options.
- **What we would do:**
  - Fine-tune CNN and ViT models, starting from ImageNet or medical pretraining, using a split by patient so no patient appears in both training and test sets.
  - Handle class imbalance, for example with a weighted loss.
  - Analyze errors by disease, patient age and sex, and view position.
  - Use Grad-CAM heatmaps to check whether the model looks at the right region.
- **Baselines:** DenseNet-121 (CheXNet-style), ResNet-50, ViT-B.
- **Metrics:** AUROC for each disease and its mean, AUPRC for rare diseases, and calibration error.
- **Compute:** medium. One fine-tuning run at 224–512 px takes a few hours.
- **Risk:** low. The data is open, the pipeline is standard, and there is plenty of room for analysis.

## 2. Identifying wildlife species in camera-trap images

- **Problem:** Ecologists collect millions of motion-triggered camera images, and labeling them by hand is a bottleneck for biodiversity monitoring. Models must also work on new camera locations.
- **Dataset:** iWildCam2020-WILDS (Beery et al., 2020; packaged in WILDS, Koh et al., ICML 2021).
  - About 203k images of 182 species from 323 camera traps.
  - The test images come from cameras the model never saw during training.
  - The species distribution is heavily imbalanced, and many images are empty or at night.
- **Related work:**
  - The WILDS ERM, CORAL and Group DRO baselines.
  - Beery et al. (ECCV 2018), "Recognition in Terra Incognita", showed that models fail on new camera locations.
  - Large pretrained vision models such as CLIP and BioCLIP (CVPR 2024) offer zero-shot species recognition.
- **What we would do:**
  - Compare supervised fine-tuning with zero-shot CLIP/BioCLIP and with linear probes on frozen features.
  - Analyze performance on rare versus common species, day versus night, and seen versus unseen cameras.
- **Baselines:** the WILDS ERM ResNet-50, zero-shot CLIP.
- **Metrics:** macro-F1 (the official WILDS metric) and accuracy, each on both in-distribution and out-of-distribution test sets.
- **Compute:** medium.
- **Risk:** low to medium. Macro-F1 on rare classes is noisy.

## 3. Mapping land cover from satellite images

- **Problem:** Accurate land-cover maps support agriculture, urban planning and climate monitoring. Satellites provide many spectral bands beyond RGB, but most vision models use only RGB.
- **Dataset:** BigEarthNet (Sumbul et al., IGARSS 2019).
  - 590,326 Sentinel-2 image patches from 10 European countries.
  - 12 spectral bands, with patches of 120×120 pixels at 10 m resolution.
  - Multi-label land-cover classes: a 19-class version of the label set is the standard.
  - The full download is roughly 60+ GB.
- **Related work:**
  - Sumbul et al. (2019, 2020) reported CNN baselines.
  - SatMAE (NeurIPS 2022) and SSL4EO-S12 (2023) provide models pretrained on satellite images.
  - Prithvi and other geospatial foundation models are newer options.
- **What we would do:**
  - Compare RGB-only models against all-band models.
  - Compare ImageNet pretraining with satellite-specific pretraining.
  - Analyze which classes the extra bands help, such as vegetation or water.
  - Test whether a model trained on some countries works on others.
- **Baselines:** ResNet-50 on RGB, ResNet-50 on all bands, a pretrained SatMAE or SSL4EO model.
- **Metrics:** micro and macro mean average precision (mAP) and F1, plus per-class results.
- **Compute:** medium. Most of the effort is in preparing the data.
- **Risk:** medium. Dataset size and preprocessing take time.

## 4. Fair toxic-comment detection for content moderation

- **Problem:** Toxicity classifiers help moderate online platforms, but they often flag harmless comments that mention identities such as "gay" or "Muslim". This harms the very groups moderation is meant to protect.
- **Dataset:** CivilComments-WILDS (Borkan et al., WWW 2019; packaged in WILDS, ICML 2021).
  - About 450k online comments with toxicity labels.
  - Each comment is annotated with which identity groups it mentions, out of 8 in WILDS.
- **Related work:**
  - Borkan et al. (2019) proposed bias metrics for this setting.
  - WILDS reports ERM and Group DRO baselines with BERT-family models.
  - Group DRO (Sagawa et al., ICLR 2020) and JTT (Liu et al., ICML 2021) target worst-group performance.
  - Detoxify and Perspective API are deployed toxicity models.
- **What we would do:**
  - Fine-tune DeBERTa-v3 or RoBERTa, and compare them with an off-the-shelf LLM classifying comments zero-shot.
  - Apply standard fixes for group disparities, such as reweighting and Group DRO.
  - Analyze which identity groups and which kinds of phrasing cause false positives.
- **Baselines:** TF-IDF + logistic regression, fine-tuned BERT (the WILDS ERM model), Group DRO.
- **Metrics:** average accuracy, worst-group accuracy, and AUC for each identity group.
- **Compute:** low to medium.
- **Risk:** low. Text models are fast to fine-tune, and the fairness analysis has clear, real-world stakes.

## 5. Forecasting highway traffic across California

- **Problem:** Traffic forecasts drive congestion management and route planning. Most published benchmarks are tiny (a few hundred sensors over a few months), which hides how models behave at real road-network scale.
- **Dataset:** LargeST (Liu et al., NeurIPS 2023 Datasets & Benchmarks).
  - 8,600 traffic sensors across California, recorded every 5 minutes from 2017 to 2021.
  - Includes sensor metadata (location, highway, direction).
  - Comes with regional subsets: San Diego (SD), Greater Bay Area (GBA) and Greater Los Angeles (GLA).
- **Related work:**
  - DCRNN (ICLR 2018) and Graph WaveNet (IJCAI 2019) are spatio-temporal graph models.
  - The LargeST paper benchmarks many such models.
  - Simple MLP and linear models (e.g., DLinear, AAAI 2023) are strong, cheap baselines.
- **What we would do:**
  - Start with a regional subset, then scale up.
  - Compare classical models, simple deep models and graph-based models.
  - Analyze errors by time of day, weekday versus weekend, holidays and incidents, and highway type.
  - Check whether using the road graph actually helps.
- **Baselines:** historical average, ARIMA or LightGBM, DLinear, DCRNN or Graph WaveNet.
- **Metrics:** MAE, RMSE and MAPE at 15, 30 and 60 minutes ahead.
- **Compute:** low on the subsets, medium on the full state.
- **Risk:** low to medium. Graph models' memory use grows with the number of sensors, so we would start small.

---

## Quick comparison

| # | Topic | Domain | Data type | Compute | Risk | Data access |
|---|-------|--------|-----------|---------|------|-------------|
| 1 | Chest X-ray diagnosis | Healthcare | Images | Medium | Low | Open download (NIH) |
| 2 | Camera-trap species ID | Ecology | Images | Medium | Low–Med | `pip install wilds` |
| 3 | Satellite land cover | Earth observation | Multispectral images | Medium | Medium | Open download (~60+ GB) |
| 4 | Fair toxicity detection | Social media | Text | Low–Med | Low | `pip install wilds` |
| 5 | Highway traffic forecasting | Transportation | Time series + graph | Low–Med | Low–Med | Open download |

**Suggestion:**
- **#1 (chest X-rays)** has the strongest real-world motivation and many papers to cite for related work.
- **#4 (toxicity and fairness)** is the cheapest to run and leads to clear insights, such as which identity groups get unfairly flagged.
- Both are easy to scope for a 2-person team.
