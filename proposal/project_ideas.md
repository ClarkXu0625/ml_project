# CS 534 Final Project: Candidate Ideas

**Team:** Heng Sun, Yilin Xu
**Compute:** 1–2 NVIDIA RTX PRO 6000 GPUs (96 GB each)

**Requirements we must meet:** a benchmark dataset from a major venue (2016 or later), samples × features ≥ 1M, not from Kaggle or UCI, and a scope suited to a 2-person team.

Every idea below avoids pretraining large models. Each one trains models from scratch or fine-tunes a pretrained one, and each training run takes hours, not days, on one GPU.

> **Note:** Dataset sizes are from the original papers. Check them against the official sources before they go into the proposal.

---

## 1. Long-horizon time-series forecasting: do Transformers actually help?

- **Dataset:** the standard long-term forecasting benchmark suite from Informer (Zhou et al., AAAI 2021), as used in Autoformer (NeurIPS 2021) and later papers.
  - **Electricity:** 321 clients × 26,304 hourly steps ≈ 8.4M values.
  - **Traffic:** 862 sensors × 17,544 steps ≈ 15M values.
  - **Weather:** 21 variables × 52,696 steps.
  - **ETT:** smaller; useful for quick debugging.
- **Background:** DLinear (Zeng et al., AAAI 2023) showed that a single linear layer can beat many forecasting Transformers. PatchTST (Nie et al., ICLR 2023) and iTransformer (Liu et al., ICLR 2024) then won the lead back for Transformers.
- **What we would do:** a controlled study of *why* each model wins. We would isolate three design choices:
  - patching (feeding the model short chunks of the series instead of single time steps);
  - channel independence (modeling each variable separately);
  - instance normalization (normalizing each input window on its own).

  We would ablate each choice across all the datasets and forecast horizons. A possible algorithmic extension is a simple hybrid model, such as a linear model plus a small learned correction.
- **Baselines:** naive repeat-last-value forecast, DLinear, PatchTST, iTransformer.
- **Metrics:** MSE and MAE at horizons {96, 192, 336, 720}.
- **Compute:** low. Every model trains in minutes to an hour.
- **Risk:** low. The code bases are public and the results are easy to reproduce. The main challenge is finding an insight that goes beyond the existing ablations.

## 2. Graph learning: when do GNNs beat MLPs on large graphs?

- **Dataset:** Open Graph Benchmark (Hu et al., NeurIPS 2020).
  - **ogbn-arxiv:** 169,343 papers with 128-dimensional features, 1.17M citation edges, 40 subject classes.
  - **ogbn-products:** 2.45M products with 100-dimensional features, 61.9M edges, 47 classes.
- **Background:** Correct & Smooth (Huang et al., ICLR 2021) showed that an MLP followed by label propagation can match or beat GNNs. GraphSAGE (NeurIPS 2017) and GAT (ICLR 2018) are the standard GNNs.
- **What we would do:** compare MLP, GNN, and MLP + propagation approaches under controlled conditions. We would then analyze *which nodes* each approach gets right, broken down by node degree, by homophily (how often a node's neighbors share its label), and by the time split, since ogbn-arxiv is split by publication year. A possible extension is a lightweight, degree-aware mix of the MLP's and the GNN's predictions.
- **Baselines:** MLP, GCN, GraphSAGE, GAT, C&S.
- **Metrics:** accuracy on the official OGB splits, plus accuracy for each subgroup.
- **Compute:** low to medium. ogbn-products needs neighbor sampling, which 96 GB of GPU memory handles easily.
- **Risk:** low. PyTorch Geometric and DGL both provide loaders and examples for these datasets.

## 3. Distribution shift in the wild (WILDS)

- **Dataset:** WILDS (Koh et al., ICML 2021).
  - **Camelyon17-WILDS:** about 455k 96×96 tissue patches from 5 hospitals, labeled tumor / no tumor. Training and test sets come from different hospitals.
  - **Alternative, iWildCam2020-WILDS:** about 203k camera-trap images of 182 species. The test images come from different camera traps than the training images.
- **Background:** WILDS reports that standard empirical risk minimization (ERM) is hard to beat. The methods it compares include CORAL, IRM and Group DRO. Later work studied data augmentation and fine-tuning strategies, for example LP-FT (Kumar et al., ICLR 2022).
- **What we would do:** measure how pretraining choice (ImageNet supervised or self-supervised such as DINOv2), augmentation, and fine-tuning strategy (full fine-tuning, linear probing, or LP-FT) affect out-of-distribution (OOD) performance. We would also study the gap between in-distribution (ID) and OOD accuracy for each hospital.
- **Baselines:** ERM, CORAL, Group DRO, and the WILDS leaderboard numbers.
- **Metrics:**
  - Camelyon17: average OOD test accuracy over several random seeds. Results on Camelyon17 vary a lot from seed to seed.
  - iWildCam: macro-F1.
- **Compute:** medium. ResNet or ViT-S fine-tuning takes a few hours per run.
- **Risk:** medium. The variance across seeds means we need several runs per setting.

## 4. Test-time adaptation under image corruptions

- **Dataset:** CIFAR-10-C / CIFAR-100-C (Hendrycks & Dietterich, ICLR 2019): 15 corruption types × 5 severities × 10k images. That is 750k images of 32×32×3, far above the 1M threshold. ImageNet-C is an optional scale-up.
- **Background:**
  - TENT (Wang et al., ICLR 2021) adapts the model during testing by minimizing the entropy of its predictions, updating only the batch-norm parameters.
  - EATA (ICML 2022) and SAR (ICLR 2023) address TENT's instability.
  - CoTTA (CVPR 2022) handles corruptions that keep changing over time.
- **What we would do:** an algorithmic project. We would study when test-time adaptation fails, for example with small batches, mixed corruptions, or long streams of data. We would then propose and test a fix, such as filtering samples by confidence or periodically resetting the model.
- **Baselines:** no adaptation, BN-adapt (re-estimating batch-norm statistics on test data), TENT, EATA, SAR.
- **Metrics:** error rate for each corruption at severity 5, mean corruption error, and error over a continual stream of changing corruptions.
- **Compute:** low. Every result comes from one pretrained ResNet, and adaptation is cheap.
- **Risk:** medium. A meaningful new method is more ambitious, but even a negative result with good analysis is a solid report.

## 5. Training dynamics for data selection in natural language inference

- **Dataset:** MultiNLI (Williams et al., NAACL 2018): about 433k premise–hypothesis pairs labeled entailment, neutral or contradiction, across 10 text genres. For out-of-distribution evaluation we would add HANS (McCoy et al., ACL 2019), which tests whether models rely on shallow shortcuts such as word overlap.
- **Background:** Dataset Cartography (Swayamdipta et al., EMNLP 2020) uses training dynamics to sort examples into easy, ambiguous and hard-to-learn. Training dynamics here means how the model's confidence in each example changes over the course of training. Data-pruning work (e.g., Sorscher et al., NeurIPS 2022) asks how much data can be removed without hurting accuracy.
- **What we would do:**
  1. Fine-tune an encoder (DeBERTa-v3-base or ModernBERT) on MultiNLI and record the training dynamics.
  2. Train on subsets chosen by different selection rules.
  3. Measure the trade-off between ID accuracy, OOD (HANS) accuracy, and training cost.

  A possible algorithmic twist is a cheaper proxy for the training dynamics, such as computing them with a small model and using them to select data for a large one.
- **Baselines:** the full training set, random subsets, and the Dataset Cartography subsets.
- **Metrics:** accuracy on MNLI matched and mismatched, accuracy on the HANS subsets, and GPU-hours.
- **Compute:** medium. Fine-tuning a base-size encoder on MNLI takes about 1–2 hours per epoch on one GPU.
- **Risk:** low to medium.

---

## Quick comparison

| # | Topic | Type | Compute | Risk | Strongest selling point |
|---|-------|------|---------|------|-------------------------|
| 1 | Time-series forecasting | Analysis / ablation | Low | Low | Fast experiments, clear open question |
| 2 | OGB graphs | Analysis + light method | Low–Med | Low | Rich per-node insights |
| 3 | WILDS shift | Empirical study | Medium | Medium | Real-world motivation (medical) |
| 4 | Test-time adaptation | Algorithmic | Low | Medium | Room for a novel method |
| 5 | NLI data selection | Analysis + method | Medium | Low–Med | Interpretable data insights |

**Suggestion:** **#1** or **#2** is the safest choice for a 2-person team, because iteration is fast and finding the dataset's "interesting properties and insights" is built into the project. **#4** is the best choice if we want an algorithmic project.
