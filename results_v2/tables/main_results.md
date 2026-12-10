
### metr-la (MAE, mean over seeds)

| method | family | 15 min | 30 min | 60 min | avg (15/30/60) | all 12 |
|---|---|---|---|---|---|---|
| hist_avg | simple | 4.186 | 4.186 | 4.187 | 4.186 | 4.186 |
| last_value | simple | 5.674 | 6.202 | 7.123 | 6.333 | 6.254 |
| lightgbm | lightgbm | 2.940 | 3.439 | 4.016 | 3.465 | 3.391 |
| lightgbm_neighbor | lightgbm | 2.913 | 3.415 | 3.990 | 3.440 | 3.367 |
| dcrnn | deep | 2.776 | 3.158 | 3.663 | 3.199 | 3.136 |
| dcrnn_identity | deep | 2.967 | 3.548 | 4.387 | 3.634 | 3.541 |
| dcrnn_random_matched | deep | 2.868 | 3.254 | 3.697 | 3.273 | 3.212 |
| dlinear | deep | 3.282 | 3.991 | 5.136 | 4.137 | 4.023 |
| gwn_both | deep | 2.705 | 3.065 | 3.450 | 3.073 | 3.018 |
| gwn_both_mask | deep | 2.692 | 3.031 | 3.407 | 3.043 | 2.989 |
| gwn_identity | deep | 2.967 | 3.547 | 4.348 | 3.621 | 3.531 |
| gwn_identity_mask | deep | 2.969 | 3.549 | 4.354 | 3.624 | 3.535 |
| gwn_learned | deep | 2.757 | 3.100 | 3.464 | 3.107 | 3.050 |
| gwn_learned_mask | deep | 2.717 | 3.048 | 3.418 | 3.061 | 3.006 |
| gwn_none | deep | 2.974 | 3.557 | 4.360 | 3.630 | 3.541 |
| gwn_none_mask | deep | 2.966 | 3.544 | 4.345 | 3.618 | 3.530 |
| gwn_random | deep | 2.830 | 3.208 | 3.580 | 3.206 | 3.145 |
| gwn_random_matched | deep | 2.829 | 3.209 | 3.586 | 3.208 | 3.146 |
| gwn_random_matched_mask | deep | 2.811 | 3.165 | 3.493 | 3.156 | 3.099 |
| gwn_rewire10 | deep | 2.760 | 3.141 | 3.572 | 3.158 | 3.096 |
| gwn_rewire25 | deep | 2.778 | 3.162 | 3.592 | 3.177 | 3.115 |
| gwn_rewire50 | deep | 2.812 | 3.201 | 3.612 | 3.208 | 3.146 |
| gwn_road | deep | 2.741 | 3.122 | 3.563 | 3.142 | 3.081 |
| gwn_road_mask | deep | 2.708 | 3.055 | 3.444 | 3.069 | 3.013 |
| lstm | deep | 2.982 | 3.566 | 4.369 | 3.639 | 3.549 |
| lstm_mask | deep | 2.973 | 3.555 | 4.360 | 3.629 | 3.540 |
| stgcn | deep | 2.879 | 3.344 | 3.914 | 3.379 | 3.306 |
| stgcn_identity | deep | 2.994 | 3.584 | 4.401 | 3.660 | 3.570 |
| stgcn_random_matched | deep | 2.940 | 3.418 | 3.996 | 3.451 | 3.375 |
| stid | deep | 2.800 | 3.166 | 3.535 | 3.167 | 3.107 |
| stid_compact | deep | 2.851 | 3.212 | 3.606 | 3.223 | 3.157 |
| stid_mask | deep | 2.807 | 3.173 | 3.548 | 3.176 | 3.117 |

### pems-bay (MAE, mean over seeds)

| method | family | 15 min | 30 min | 60 min | avg (15/30/60) | all 12 |
|---|---|---|---|---|---|---|
| hist_avg | simple | 2.632 | 2.631 | 2.629 | 2.631 | 2.631 |
| last_value | simple | 3.318 | 3.696 | 4.377 | 3.797 | 3.740 |
| lightgbm | lightgbm | 1.400 | 1.817 | 2.227 | 1.815 | 1.756 |
| lightgbm_neighbor | lightgbm | 1.396 | 1.811 | 2.220 | 1.809 | 1.749 |
| dcrnn | deep | 1.370 | 1.709 | 2.051 | 1.710 | 1.661 |
| dcrnn_identity | deep | 1.383 | 1.816 | 2.329 | 1.843 | 1.775 |
| dcrnn_random_matched | deep | 1.413 | 1.762 | 2.118 | 1.764 | 1.710 |
| dlinear | deep | 1.580 | 2.143 | 2.965 | 2.229 | 2.135 |
| gwn_both | deep | 1.302 | 1.618 | 1.898 | 1.606 | 1.553 |
| gwn_both_mask | deep | 1.303 | 1.614 | 1.890 | 1.602 | 1.550 |
| gwn_identity | deep | 1.384 | 1.811 | 2.306 | 1.834 | 1.767 |
| gwn_identity_mask | deep | 1.385 | 1.814 | 2.311 | 1.837 | 1.770 |
| gwn_learned | deep | 1.321 | 1.639 | 1.914 | 1.625 | 1.572 |
| gwn_learned_mask | deep | 1.316 | 1.627 | 1.899 | 1.614 | 1.561 |
| gwn_none | deep | 1.386 | 1.814 | 2.311 | 1.837 | 1.770 |
| gwn_none_mask | deep | 1.386 | 1.815 | 2.313 | 1.838 | 1.771 |
| gwn_random | deep | 1.337 | 1.662 | 1.948 | 1.649 | 1.593 |
| gwn_random_matched | deep | 1.335 | 1.656 | 1.939 | 1.643 | 1.588 |
| gwn_random_matched_mask | deep | 1.346 | 1.667 | 1.935 | 1.649 | 1.596 |
| gwn_rewire10 | deep | 1.320 | 1.640 | 1.935 | 1.631 | 1.577 |
| gwn_rewire25 | deep | 1.321 | 1.641 | 1.932 | 1.631 | 1.577 |
| gwn_rewire50 | deep | 1.329 | 1.649 | 1.939 | 1.639 | 1.584 |
| gwn_road | deep | 1.322 | 1.652 | 1.960 | 1.644 | 1.589 |
| gwn_road_mask | deep | 1.326 | 1.649 | 1.938 | 1.638 | 1.584 |
| lstm | deep | 1.386 | 1.815 | 2.314 | 1.838 | 1.771 |
| lstm_mask | deep | 1.389 | 1.820 | 2.320 | 1.843 | 1.776 |
| stgcn | deep | 1.352 | 1.717 | 2.094 | 1.721 | 1.662 |
| stgcn_identity | deep | 1.392 | 1.826 | 2.334 | 1.851 | 1.784 |
| stgcn_random_matched | deep | 1.373 | 1.750 | 2.150 | 1.758 | 1.695 |
| stid | deep | 1.312 | 1.629 | 1.906 | 1.616 | 1.563 |
| stid_compact | deep | 1.349 | 1.681 | 1.984 | 1.671 | 1.613 |
| stid_mask | deep | 1.325 | 1.645 | 1.923 | 1.631 | 1.578 |