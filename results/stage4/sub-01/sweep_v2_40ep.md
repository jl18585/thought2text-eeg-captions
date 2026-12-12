# Stage 4 runs — tag `v2_40ep`, sub-01

Monitored metric: `val_top5` (max). ★ = chosen for its route.

| | route | lr | best epoch | epochs run | stop | val Top-1 | val Top-5 | val MRR | val median rank | val cos | train-subset Top-5 | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ★ | contrastive | 0.0002 | 20 | 30 | early_stop | 3.1% | 15.3% | 0.1019 | 42 | 0.121 | 55.3% | 53 |
| ★ | mse | 0.0002 | 17 | 27 | early_stop | 0.5% | 2.7% | 0.0241 | 257 | 0.740 | 3.4% | 47 |

Chance: Top-1 0.1%, MRR 0.0097, median rank 370.  
Predicting the mean training image vector for every sample gives val cos 0.731 (MSE 0.000699).
