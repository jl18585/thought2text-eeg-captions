# Stage 4 runs — tag `b2t_v2_final`, sub-01

Monitored metric: `val_top5` (max). ★ = chosen for its route.

| | route | lr | best epoch | epochs run | stop | val Top-1 | val Top-5 | val MRR | val median rank | val cos | train-subset Top-5 | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | contrastive | 0.0001 | 37 | 40 | max_epochs | 3.2% | 12.6% | 0.0883 | 51 | 0.114 | 44.3% | 74 |
|  | contrastive | 0.0002 | 31 | 40 | max_epochs | 3.2% | 13.6% | 0.0937 | 47 | 0.117 | 62.0% | 71 |
|  | contrastive | 0.0005 | 23 | 33 | early_stop | 4.1% | 13.9% | 0.1014 | 47 | 0.117 | 79.7% | 58 |
| ★ | contrastive | 0.001 | 8 | 18 | early_stop | 3.1% | 14.7% | 0.0932 | 53 | 0.117 | 50.0% | 32 |
|  | mse | 0.0001 | 21 | 31 | early_stop | 0.3% | 1.6% | 0.0159 | 305 | 0.729 | 2.0% | 55 |
|  | mse | 0.0002 | 26 | 36 | early_stop | 0.5% | 2.3% | 0.0220 | 264 | 0.735 | 3.8% | 64 |
|  | mse | 0.0005 | 30 | 40 | early_stop | 0.9% | 4.1% | 0.0304 | 234 | 0.737 | 6.1% | 70 |
| ★ | mse | 0.001 | 33 | 40 | max_epochs | 0.8% | 4.2% | 0.0311 | 234 | 0.738 | 7.8% | 71 |

Chance: Top-1 0.1%, MRR 0.0097, median rank 370.  
Predicting the mean training image vector for every sample gives val cos 0.725 (MSE 0.000717).
