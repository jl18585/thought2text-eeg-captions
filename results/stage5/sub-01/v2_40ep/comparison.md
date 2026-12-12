# Stage 5 — test retrieval, sub-01, tag `v2_40ep`

200 test conditions (EEG averaged over repetitions), 200 candidate images, evaluated once with the checkpoints chosen on the validation split. Brackets: 95% bootstrap confidence interval over test conditions.

| run | val epoch | Top-1 | Top-3 | Top-5 | Top-10 | MRR | median rank | cos(EEG, true image) |
|---|---|---|---|---|---|---|---|---|
| contrastive_seed2023_lr2.0e-4 | 20 | 17.5% [12.5%, 23.0%] | 29.5% [23.5%, 36.0%] | 43.5% [36.5%, 50.5%] | 59.0% [52.0%, 66.0%] | 0.297 [0.250, 0.347] | 8 | 0.165 |
| mse_seed2023_lr2.0e-4 | 17 | 1.5% [0.0%, 3.5%] | 2.5% [0.5%, 5.0%] | 6.5% [3.5%, 10.0%] | 10.5% [6.5%, 15.0%] | 0.051 [0.035, 0.071] | 67 | 0.747 |
| chance | | 0.5% | 1.5% | 2.5% | 5.0% | 0.029 | 100 | |

## Controls

| run | shuffled pairing: Top-1 mean / 95th pct / p | shifted pairing: best other shift Top-1 | real pairing is the strict maximum | untrained network Top-1 / Top-5 |
|---|---|---|---|---|
| contrastive_seed2023_lr2.0e-4 | 0.5% / 1.5% / 0.0001 | 2.0% | True | 0.5% / 2.0% |
| mse_seed2023_lr2.0e-4 | 0.5% / 1.5% / 0.0509 | 1.5% | False | 0.5% / 2.0% |

## Paired comparison (same test conditions)

| A vs B | metric | A − B | 95% CI | only A right | only B right | McNemar p |
|---|---|---|---|---|---|---|
| contrastive_seed2023_lr2.0e-4 vs mse_seed2023_lr2.0e-4 | Top-1 | +16.0 pts | [+10.5, +22.0] | 35 | 3 | 0.0000 |
| contrastive_seed2023_lr2.0e-4 vs mse_seed2023_lr2.0e-4 | Top-3 | +27.0 pts | [+20.5, +34.0] | 58 | 4 | 0.0000 |
| contrastive_seed2023_lr2.0e-4 vs mse_seed2023_lr2.0e-4 | Top-5 | +37.0 pts | [+29.5, +45.0] | 83 | 9 | 0.0000 |
| contrastive_seed2023_lr2.0e-4 vs mse_seed2023_lr2.0e-4 | Top-10 | +48.5 pts | [+40.5, +56.5] | 107 | 10 | 0.0000 |
| contrastive_seed2023_lr2.0e-4 vs mse_seed2023_lr2.0e-4 | MRR | +0.246 | [+0.193, +0.300] | | | |

Reference only: the midterm report gave Top-1 / Top-3 / Top-5 = 13.0% / 20.5% / 33.5% for route A (Subject 01, 20 epochs) with code and feature files that no longer exist, so it is not the same pipeline.

These numbers are the fixed test result for this tag. They are not to be used for choosing training settings; every evaluation of the test split is logged in `test_evaluations.jsonl`.
