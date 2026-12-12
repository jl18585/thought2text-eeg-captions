# Stage 6 — validation statistics `v1_qwen25_7b` (sub-01)

740 validation conditions, bootstrap with 10000 resamples of the conditions (seed 2023); square brackets are 95% intervals. Losses are per caption token.

| route | val loss | gap: shuffled − real | gap: mean vector − real | samples where real < shuffled | word F1: real − shuffled | object named (real / shuffled) | distinct captions | most common caption |
|---|---|---|---|---|---|---|---|---|
| contrastive | 2.3227 [2.2858, 2.3610] | +0.2106 [+0.1888, +0.2331] | +0.0801 [+0.0623, +0.0982] | 74.6% | +0.0269 [+0.0179, +0.0358] | 5 / 0 of 740 | 584 | “Several colorful candies in a bowl.” × 10 |
| mse | 2.2264 [2.1909, 2.2628] | +0.1197 [+0.1058, +0.1341] | +0.0668 [+0.0560, +0.0776] | 74.9% | +0.0200 [+0.0103, +0.0301] | 1 / 1 of 740 | 215 | “An elegant black leather belt with a silver buckle.” × 40 |

**contrastive − mse** (same validation conditions): val loss +0.0963 [+0.0820, +0.1107]; shuffle gap +0.0909 [+0.0745, +0.1074]; mse has the lower loss on 69.1% of the conditions.
