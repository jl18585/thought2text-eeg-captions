# `v2_imgpre_qwen25_7b` − `v1_qwen25_7b` (sub-01)

Same conditions in both tags; mean difference with a 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

## Validation (stage 6): caption loss per token, lower is better

| route | old | new | new − old | object named, old → new (of 740) |
|---|---|---|---|---|
| contrastive | 2.3227 | 2.3027 | -0.0200 [-0.0328, -0.0072] \* | 5 → 7 |
| mse | 2.2264 | 2.1989 | -0.0274 [-0.0360, -0.0188] \* | 1 → 5 |

## Test (stage 8): captions from real EEG, new − old, 200 conditions

| route | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named, old → new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| contrastive | -0.7 [-2.6, +1.2] | -0.1 [-1.4, +1.2] | -0.9 [-2.8, +1.0] | -0.6 [-2.4, +1.2] | +0.0 [-0.6, +0.7] | -0.6 [-2.7, +1.5] | +0.002 [-0.000, +0.005] | -0.01 [-0.04, +0.01] | +0.05 [-0.03, +0.13] | +0.02 [-0.00, +0.03] | 1 → 2 |
| mse | -3.3 [-4.9, -1.7] \* | -2.3 [-3.6, -1.0] \* | -3.1 [-4.7, -1.5] \* | -3.2 [-4.8, -1.6] \* | -0.9 [-1.5, -0.3] \* | -5.1 [-7.1, -3.0] \* | -0.004 [-0.007, -0.002] \* | +0.01 [-0.03, +0.07] | -0.03 [-0.09, +0.03] | +0.00 [-0.01, +0.02] | 0 → 0 |
