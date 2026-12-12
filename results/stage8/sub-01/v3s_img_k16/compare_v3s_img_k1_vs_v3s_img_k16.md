# `v3s_img_k16` − `v3s_img_k1` (sub-01)

Same conditions in both tags; mean difference with a 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

## Validation (stage 6): caption loss per token, lower is better

| route | old | new | new − old | object named, old → new (of 740) |
|---|---|---|---|---|
| image | 1.3876 | 1.1706 | -0.2170 [-0.2413, -0.1922] \* | 404 → 527 |

## Test (stage 8): captions from the real input vectors, new − old, 200 conditions

| route | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named, old → new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image | +3.3 [+0.6, +6.0] \* | +4.2 [+0.8, +7.6] \* | +3.0 [+0.2, +5.7] \* | +3.8 [+1.1, +6.5] \* | +4.0 [+1.0, +7.1] \* | +4.1 [+0.9, +7.3] \* | +0.004 [+0.001, +0.008] \* | -0.04 [-0.12, +0.04] | +0.27 [+0.12, +0.42] \* | +0.04 [+0.03, +0.06] \* | 81 → 84 |
