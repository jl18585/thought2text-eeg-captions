# Stage 8 — paired differences, `v3s_img_k16` (sub-01)

Mean difference over the same 200 test conditions, 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

| difference (same test conditions) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore |
|---|---|---|---|---|---|---|---|---|---|---|
| image:real − image:shuffled | +26.6 [+23.3, +29.9] \* | +21.8 [+18.5, +25.2] \* | +26.0 [+22.7, +29.3] \* | +24.7 [+21.3, +28.0] \* | +14.3 [+11.4, +17.5] \* | +27.0 [+23.6, +30.4] \* | +0.041 [+0.037, +0.045] \* | -0.05 [-0.15, +0.05] | +1.62 [+1.47, +1.77] \* | +0.37 [+0.35, +0.39] \* |
| image:real − image:constant | +16.0 [+12.7, +19.3] \* | +16.3 [+12.8, +20.0] \* | +15.1 [+11.8, +18.5] \* | +16.4 [+13.2, +19.7] \* | +12.1 [+9.0, +15.3] \* | +19.9 [+16.2, +23.6] \* | +0.035 [+0.032, +0.039] \* | +0.10 [-0.02, +0.21] | +1.65 [+1.50, +1.80] \* | +0.41 [+0.39, +0.43] \* |
