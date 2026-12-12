# Stage 8 — paired differences, `v3s_img_k1` (sub-01)

Mean difference over the same 200 test conditions, 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

| difference (same test conditions) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore |
|---|---|---|---|---|---|---|---|---|---|---|
| image:real − image:shuffled | +22.8 [+19.5, +26.1] \* | +18.2 [+15.1, +21.4] \* | +22.6 [+19.3, +25.9] \* | +20.6 [+17.3, +23.8] \* | +10.6 [+8.2, +13.2] \* | +22.7 [+19.3, +26.1] \* | +0.037 [+0.033, +0.040] \* | -0.03 [-0.13, +0.07] | +1.34 [+1.20, +1.50] \* | +0.32 [+0.30, +0.34] \* |
| image:real − image:constant | +32.5 [+29.1, +35.9] \* | +22.7 [+19.5, +25.9] \* | +31.9 [+28.5, +35.4] \* | +28.8 [+25.5, +32.2] \* | +12.6 [+10.1, +15.2] \* | +30.9 [+27.4, +34.3] \* | +0.042 [+0.039, +0.046] \* | -0.18 [-0.26, -0.11] \* | +1.42 [+1.27, +1.57] \* | +0.32 [+0.30, +0.35] \* |
