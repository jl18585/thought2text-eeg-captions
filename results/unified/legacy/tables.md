# Earlier results in the unified tables (historical protocols)

Produced by `python scripts/b2t.py rescore-legacy` from the per-caption files in `results/`. Each block is one historical protocol; blocks are **not comparable with each other** and none is a result of protocol `b2t_v2`. Scores are test-split scores of sub-01; that split had been evaluated repeatedly, so every block is exploratory.

### Protocol `main_v1`

Historical. Condition-level validation split, long reference captions (`qwen25vl7b`), 1 soft token, EEG adapters trained on EEG (v1) or picture-pretrained then EEG (v2). Test split looked at while designing later systems.

| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Obj named | Obj named (alias) | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1_qwen25_7b / contrastive | contrastive:real | 200 | 24.3 | 22.3 | 21.4 | 3.9 | 20.4 | 0.889 | 4.97 | 1.14 | 0.22 | 0.5 | 0.5 | 176 |
| v1_qwen25_7b / contrastive | contrastive:shuffled | 200 | 20.7 | 18.5 | 18.6 | 3.2 | 17.8 | 0.880 | 4.96 | 1.02 | 0.17 | 0.0 | 0.0 | 176 |
| v1_qwen25_7b / contrastive | contrastive:constant | 200 | 15.4 | 14.5 | 14.1 | 2.5 | 13.6 | 0.886 | 5.00 | 1.01 | 0.14 | 0.0 | 0.0 | 1 |
| v1_qwen25_7b / mse | mse:real | 200 | 25.9 | 23.6 | 23.2 | 4.4 | 23.1 | 0.889 | 4.95 | 1.11 | 0.20 | 0.0 | 0.0 | 68 |
| v1_qwen25_7b / mse | mse:shuffled | 200 | 22.7 | 21.0 | 20.1 | 4.2 | 20.6 | 0.884 | 4.96 | 1.04 | 0.18 | 0.0 | 0.0 | 68 |
| v1_qwen25_7b / mse | mse:constant | 200 | 18.7 | 17.1 | 17.0 | 2.9 | 15.4 | 0.869 | 5.00 | 1.06 | 0.21 | 0.5 | 0.5 | 1 |
| v2_imgpre_qwen25_7b / contrastive | contrastive:real | 200 | 23.6 | 21.4 | 20.9 | 3.9 | 19.9 | 0.891 | 4.96 | 1.19 | 0.24 | 1.0 | 1.0 | 180 |
| v2_imgpre_qwen25_7b / contrastive | contrastive:shuffled | 200 | 19.5 | 17.6 | 17.3 | 2.9 | 16.1 | 0.881 | 4.94 | 1.05 | 0.18 | 0.0 | 0.0 | 180 |
| v2_imgpre_qwen25_7b / contrastive | contrastive:constant | 200 | 4.7 | 4.6 | 3.6 | 0.7 | 6.7 | 0.887 | 5.00 | 1.00 | 0.18 | 0.0 | 0.0 | 1 |
| v2_imgpre_qwen25_7b / mse | mse:real | 200 | 22.6 | 20.5 | 20.1 | 3.5 | 18.0 | 0.885 | 4.96 | 1.08 | 0.20 | 0.0 | 0.0 | 92 |
| v2_imgpre_qwen25_7b / mse | mse:shuffled | 200 | 21.2 | 19.1 | 18.4 | 3.2 | 16.9 | 0.881 | 4.95 | 1.02 | 0.17 | 0.0 | 0.0 | 92 |
| v2_imgpre_qwen25_7b / mse | mse:constant | 200 | 18.7 | 17.1 | 17.0 | 2.9 | 15.4 | 0.869 | 5.00 | 1.06 | 0.21 | 0.5 | 0.5 | 1 |
| v1_qwen25_7b / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 18.5 | 17.6 | 16.5 | 2.9 | 16.7 | 0.878 | 4.92 | 1.04 | 0.18 | 0.0 | 0.0 | 200 |
| v1_qwen25_7b / anchor | anchor:reference (reference, not EEG) | 200 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1.000 | 5.00 | 5.00 | 0.70 | 99.5 | 99.5 | 200 |
| v2_imgpre_qwen25_7b / upper | upper:image_vector (reference, not EEG) | 200 | 40.5 | 36.6 | 35.9 | 9.6 | 37.3 | 0.920 | 4.86 | 2.29 | 0.57 | 39.0 | 39.0 | 200 |
| v2_imgpre_qwen25_7b / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 18.5 | 17.6 | 16.5 | 2.9 | 16.7 | 0.878 | 4.92 | 1.04 | 0.18 | 0.0 | 0.0 | 200 |
| v2_imgpre_qwen25_7b / anchor | anchor:reference (reference, not EEG) | 200 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1.000 | 5.00 | 5.00 | 0.70 | 99.5 | 99.5 | 200 |

### Protocol `main_v3s`

Historical. Picture vectors only (no EEG), short reference captions (`qwen25vl7b_simple`), condition-level split with 100 held-out concepts. All rows are picture-feature references.

| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Obj named | Obj named (alias) | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3s_img_k1 / image | image:real (reference, not EEG) | 200 | 48.1 | 47.5 | 43.0 | 15.4 | 45.5 | 0.939 | 4.82 | 2.43 | 0.54 | 40.5 | 40.5 | 200 |
| v3s_img_k1 / image | image:shuffled (reference, not EEG) | 200 | 25.3 | 24.9 | 22.4 | 4.7 | 22.8 | 0.902 | 4.84 | 1.08 | 0.22 | 0.0 | 0.0 | 200 |
| v3s_img_k1 / image | image:constant (reference, not EEG) | 200 | 15.5 | 15.5 | 14.1 | 2.8 | 14.6 | 0.897 | 5.00 | 1.01 | 0.22 | 0.0 | 0.0 | 1 |
| v3s_img_k1 / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 22.8 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 0.0 | 0.0 | 200 |
| v3s_img_k1 / anchor | anchor:reference (reference, not EEG) | 200 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 99.5 | 99.5 | 200 |
| v3s_img_k16 / image | image:real (reference, not EEG) | 200 | 51.4 | 50.5 | 46.7 | 19.3 | 49.6 | 0.943 | 4.78 | 2.69 | 0.59 | 42.0 | 42.0 | 199 |
| v3s_img_k16 / image | image:shuffled (reference, not EEG) | 200 | 24.8 | 24.5 | 22.1 | 5.0 | 22.7 | 0.903 | 4.83 | 1.07 | 0.22 | 0.0 | 0.0 | 199 |
| v3s_img_k16 / image | image:constant (reference, not EEG) | 200 | 35.4 | 35.3 | 30.3 | 7.3 | 29.7 | 0.908 | 4.68 | 1.05 | 0.18 | 0.5 | 0.5 | 1 |
| v3s_img_k16 / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 22.8 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 0.0 | 0.0 | 200 |
| v3s_img_k16 / anchor | anchor:reference (reference, not EEG) | 200 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 99.5 | 99.5 | 200 |

### Protocol `nvol_v3`

Historical. Concept-level split, short captions, temporal gating / flow bridge / dual-stream adapter recipe of `feat/temporal-nvol-flow`; adapters trained on pictures only and frozen. G3-0 is the picture-feature reference.

| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nvol_v3_method4 / G3-1_single_final | G3-1_single_final | 200 | 29.4 | 29.2 | 26.3 | 6.6 | 27.2 | 0.909 | 4.79 | 1.26 | 0.28 | 12.5 | 1.0 | 1.0 | 3.21 | 194 |
| nvol_v3_method4 / G3-1_final_via_nvol | G3-1_final_via_nvol | 200 | 29.2 | 28.8 | 26.1 | 6.5 | 28.1 | 0.909 | 4.86 | 1.26 | 0.29 | 18.0 | 0.5 | 0.5 | 3.13 | 197 |
| nvol_v3_method4 / G3-1_final_via_nvol_dual | G3-1_final_via_nvol_dual | 200 | 28.7 | 28.2 | 25.5 | 6.0 | 27.0 | 0.907 | 4.86 | 1.25 | 0.30 | 20.0 | 1.0 | 1.0 | 3.01 | 199 |
| nvol_v3_method4 / G3-2_single_mid | G3-2_single_mid | 200 | 31.3 | 30.7 | 28.0 | 6.7 | 28.6 | 0.912 | 4.78 | 1.28 | 0.28 | 12.0 | 0.5 | 0.5 | 2.22 | 182 |
| nvol_v3_method4 / G3-3_entangled_dual | G3-3_entangled_dual | 200 | 29.3 | 28.6 | 26.3 | 6.5 | 27.6 | 0.910 | 4.86 | 1.26 | 0.29 | 18.0 | 0.5 | 0.5 | 2.95 | 197 |
| nvol_v3_method4 / G3-4_disentangled_dual | G3-4_disentangled_dual | 200 | 29.1 | 28.8 | 25.9 | 5.6 | 25.8 | 0.908 | 4.82 | 1.23 | 0.28 | 18.5 | 2.0 | 2.0 | 3.02 | 199 |
| nvol_v3_method4 / G3-5_swapped_control | G3-5_swapped_control | 200 | 28.1 | 27.9 | 25.1 | 6.0 | 27.2 | 0.908 | 4.83 | 1.26 | 0.28 | 18.5 | 1.0 | 1.0 | 2.97 | 200 |
| nvol_v3_method4 / G3-6_shuffled_control | G3-6_shuffled_control | 200 | 24.6 | 24.5 | 21.8 | 4.9 | 22.5 | 0.898 | 4.80 | 1.05 | 0.20 | 2.5 | 0.0 | 0.0 | 3.99 | 199 |
| nvol_v3_method4 / G3-4_recentered | G3-4_recentered | 200 | 26.2 | 25.9 | 23.7 | 5.4 | 23.6 | 0.906 | 4.77 | 1.18 | 0.28 | 17.5 | 0.0 | 0.0 | 3.11 | 199 |
| nvol_v3_method4 / G3-4_map_rescaled | G3-4_map_rescaled | 200 | 27.5 | 27.2 | 24.5 | 5.6 | 25.5 | 0.908 | 4.72 | 1.26 | 0.29 | 14.0 | 0.0 | 0.0 | 3.03 | 191 |
| nvol_v3_method4 / G3-0_upper_image | G3-0_upper_image (reference, not EEG) | 200 | 52.3 | 51.5 | 47.0 | 19.7 | 50.0 | 0.945 | 4.80 | 2.77 | 0.58 | 96.0 | 43.0 | 43.0 | 1.14 | 200 |
| nvol_v3_method4 / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 22.8 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 2.5 | 0.0 | 0.0 | – | 200 |
| nvol_v3_method4 / anchor | anchor:reference (reference, not EEG) | 200 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 100.0 | 99.5 | 99.5 | – | 200 |

## Paired comparisons (same test conditions, same references)

Mean difference with a 95% percentile bootstrap interval (10000 resamples of test conditions, seed 2023); \* = the interval excludes 0. Intervals describe fixed models, not training-seed or subject variation.

**main_v1: v1 contrastive, real − shuffled EEG**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 24.3 | 20.7 | +3.5 \* | [+1.8, +5.3] | sample (200) | 200 |
| ROUGE-L | 22.3 | 18.5 | +3.7 \* | [+2.0, +5.5] | sample (200) | 200 |
| BLEU-1 | 21.4 | 18.6 | +2.8 \* | [+1.1, +4.5] | sample (200) | 200 |
| BLEU-4 | 3.9 | 3.2 | +0.7 \* | [+0.2, +1.2] | sample (200) | 200 |
| METEOR | 20.4 | 17.8 | +2.7 \* | [+1.0, +4.3] | sample (200) | 200 |
| BERTScore | 0.889 | 0.880 | +0.008 \* | [+0.006, +0.011] | sample (200) | 200 |
| Fluency | 4.97 | 4.96 | +0.01 | [-0.03, +0.04] | sample (200) | 200 |
| Adequacy | 1.14 | 1.02 | +0.12 \* | [+0.07, +0.18] | sample (200) | 200 |
| CLIPScore | 0.22 | 0.17 | +0.05 \* | [+0.03, +0.07] | sample (200) | 200 |
| Obj named | 0.5 | 0.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |

**main_v1: v1 contrastive, real − one constant caption**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 24.3 | 15.4 | +8.9 \* | [+7.1, +10.7] | sample (200) | 200 |
| ROUGE-L | 22.3 | 14.5 | +7.8 \* | [+6.1, +9.4] | sample (200) | 200 |
| BLEU-1 | 21.4 | 14.1 | +7.4 \* | [+5.7, +9.0] | sample (200) | 200 |
| BLEU-4 | 3.9 | 2.5 | +1.4 \* | [+1.0, +1.9] | sample (200) | 200 |
| METEOR | 20.4 | 13.6 | +6.9 \* | [+5.2, +8.6] | sample (200) | 200 |
| BERTScore | 0.889 | 0.886 | +0.003 \* | [+0.001, +0.006] | sample (200) | 200 |
| Fluency | 4.97 | 5.00 | -0.03 \* | [-0.05, -0.01] | sample (200) | 200 |
| Adequacy | 1.14 | 1.01 | +0.13 \* | [+0.07, +0.19] | sample (200) | 200 |
| CLIPScore | 0.22 | 0.14 | +0.09 \* | [+0.07, +0.11] | sample (200) | 200 |
| Obj named | 0.5 | 0.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |

**main_v1: v1 MSE, real − shuffled EEG**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 25.9 | 22.7 | +3.1 \* | [+1.3, +5.0] | sample (200) | 200 |
| ROUGE-L | 23.6 | 21.0 | +2.6 \* | [+0.9, +4.3] | sample (200) | 200 |
| BLEU-1 | 23.2 | 20.1 | +3.1 \* | [+1.3, +4.9] | sample (200) | 200 |
| BLEU-4 | 4.4 | 4.2 | +0.3 | [-0.4, +0.9] | sample (200) | 200 |
| METEOR | 23.1 | 20.6 | +2.5 \* | [+0.4, +4.5] | sample (200) | 200 |
| BERTScore | 0.889 | 0.884 | +0.005 \* | [+0.003, +0.008] | sample (200) | 200 |
| Fluency | 4.95 | 4.96 | -0.01 | [-0.07, +0.04] | sample (200) | 200 |
| Adequacy | 1.11 | 1.04 | +0.07 \* | [+0.02, +0.12] | sample (200) | 200 |
| CLIPScore | 0.20 | 0.18 | +0.02 \* | [+0.01, +0.04] | sample (200) | 200 |
| Obj named | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |

**main_v1: picture pre-training, contrastive (v2 − v1, real EEG)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 23.6 | 24.3 | -0.7 | [-2.6, +1.2] | sample (200) | 200 |
| ROUGE-L | 21.4 | 22.3 | -0.9 | [-2.8, +1.0] | sample (200) | 200 |
| BLEU-1 | 20.9 | 21.4 | -0.6 | [-2.4, +1.2] | sample (200) | 200 |
| BLEU-4 | 3.9 | 3.9 | +0.0 | [-0.6, +0.7] | sample (200) | 200 |
| METEOR | 19.9 | 20.4 | -0.6 | [-2.7, +1.5] | sample (200) | 200 |
| BERTScore | 0.891 | 0.889 | +0.002 | [-0.000, +0.005] | sample (200) | 200 |
| Fluency | 4.96 | 4.97 | -0.01 | [-0.04, +0.01] | sample (200) | 200 |
| Adequacy | 1.19 | 1.14 | +0.05 | [-0.03, +0.13] | sample (200) | 200 |
| CLIPScore | 0.24 | 0.22 | +0.02 | [-0.00, +0.03] | sample (200) | 200 |
| Obj named | 1.0 | 0.5 | +0.5 | [-1.0, +2.5] | sample (200) | 200 |

**main_v1: v2 picture feature − v2 contrastive real EEG (same reference captions)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 40.5 | 23.6 | +16.9 \* | [+14.3, +19.4] | sample (200) | 200 |
| ROUGE-L | 36.6 | 21.4 | +15.1 \* | [+12.7, +17.7] | sample (200) | 200 |
| BLEU-1 | 35.9 | 20.9 | +15.0 \* | [+12.6, +17.5] | sample (200) | 200 |
| BLEU-4 | 9.6 | 3.9 | +5.6 \* | [+4.0, +7.3] | sample (200) | 200 |
| METEOR | 37.3 | 19.9 | +17.4 \* | [+14.7, +20.1] | sample (200) | 200 |
| BERTScore | 0.920 | 0.891 | +0.029 \* | [+0.026, +0.033] | sample (200) | 200 |
| Fluency | 4.86 | 4.96 | -0.10 \* | [-0.17, -0.05] | sample (200) | 200 |
| Adequacy | 2.29 | 1.19 | +1.10 \* | [+0.96, +1.24] | sample (200) | 200 |
| CLIPScore | 0.57 | 0.24 | +0.33 \* | [+0.31, +0.35] | sample (200) | 200 |
| Obj named | 39.0 | 1.0 | +38.0 \* | [+31.5, +44.5] | sample (200) | 200 |

**main_v3s: picture vectors, k = 16 − k = 1**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 51.4 | 48.1 | +3.3 \* | [+0.6, +6.0] | sample (200) | 200 |
| ROUGE-L | 50.5 | 47.5 | +3.0 \* | [+0.2, +5.7] | sample (200) | 200 |
| BLEU-1 | 46.7 | 43.0 | +3.8 \* | [+1.1, +6.5] | sample (200) | 200 |
| BLEU-4 | 19.3 | 15.4 | +4.0 \* | [+1.0, +7.1] | sample (200) | 200 |
| METEOR | 49.6 | 45.5 | +4.1 \* | [+0.9, +7.3] | sample (200) | 200 |
| BERTScore | 0.943 | 0.939 | +0.004 \* | [+0.001, +0.008] | sample (200) | 200 |
| Fluency | 4.78 | 4.82 | -0.04 | [-0.12, +0.04] | sample (200) | 200 |
| Adequacy | 2.69 | 2.43 | +0.27 \* | [+0.12, +0.42] | sample (200) | 200 |
| CLIPScore | 0.59 | 0.54 | +0.04 \* | [+0.03, +0.06] | sample (200) | 200 |
| Obj named | 42.0 | 40.5 | +1.5 | [-5.5, +9.0] | sample (200) | 200 |

**nvol_v3: matched dual stream − shuffled EEG**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 29.1 | 24.6 | +4.5 \* | [+2.0, +7.0] | sample (200) | 200 |
| ROUGE-L | 28.8 | 24.5 | +4.4 \* | [+1.9, +6.8] | sample (200) | 200 |
| BLEU-1 | 25.9 | 21.8 | +4.1 \* | [+1.7, +6.4] | sample (200) | 200 |
| BLEU-4 | 5.6 | 4.9 | +0.7 | [-0.2, +1.7] | sample (200) | 200 |
| METEOR | 25.8 | 22.5 | +3.3 \* | [+0.9, +5.8] | sample (200) | 200 |
| BERTScore | 0.908 | 0.898 | +0.010 \* | [+0.007, +0.013] | sample (200) | 200 |
| Fluency | 4.82 | 4.80 | +0.01 | [-0.09, +0.12] | sample (200) | 200 |
| Adequacy | 1.23 | 1.05 | +0.17 \* | [+0.11, +0.24] | sample (200) | 200 |
| CLIPScore | 0.28 | 0.20 | +0.07 \* | [+0.05, +0.09] | sample (200) | 200 |
| Cap2Img@5 | 18.5 | 2.5 | +16.0 \* | [+10.5, +22.0] | sample (200) | 200 |
| Obj named | 2.0 | 0.0 | +2.0 \* | [+0.5, +4.0] | sample (200) | 200 |
| Ref NLL | 3.02 | 3.99 | -0.97 \* | [-1.12, -0.82] | sample (200) | 200 |

**nvol_v3: matched dual stream − single stream, final layer**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 29.1 | 29.4 | -0.3 | [-2.7, +2.0] | sample (200) | 200 |
| ROUGE-L | 28.8 | 29.2 | -0.3 | [-2.7, +2.1] | sample (200) | 200 |
| BLEU-1 | 25.9 | 26.3 | -0.4 | [-2.7, +1.8] | sample (200) | 200 |
| BLEU-4 | 5.6 | 6.6 | -1.0 | [-2.3, +0.2] | sample (200) | 200 |
| METEOR | 25.8 | 27.2 | -1.3 | [-3.7, +1.0] | sample (200) | 200 |
| BERTScore | 0.908 | 0.909 | -0.002 | [-0.005, +0.001] | sample (200) | 200 |
| Fluency | 4.82 | 4.79 | +0.03 | [-0.07, +0.12] | sample (200) | 200 |
| Adequacy | 1.23 | 1.26 | -0.04 | [-0.10, +0.04] | sample (200) | 200 |
| CLIPScore | 0.28 | 0.28 | -0.00 | [-0.02, +0.02] | sample (200) | 200 |
| Cap2Img@5 | 18.5 | 12.5 | +6.0 | [+0.0, +12.0] | sample (200) | 200 |
| Obj named | 2.0 | 1.0 | +1.0 | [-1.5, +3.5] | sample (200) | 200 |
| Ref NLL | 3.02 | 3.21 | -0.18 \* | [-0.31, -0.06] | sample (200) | 200 |

**nvol_v3: matched dual stream − entangled dual stream**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 29.1 | 29.3 | -0.2 | [-2.4, +1.9] | sample (200) | 200 |
| ROUGE-L | 28.8 | 28.6 | +0.2 | [-1.9, +2.3] | sample (200) | 200 |
| BLEU-1 | 25.9 | 26.3 | -0.4 | [-2.5, +1.6] | sample (200) | 200 |
| BLEU-4 | 5.6 | 6.5 | -0.9 | [-1.8, +0.0] | sample (200) | 200 |
| METEOR | 25.8 | 27.6 | -1.7 | [-4.0, +0.5] | sample (200) | 200 |
| BERTScore | 0.908 | 0.910 | -0.002 | [-0.005, +0.000] | sample (200) | 200 |
| Fluency | 4.82 | 4.86 | -0.04 | [-0.13, +0.05] | sample (200) | 200 |
| Adequacy | 1.23 | 1.26 | -0.04 | [-0.11, +0.03] | sample (200) | 200 |
| CLIPScore | 0.28 | 0.29 | -0.01 | [-0.03, +0.00] | sample (200) | 200 |
| Cap2Img@5 | 18.5 | 18.0 | +0.5 | [-6.0, +7.0] | sample (200) | 200 |
| Obj named | 2.0 | 0.5 | +1.5 | [+0.0, +3.5] | sample (200) | 200 |
| Ref NLL | 3.02 | 2.95 | +0.07 | [-0.02, +0.17] | sample (200) | 200 |

**nvol_v3: matched dual stream − swapped windows**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 29.1 | 28.1 | +1.0 | [-1.3, +3.4] | sample (200) | 200 |
| ROUGE-L | 28.8 | 27.9 | +0.9 | [-1.3, +3.3] | sample (200) | 200 |
| BLEU-1 | 25.9 | 25.1 | +0.8 | [-1.4, +3.1] | sample (200) | 200 |
| BLEU-4 | 5.6 | 6.0 | -0.4 | [-1.3, +0.4] | sample (200) | 200 |
| METEOR | 25.8 | 27.2 | -1.3 | [-3.5, +0.9] | sample (200) | 200 |
| BERTScore | 0.908 | 0.908 | -0.000 | [-0.003, +0.002] | sample (200) | 200 |
| Fluency | 4.82 | 4.83 | -0.02 | [-0.10, +0.06] | sample (200) | 200 |
| Adequacy | 1.23 | 1.26 | -0.04 | [-0.12, +0.03] | sample (200) | 200 |
| CLIPScore | 0.28 | 0.28 | -0.01 | [-0.03, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 18.5 | 18.5 | +0.0 | [-6.5, +6.5] | sample (200) | 200 |
| Obj named | 2.0 | 1.0 | +1.0 | [+0.0, +2.5] | sample (200) | 200 |
| Ref NLL | 3.02 | 2.97 | +0.06 | [-0.04, +0.15] | sample (200) | 200 |

**nvol_v3: picture feature − matched dual stream**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 52.3 | 29.1 | +23.2 \* | [+19.9, +26.5] | sample (200) | 200 |
| ROUGE-L | 51.5 | 28.8 | +22.7 \* | [+19.3, +26.0] | sample (200) | 200 |
| BLEU-1 | 47.0 | 25.9 | +21.1 \* | [+17.9, +24.4] | sample (200) | 200 |
| BLEU-4 | 19.7 | 5.6 | +14.1 \* | [+11.1, +17.3] | sample (200) | 200 |
| METEOR | 50.0 | 25.8 | +24.1 \* | [+20.6, +27.7] | sample (200) | 200 |
| BERTScore | 0.945 | 0.908 | +0.037 \* | [+0.033, +0.041] | sample (200) | 200 |
| Fluency | 4.80 | 4.82 | -0.01 | [-0.10, +0.09] | sample (200) | 200 |
| Adequacy | 2.77 | 1.23 | +1.54 \* | [+1.38, +1.70] | sample (200) | 200 |
| CLIPScore | 0.58 | 0.28 | +0.31 \* | [+0.29, +0.33] | sample (200) | 200 |
| Cap2Img@5 | 96.0 | 18.5 | +77.5 \* | [+71.5, +83.0] | sample (200) | 200 |
| Obj named | 43.0 | 2.0 | +41.0 \* | [+34.0, +48.0] | sample (200) | 200 |
| Ref NLL | 1.14 | 3.02 | -1.88 \* | [-2.01, -1.75] | sample (200) | 200 |

## Checks

- Text metrics recomputed from the stored captions vs stored values (max absolute difference): bleu1 1.11e-16, bleu4 9.89e-17, meteor 1.11e-16, rouge1 1.11e-16, rouge2 9.71e-17, rougeL 1.11e-16
- Object naming: unified strict definition differs from the stored flag in 0 of 8000 rows
- CLIPScore = 2.5 × max(cos, 0) applied exactly once: main_v1: yes (max error 2.5e-16), main_v3s: yes (max error 2.2e-16), nvol_v3: yes (max error 2.5e-16)
- Missing sources: none
