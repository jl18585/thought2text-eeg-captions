# Gate 4 Extended — Causal Token Masking & Uncertainty Analysis (`nvol_v3_method4`, `sub-01`, `test_200`)

Evaluated on N = 200 unseen-concept samples with 95% paired bootstrap intervals (10,000 resamples, seed 2023).

## 1. Per-Intervention Summary (Mean [95% CI])

| Intervention | Object Named | Unigram F1 | Visual Attr F1 | Rel/Scene F1 | NLL ↓ | CLIPScore | Cap2Img Top-5 | Distinct | Changed vs Full | Jaccard vs Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | 4 / 200 (2.0%) | 0.296 [0.276, 0.316] | 0.151 [0.094, 0.213] | 0.301 [0.256, 0.348] | 3.022 [2.882, 3.166] | 0.276 [0.259, 0.293] | 18.50 [13.00, 24.00]% | 199 | 0.0% | 1.000 |
| `mask_early_mid` | 1 / 200 (0.5%) | 0.296 [0.275, 0.318] | 0.223 [0.155, 0.295] | 0.319 [0.272, 0.366] | 2.911 [2.780, 3.047] | 0.271 [0.255, 0.287] | 11.50 [7.00, 16.00]% | 199 | 89.0% | 0.496 |
| `mask_late_high` | 1 / 200 (0.5%) | 0.295 [0.275, 0.316] | 0.168 [0.111, 0.231] | 0.287 [0.244, 0.331] | 2.242 [2.143, 2.342] | 0.279 [0.263, 0.295] | 17.00 [12.00, 22.50]% | 181 | 100.0% | 0.238 |
| `mask_both_mean` | 1 / 200 (0.5%) | 0.323 [0.300, 0.345] | 0.277 [0.203, 0.352] | 0.359 [0.319, 0.398] | 2.222 [2.145, 2.303] | 0.273 [0.258, 0.288] | 2.50 [0.50, 5.00]% | 1 | 100.0% | 0.192 |

## 2. Paired Bootstrap Contrasts (95% CI, `*` = CI excludes 0)

| Contrast | nll | clipscore | cap2img_top5_hit | object_hit | unigram_f1 | visual_attr_f1 | relation_scene_f1 |
|---|---|---|---|---|---|---|---|
| `full_minus_mask_early_mid` | +0.1111 [+0.0588, +0.1644] \* | +0.0050 [-0.0073, +0.0175] | +7.00 [+2.50, +12.00] \* | +1.50 [+0.00, +3.50] | +0.0004 [-0.0148, +0.0156] | -0.0721 [-0.1197, -0.0276] \* | -0.0178 [-0.0601, +0.0228] |
| `full_minus_mask_late_high` | +0.7805 [+0.6880, +0.8734] \* | -0.0025 [-0.0209, +0.0155] | +1.50 [-5.00, +8.00] | +1.50 [-0.50, +4.00] | +0.0012 [-0.0211, +0.0231] | -0.0167 [-0.0676, +0.0339] | +0.0140 [-0.0404, +0.0682] |
| `mask_early_mid_minus_mask_late_high` | +0.6694 [+0.5679, +0.7730] \* | -0.0075 [-0.0254, +0.0104] | -5.50 [-12.00, +1.00] | +0.00 [-1.50, +1.50] | +0.0009 [-0.0231, +0.0246] | +0.0555 [-0.0124, +0.1233] | +0.0318 [-0.0277, +0.0905] |
| `full_minus_mask_both_mean` | +0.8001 [+0.6748, +0.9232] \* | +0.0031 [-0.0154, +0.0221] | +16.00 [+10.50, +21.50] \* | +1.50 [-0.50, +4.00] | -0.0263 [-0.0481, -0.0041] \* | -0.1261 [-0.2088, -0.0424] \* | -0.0576 [-0.1088, -0.0050] \* |

## 3. Causal Sensitivity & Double-Dissociation Check

- **Caption change rate (`mask_late_high` − `mask_early_mid`)**: +11.00 pts [+7.00, +15.50] (p=0.0000)
- **Token dissimilarity `1 − Jaccard` (`mask_late_high` − `mask_early_mid`)**: +0.2584 [+0.2172, +0.3005] (p=0.0000)
- **Double-dissociation interaction** `(ΔVisualAttr[early] − ΔVisualAttr[late]) − (ΔRelScene[early] − ΔRelScene[late])`: -0.0222 [-0.1308, +0.0822] (p=0.6886, n=103)
