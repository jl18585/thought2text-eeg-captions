# Gate 4 Extended — Causal Token Masking & Uncertainty Analysis (`nvol_v3_method4`, `sub-01`, `val_concept_740`)

Evaluated on N = 740 unseen-concept samples with 95% paired bootstrap intervals (10,000 resamples, seed 2023).

## 1. Per-Intervention Summary (Mean [95% CI])

| Intervention | Object Named | Unigram F1 | Visual Attr F1 | Rel/Scene F1 | CLIPScore | Cap2Img Top-5 | Distinct | Changed vs Full | Jaccard vs Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | 3 / 740 (0.4%) | 0.260 [0.249, 0.270] | 0.170 [0.142, 0.199] | 0.248 [0.224, 0.272] | 0.275 [0.267, 0.284] | 4.46 [2.97, 5.95]% | 733 | 0.0% | 1.000 |
| `mask_early_mid` | 3 / 740 (0.4%) | 0.260 [0.249, 0.270] | 0.147 [0.121, 0.175] | 0.252 [0.229, 0.276] | 0.265 [0.257, 0.273] | 3.24 [2.03, 4.59]% | 730 | 88.5% | 0.488 |
| `mask_late_high` | 2 / 740 (0.3%) | 0.262 [0.252, 0.272] | 0.157 [0.131, 0.185] | 0.237 [0.213, 0.261] | 0.259 [0.251, 0.267] | 2.30 [1.35, 3.38]% | 629 | 99.2% | 0.243 |

## 2. Paired Bootstrap Contrasts (95% CI, `*` = CI excludes 0)

| Contrast | clipscore | cap2img_top5_hit | object_hit | unigram_f1 | visual_attr_f1 | relation_scene_f1 |
|---|---|---|---|---|---|---|
| `full_minus_mask_early_mid` | +0.0104 [+0.0045, +0.0162] \* | +1.22 [-0.14, +2.57] | +0.00 [+0.00, +0.00] | +0.0000 [-0.0079, +0.0077] | +0.0230 [+0.0035, +0.0428] \* | -0.0047 [-0.0259, +0.0169] |
| `full_minus_mask_late_high` | +0.0164 [+0.0075, +0.0254] \* | +2.16 [+0.41, +3.92] \* | +0.14 [-0.27, +0.68] | -0.0020 [-0.0125, +0.0083] | +0.0136 [-0.0125, +0.0396] | +0.0105 [-0.0169, +0.0386] |
| `mask_early_mid_minus_mask_late_high` | +0.0060 [-0.0028, +0.0152] | +0.95 [-0.54, +2.57] | +0.14 [-0.27, +0.68] | -0.0021 [-0.0126, +0.0087] | -0.0094 [-0.0389, +0.0197] | +0.0151 [-0.0128, +0.0435] |

## 3. Causal Sensitivity & Double-Dissociation Check

- **Caption change rate (`mask_late_high` − `mask_early_mid`)**: +10.68 pts [+8.38, +13.11] (p=0.0000)
- **Token dissimilarity `1 − Jaccard` (`mask_late_high` − `mask_early_mid`)**: +0.2449 [+0.2230, +0.2669] (p=0.0000)
- **Double-dissociation interaction** `(ΔVisualAttr[early] − ΔVisualAttr[late]) − (ΔRelScene[early] − ΔRelScene[late])`: +0.0305 [-0.0160, +0.0787] (p=0.1994, n=453)
