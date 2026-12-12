# Gate 3 — Dual-Stream Structured Visual Tokens → Frozen LLM (`nvol_v2_soft_nvol`, `sub-01`)

Zero EEG fine-tuning of adapters. CapDec spherical noise-injected picture adapters (`n_tokens=16` = 8 mid + 8 high). Evaluated strictly on 740 unseen-concept validation samples.

## 1. Controlled 7-Group Comparison

| Group | Val NLL ↓ | Tok Acc | Object Named | Unigram F1 | ROUGE-1 | Distinct | Example |
|---|---:|---:|---:|---:|---:|---:|---|
| `G3-0_upper_image` | 1.3754 | 66.9% | 339 / 740 (45.8%) | 0.501 | — | 650 | Three lavender pillows on a wooden table. |
| `G3-1_single_final` | 3.4374 | 50.0% | 4 / 740 (0.5%) | 0.268 | — | 722 | A clear plastic lid on a table. |
| `G3-1_final_via_nvol` | 3.5952 | 47.6% | 4 / 740 (0.5%) | 0.255 | — | 733 | A spoon rests on a white cup. |
| `G3-1_final_via_nvol_dual` | 3.4624 | 48.4% | 5 / 740 (0.7%) | 0.256 | — | 726 | A clean aluminum foil rests on a white surface. |
| `G3-2_single_mid` | 2.6121 | 53.4% | 3 / 740 (0.4%) | 0.268 | — | 697 | A roll of toilet paper on a surface. |
| `G3-3_entangled_dual` | 3.4947 | 46.3% | 4 / 740 (0.5%) | 0.251 | — | 732 | A ceramic mold on a surface. |
| `G3-4_disentangled_dual` | 3.4869 | 46.5% | 5 / 740 (0.7%) | 0.257 | — | 736 | A white bandage on a blue surface. |
| `G3-5_swapped_control` | 3.5162 | 46.8% | 3 / 740 (0.4%) | 0.261 | — | 736 | A white hospital bed with a metal frame. |
| `G3-6_shuffled_control` | 4.1461 | 41.1% | 0 / 740 (0.0%) | 0.221 | — | 736 | A metal grater sits on a countertop. |
| `G3-4_map_rescaled` | 3.4068 | 47.9% | 4 / 740 (0.5%) | 0.258 | — | 711 | Two white paper towels on a surface. |
| `G3-2_mid_map_rescaled` | 2.5273 | 53.8% | 8 / 740 (1.1%) | 0.275 | — | 673 | A roll of toilet paper on a surface. |

## 2. Paired Bootstrap Differences (G3-4 Disentangled-Dual − Comparison, 95% CI)

| Comparison | ΔNLL (neg = better) | ΔObject Rate | ΔUnigram F1 |
|---|---|---|---|
| `G3-4_vs_G3-1_single_final` | +0.0654 [-0.0058, +0.1358] | +0.14 pts [-0.68, +0.95] | -0.0104 [-0.0221, +0.0009] |
| `G3-4_vs_G3-1_final_via_nvol` | -0.1074 [-0.1697, -0.0455] | +0.14 pts [-0.68, +0.95] | +0.0019 [-0.0087, +0.0128] |
| `G3-4_vs_G3-1_final_via_nvol_dual` | +0.0340 [-0.0249, +0.0951] | +0.00 pts [-0.68, +0.68] | +0.0017 [-0.0094, +0.0129] |
| `G3-4_vs_G3-2_single_mid` | +0.8891 [+0.8327, +0.9463] | +0.27 pts [-0.27, +0.81] | -0.0112 [-0.0216, -0.0006] |
| `G3-4_vs_G3-3_entangled_dual` | -0.0093 [-0.0645, +0.0485] | +0.14 pts [-0.54, +0.81] | +0.0065 [-0.0032, +0.0165] |
| `G3-4_vs_G3-5_swapped_control` | -0.0305 [-0.0850, +0.0247] | +0.27 pts [-0.54, +1.08] | -0.0035 [-0.0137, +0.0070] |
| `G3-4_vs_G3-6_shuffled_control` | -0.6805 [-0.7630, -0.5981] | +0.68 pts [+0.14, +1.35] | +0.0366 [+0.0249, +0.0482] |
| `G3-4_vs_G3-4_map_rescaled` | +0.0861 [+0.0265, +0.1469] | +0.14 pts [-0.54, +0.81] | -0.0011 [-0.0120, +0.0100] |
