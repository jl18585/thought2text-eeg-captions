# Gate 3 — Dual-Stream Structured Visual Tokens → Frozen LLM (`nvol_v1_fix`, `sub-01`)

Zero EEG fine-tuning of adapters. CapDec spherical noise-injected picture adapters (`n_tokens=16` = 8 mid + 8 high). Evaluated strictly on 740 unseen-concept validation samples.

## 1. Controlled 7-Group Comparison

| Group | Val NLL ↓ | Tok Acc | Object Named | Unigram F1 | ROUGE-1 | Distinct | Example |
|---|---:|---:|---:|---:|---:|---:|---|
| `G3-0_upper_image` | 1.3593 | 67.1% | 306 / 740 (41.4%) | 0.483 | — | 657 | Two plush cushions on a bed. |
| `G3-1_single_final` | 3.5064 | 49.5% | 5 / 740 (0.7%) | 0.265 | — | 729 | A hamster in a blue cup. |
| `G3-2_single_mid` | 2.4442 | 54.9% | 5 / 740 (0.7%) | 0.274 | — | 654 | A white paper towel on a surface. |
| `G3-3_entangled_dual` | 3.5030 | 48.2% | 1 / 740 (0.1%) | 0.255 | — | 731 | A blue hamster in a cage. |
| `G3-4_disentangled_dual` | 3.5972 | 47.6% | 3 / 740 (0.4%) | 0.259 | — | 731 | A brass plaque hangs on a wall. |
| `G3-5_swapped_control` | 3.6414 | 48.3% | 1 / 740 (0.1%) | 0.254 | — | 729 | A file box on a table. |
| `G3-6_shuffled_control` | 4.0717 | 43.8% | 0 / 740 (0.0%) | 0.234 | — | 731 | A wooden bucket on the ground. |
| `G3-4_map_rescaled` | 3.3291 | 49.2% | 4 / 740 (0.5%) | 0.260 | — | 695 | Four pieces of terry cloth on a white surface. |
| `G3-2_mid_map_rescaled` | 2.4088 | 55.0% | 3 / 740 (0.4%) | 0.279 | — | 626 | A white pillow on a bed. |

## 2. Paired Bootstrap Differences (G3-4 Disentangled-Dual − Comparison, 95% CI)

| Comparison | ΔNLL (neg = better) | ΔObject Rate | ΔUnigram F1 |
|---|---|---|---|
| `G3-4_vs_G3-1_single_final` | +0.1021 [+0.0324, +0.1715] | -0.27 pts [-1.08, +0.41] | -0.0059 [-0.0169, +0.0052] |
| `G3-4_vs_G3-2_single_mid` | +1.1781 [+1.1144, +1.2408] | -0.27 pts [-0.95, +0.41] | -0.0150 [-0.0266, -0.0037] |
| `G3-4_vs_G3-3_entangled_dual` | +0.1017 [+0.0373, +0.1664] | +0.27 pts [-0.27, +0.81] | +0.0043 [-0.0069, +0.0154] |
| `G3-4_vs_G3-5_swapped_control` | -0.0400 [-0.1062, +0.0278] | +0.27 pts [-0.27, +0.81] | +0.0051 [-0.0058, +0.0157] |
| `G3-4_vs_G3-6_shuffled_control` | -0.4860 [-0.5664, -0.4092] | +0.41 pts [+0.00, +0.95] | +0.0258 [+0.0145, +0.0372] |
| `G3-4_vs_G3-4_map_rescaled` | +0.2738 [+0.2145, +0.3321] | -0.14 pts [-0.81, +0.54] | -0.0003 [-0.0106, +0.0104] |
