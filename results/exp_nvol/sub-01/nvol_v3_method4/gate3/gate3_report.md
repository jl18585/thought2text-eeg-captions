# Gate 3 — Dual-Stream Structured Visual Tokens → Frozen LLM (`nvol_v3_method4`, `sub-01`)

Zero EEG fine-tuning of adapters. CapDec spherical noise-injected picture adapters (`n_tokens=16` = 8 mid + 8 high). Stream Dropout: drop_high=0.25, drop_mid=0.15 (mean). Reference caption CLIP oracle: CLIPScore=0.2725, Cap2Img Top-5=82.57%. Evaluated strictly on 740 unseen-concept validation samples.

## 1. Controlled Multi-Group Comparison

| Group | Val NLL ↓ | Tok Acc | Object Named | Unigram F1 | CLIPScore | Cap2Img Top-5 (CSLS) | Distinct | Example |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `G3-0_upper_image` | 1.3261 | 67.7% | 327 / 740 (44.2%) | 0.509 | 0.2364 | 75.00% (79.59%) | 661 | Three pillows on the floor. |
| `G3-1_single_final` | 3.4654 | 49.2% | 3 / 740 (0.4%) | 0.257 | 0.1069 | 3.65% (4.19%) | 723 | A clear plastic canister on a wooden surface. |
| `G3-1_final_via_nvol` | 3.5317 | 48.1% | 5 / 740 (0.7%) | 0.248 | 0.1092 | 5.54% (6.35%) | 731 | A round biscuit on a white plate. |
| `G3-1_final_via_nvol_dual` | 3.4060 | 48.8% | 6 / 740 (0.8%) | 0.258 | 0.1137 | 4.73% (4.86%) | 732 | A white paper towel on a wooden surface. |
| `G3-2_single_mid` | 2.4846 | 54.0% | 3 / 740 (0.4%) | 0.264 | 0.1045 | 2.84% (3.65%) | 637 | A white plastic garbage can on the floor. |
| `G3-3_entangled_dual` | 3.2841 | 49.5% | 5 / 740 (0.7%) | 0.257 | 0.1091 | 3.92% (3.78%) | 731 | A pie plate with a slice of pie. |
| `G3-4_disentangled_dual` | 3.2756 | 49.9% | 3 / 740 (0.4%) | 0.260 | 0.1101 | 4.46% (4.46%) | 733 | A cast on a table. |
| `G3-5_swapped_control` | 3.3303 | 49.7% | 5 / 740 (0.7%) | 0.260 | 0.1083 | 4.05% (4.73%) | 734 | A white urinal on a tiled floor. |
| `G3-6_shuffled_control` | 3.9960 | 43.7% | 0 / 740 (0.0%) | 0.216 | 0.0866 | 0.54% (0.41%) | 733 | A metal shredder cuts through a stack of documents. |
| `G3-4_map_rescaled` | 3.2793 | 49.8% | 2 / 740 (0.3%) | 0.259 | 0.1124 | 4.73% (5.81%) | 726 | Two white paper towels on a table. |
| `G3-2_mid_map_rescaled` | 2.4292 | 54.4% | 5 / 740 (0.7%) | 0.270 | 0.1073 | 3.11% (3.65%) | 625 | A white paper towel on a table. |
| `G3-1_final_nvol_map_rescaled` | 3.3887 | 49.9% | 5 / 740 (0.7%) | 0.252 | 0.1107 | 4.46% (4.73%) | 719 | A white bedsheet lies flat on a surface. |
| `G3-4_recentered` | 3.1966 | 49.5% | 7 / 740 (0.9%) | 0.249 | 0.1121 | 4.86% (4.59%) | 728 | Three surgical gloves on a white surface. |
| `G3-2_mid_recentered` | 2.4643 | 53.7% | 5 / 740 (0.7%) | 0.261 | 0.1074 | 3.24% (4.32%) | 645 | Several diapers in a laundry basket. |
| `G3-1_final_nvol_recentered` | 3.3147 | 48.7% | 4 / 740 (0.5%) | 0.250 | 0.1123 | 4.86% (6.76%) | 728 | Three gauze pads on a white surface. |

## 2. Paired Bootstrap Differences (G3-4 Disentangled-Dual − Comparison, 95% CI)

| Comparison | ΔNLL (neg = better) | ΔObject Rate | ΔUnigram F1 | ΔCLIPScore | ΔCap2Img Top-5 |
|---|---|---|---|---|---|
| `G3-4_vs_G3-1_single_final` | -0.1848 [-0.2556, -0.1142] | +0.00 pts [-0.68, +0.68] | +0.0029 [-0.0080, +0.0138] | +0.0032 [-0.0007, +0.0070] | +0.81 pts [-1.22, +2.70] |
| `G3-4_vs_G3-1_final_via_nvol` | -0.2618 [-0.3203, -0.2022] | -0.27 pts [-0.95, +0.41] | +0.0121 [+0.0021, +0.0223] | +0.0009 [-0.0027, +0.0044] | -1.08 pts [-2.98, +0.81] |
| `G3-4_vs_G3-1_final_via_nvol_dual` | -0.1275 [-0.1819, -0.0712] | -0.41 pts [-1.08, +0.27] | +0.0017 [-0.0091, +0.0120] | -0.0035 [-0.0072, +0.0000] | -0.27 pts [-2.03, +1.62] |
| `G3-4_vs_G3-2_single_mid` | +0.8047 [+0.7518, +0.8566] | +0.00 pts [-0.54, +0.54] | -0.0046 [-0.0155, +0.0068] | +0.0056 [+0.0021, +0.0090] | +1.62 pts [-0.14, +3.38] |
| `G3-4_vs_G3-3_entangled_dual` | -0.0084 [-0.0598, +0.0437] | -0.27 pts [-1.08, +0.41] | +0.0027 [-0.0085, +0.0134] | +0.0010 [-0.0026, +0.0045] | +0.54 pts [-1.22, +2.16] |
| `G3-4_vs_G3-5_swapped_control` | -0.0555 [-0.1070, -0.0038] | -0.27 pts [-1.08, +0.41] | +0.0001 [-0.0106, +0.0108] | +0.0019 [-0.0018, +0.0054] | +0.41 pts [-1.62, +2.30] |
| `G3-4_vs_G3-6_shuffled_control` | -0.7374 [-0.8219, -0.6555] | +0.41 pts [+0.00, +0.95] | +0.0434 [+0.0309, +0.0560] | +0.0235 [+0.0194, +0.0276] | +3.92 pts [+2.43, +5.54] |
| `G3-4_vs_G3-4_map_rescaled` | -0.0042 [-0.0600, +0.0512] | +0.14 pts [-0.41, +0.68] | +0.0011 [-0.0096, +0.0117] | -0.0022 [-0.0058, +0.0013] | -0.27 pts [-2.30, +1.76] |
| `G3-4_vs_G3-4_recentered` | +0.0687 [+0.0111, +0.1277] | -0.54 pts [-1.35, +0.27] | +0.0106 [-0.0007, +0.0216] | -0.0020 [-0.0059, +0.0018] | -0.41 pts [-2.43, +1.62] |
