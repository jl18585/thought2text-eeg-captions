# Gate 3 — Dual-Stream Structured Visual Tokens → Frozen LLM (`nvol_v1`, `sub-01`)

Zero EEG fine-tuning of adapters. CapDec spherical noise-injected picture adapters (`n_tokens=16` = 8 mid + 8 high). Evaluated strictly on 740 unseen-concept validation samples.

## 1. Controlled 7-Group Comparison

| Group | Val NLL ↓ | Tok Acc | Object Named | Unigram F1 | ROUGE-1 | Distinct | Example |
|---|---:|---:|---:|---:|---:|---:|---|
| `G3-0_upper_image` | 1.3593 | 67.1% | 306 / 740 (41.4%) | 0.483 | — | 657 | Two plush cushions on a bed. |
| `G3-1_single_final` | 3.2606 | 50.8% | 2 / 740 (0.3%) | 0.268 | — | 707 | A white envelope on a carpet. |
| `G3-2_single_mid` | 2.5309 | 53.9% | 3 / 740 (0.4%) | 0.256 | — | 635 | A white plastic container on a surface. |
| `G3-3_entangled_dual` | 3.2873 | 50.1% | 2 / 740 (0.3%) | 0.260 | — | 713 | A white plastic hairdryer on a wooden floor. |
| `G3-4_disentangled_dual` | 3.3538 | 49.4% | 5 / 740 (0.7%) | 0.264 | — | 700 | A roll of white terry cloth on a wooden surface. |
| `G3-5_swapped_control` | 3.4542 | 49.1% | 3 / 740 (0.4%) | 0.269 | — | 688 | A roll of white paper hangs on the wall. |
| `G3-6_shuffled_control` | 3.9994 | 44.6% | 1 / 740 (0.1%) | 0.228 | — | 700 | A black thermometer rests on a wooden surface. |

## 2. Paired Bootstrap Differences (G3-4 Disentangled-Dual − Comparison, 95% CI)

| Comparison | ΔNLL (neg = better) | ΔObject Rate | ΔUnigram F1 |
|---|---|---|---|
| `G3-4_vs_G3-1_single_final` | +0.1083 [+0.0521, +0.1665] | +0.41 pts [-0.27, +1.08] | -0.0041 [-0.0142, +0.0064] |
| `G3-4_vs_G3-2_single_mid` | +0.8358 [+0.7790, +0.8943] | +0.27 pts [-0.41, +1.08] | +0.0078 [-0.0030, +0.0184] |
| `G3-4_vs_G3-3_entangled_dual` | +0.0716 [+0.0223, +0.1216] | +0.41 pts [-0.14, +1.08] | +0.0041 [-0.0057, +0.0139] |
| `G3-4_vs_G3-5_swapped_control` | -0.1045 [-0.1642, -0.0412] | +0.27 pts [-0.54, +1.08] | -0.0057 [-0.0168, +0.0048] |
| `G3-4_vs_G3-6_shuffled_control` | -0.6634 [-0.7453, -0.5809] | +0.54 pts [+0.00, +1.22] | +0.0353 [+0.0239, +0.0464] |
