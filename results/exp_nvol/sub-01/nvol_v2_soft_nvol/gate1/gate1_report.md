# Gate 1 — Temporal-Hierarchical Neural Visibility Matrix (`nvol_v2_soft_nvol`, `sub-01`)

Unseen-concept validation split (`concept`, N=740). Test split NOT touched. Dynamic raw 4-trial subset averaging: `True`.

## 1. Window × Visual Layer Retrieval Matrix (740-way unseen concepts)

| Window | Target | Dim | Best Ep | Val Top-1 | Val Top-5 | Val MRR | CSLS Top-1 | CSLS Top-5 | Gini (Raw → CSLS) | TrSub Top-5 | Gate (E / L) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `early` | `l10` | 1024 | 30 | 16.89% | 42.84% | 0.2932 | 22.03% | 49.05% | 0.541 → 0.330 | 71.49% | 0.90 / 0.44 |
| `early` | `l14` | 1024 | 27 | 15.14% | 37.16% | 0.2647 | 17.97% | 43.11% | 0.529 → 0.326 | 68.65% | 0.90 / 0.44 |
| `early` | `final_768` | 768 | 22 | 6.08% | 17.84% | 0.1326 | 6.89% | 20.00% | 0.605 → 0.366 | 55.27% | 0.90 / 0.44 |
| `late` | `l10` | 1024 | 24 | 17.03% | 39.59% | 0.2901 | 21.35% | 46.22% | 0.547 → 0.327 | 68.24% | 0.45 / 0.90 |
| `late` | `l14` | 1024 | 28 | 15.41% | 39.32% | 0.2703 | 18.51% | 43.11% | 0.540 → 0.330 | 68.24% | 0.46 / 0.90 |
| `late` | `final_768` | 768 | 24 | 4.46% | 17.57% | 0.1208 | 5.68% | 18.92% | 0.597 → 0.359 | 56.08% | 0.46 / 0.90 |
| `full` | `l10` | 1024 | 27 | 17.43% | 41.08% | 0.2974 | 21.49% | 48.78% | 0.540 → 0.324 | 70.41% | full |
| `full` | `l14` | 1024 | 28 | 15.54% | 37.70% | 0.2723 | 18.78% | 44.05% | 0.535 → 0.322 | 70.81% | full |
| `full` | `final_768` | 768 | 25 | 5.68% | 19.19% | 0.1331 | 6.35% | 19.32% | 0.603 → 0.366 | 58.38% | full |

## 2. H1 Statistical Diagnostics (Paired Bootstrap 95% CI)

- **NVOL Check** (`full/l10` vs `full/final_768`): ΔTop-5 = +21.89 pts [+17.97, +25.81], ΔMRR = +0.1643 [+0.1373, +0.1917] → **PASS**

| Target | ΔMRR (Early − Late) | 95% CI | Preferred Window |
|---|---:|---|---|
| `l10` | +0.0031 | [-0.0109, +0.0173] | Early |
| `l14` | -0.0055 | [-0.0198, +0.0085] | Late |
| `final_768` | +0.0118 | [+0.0011, +0.0229] | Early |

- **Double-Dissociation Crossover** `(Early−Late)[l10] − (Early−Late)[final_768]` = -0.0086 [-0.0263, +0.0088] → **WEAK/FAIL**
- **Hard-Window Pivot Check** (`Early − Full` Top-5 on `l10`): +1.76 pts (recommend soft temporal gating: `False`)
