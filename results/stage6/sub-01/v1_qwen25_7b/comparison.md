# Stage 6 — adapters `v1_qwen25_7b` (sub-01)

Validation split (740 conditions never used to train the EEG models or the adapters). Loss = mean cross-entropy per caption token (lower is better). The test split is not used here.

| route | run | best step | val loss | shuffled EEG | mean vector | no EEG position | gap (shuffled − real) | samples where real < shuffled | token acc | object named (real / shuffled) | word F1 (real / shuffled) | distinct captions | stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| contrastive | `contrastive_seed2023_lr2.0e-4` | 2465 / 2465 | 2.3227 | 2.5333 | 2.4028 | 6.2179 | +0.2106 | 74.6% | 0.514 | 5 / 0 of 740 | 0.233 / 0.206 | 584 / 740 | max_epochs |
| mse | `mse_seed2023_lr2.0e-4` | 2465 / 2465 | 2.2264 | 2.3461 | 2.2931 | 6.2179 | +0.1197 | 74.9% | 0.525 | 1 / 1 of 740 | 0.241 / 0.221 | 215 / 740 | max_epochs |

- **shuffled EEG**: every sample gets the EEG vector of a sample showing a different object. If the loss does not get worse, the soft prompt carries no sample-specific information.
- **mean vector**: every sample gets the same average training EEG vector.
- **no EEG position**: the frozen LLM with the instruction only (no adapter).
- **object named**: number of generated captions that contain the object name as a whole word; **word F1**: bag-of-words overlap with the reference caption. Both are quick checks on validation; stage 8 does the full evaluation on test.
