# Stage 6 — adapters `v2_imgpre_qwen25_7b` (sub-01)

Validation split (740 conditions never used to train the EEG models or the adapters). Loss = mean cross-entropy per caption token (lower is better). The test split is not used here.

| route | run | best step | val loss | shuffled EEG | mean vector | no EEG position | gap (shuffled − real) | samples where real < shuffled | token acc | object named (real / shuffled) | word F1 (real / shuffled) | distinct captions | stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| image | `image_clip_vitl14` | 2250 / 2465 | 1.5677 | 3.7854 | 3.2766 | 6.2179 | +2.2177 | 100.0% | 0.617 | 393 / 0 of 740 | 0.440 / 0.198 | 736 / 740 | max_epochs |
| contrastive | `contrastive_seed2023_lr2.0e-4` | 2465 / 2465 | 2.3027 | 2.5606 | 2.4328 | 6.2179 | +0.2579 | 77.8% | 0.517 | 7 / 0 of 740 | 0.241 / 0.206 | 607 / 740 | max_epochs |
| mse | `mse_seed2023_lr2.0e-4` | 2465 / 2465 | 2.1989 | 2.3471 | 2.2767 | 6.2179 | +0.1481 | 78.4% | 0.530 | 5 / 1 of 740 | 0.236 / 0.215 | 333 / 740 | max_epochs |

- **shuffled EEG**: every sample gets the EEG vector of a sample showing a different object. If the loss does not get worse, the soft prompt carries no sample-specific information.
- **mean vector**: every sample gets the same average training EEG vector.
- **no EEG position**: the frozen LLM with the instruction only (no adapter).
- **object named**: number of generated captions that contain the object name as a whole word; **word F1**: bag-of-words overlap with the reference caption. Both are quick checks on validation; stage 8 does the full evaluation on test.
