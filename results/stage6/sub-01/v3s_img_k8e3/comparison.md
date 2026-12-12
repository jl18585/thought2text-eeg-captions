# Stage 6 — adapters `v3s_img_k8e3` (sub-01)

Validation split (740 conditions never used to train the EEG models or the adapters). Loss = mean cross-entropy per caption token (lower is better). The test split is not used here.

| route | run | best step | val loss | shuffled EEG | mean vector | no EEG position | gap (shuffled − real) | samples where real < shuffled | token acc | object named (real / shuffled) | word F1 (real / shuffled) | distinct captions | stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| image | `image_clip_vitl14` | 1389 / 1389 | 1.1946 | 4.3707 | 3.5165 | 8.0879 | +3.1762 | 100.0% | 0.700 | 519 / 0 of 740 | 0.551 / 0.223 | 729 / 740 | max_epochs |

- **shuffled EEG**: every sample gets the EEG vector of a sample showing a different object. If the loss does not get worse, the soft prompt carries no sample-specific information.
- **mean vector**: every sample gets the same average training EEG vector.
- **no EEG position**: the frozen LLM with the instruction only (no adapter).
- **object named**: number of generated captions that contain the object name as a whole word; **word F1**: bag-of-words overlap with the reference caption. Both are quick checks on validation; stage 8 does the full evaluation on test.
