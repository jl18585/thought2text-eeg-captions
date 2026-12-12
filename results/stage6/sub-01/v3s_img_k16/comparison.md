# Stage 6 — adapters `v3s_img_k16` (sub-01)

Validation split (740 conditions never used to train the EEG models or the adapters). Loss = mean cross-entropy per caption token (lower is better). The test split is not used here.

| route | run | best step | val loss | shuffled EEG | mean vector | no EEG position | gap (shuffled − real) | samples where real < shuffled | token acc | object named (real / shuffled) | word F1 (real / shuffled) | distinct captions | stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| image | `image_clip_vitl14` | 1250 / 2250 | 1.1706 | 4.6045 | 3.5891 | 8.0879 | +3.4339 | 100.0% | 0.706 | 527 / 2 of 740 | 0.552 / 0.223 | 730 / 740 | early_stop |

- **shuffled EEG**: every sample gets the EEG vector of a sample showing a different object. If the loss does not get worse, the soft prompt carries no sample-specific information.
- **mean vector**: every sample gets the same average training EEG vector.
- **no EEG position**: the frozen LLM with the instruction only (no adapter).
- **object named**: number of generated captions that contain the object name as a whole word; **word F1**: bag-of-words overlap with the reference caption. Both are quick checks on validation; stage 8 does the full evaluation on test.
