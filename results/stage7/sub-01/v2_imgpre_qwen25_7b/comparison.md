# Stage 7 — captions generated from test EEG, `v2_imgpre_qwen25_7b` (sub-01)

One caption per test condition and route (greedy decoding). This table only describes the generated text; it is not the evaluation — stage 8 compares the captions with the pictures and the references.

| route | run | captions | ended by end token | distinct | mean words | object named (real / shuffled EEG) | identical to shuffled-EEG caption | same as mean-vector caption | most common caption |
|---|---|---|---|---|---|---|---|---|---|
| contrastive | `contrastive_seed2023_lr2.0e-4` | 200 | 200 | 180 | 10.9 | 2 / 0 of 200 | 1 | 0 | “Several colorful candies in a glass jar.” × 7 |
| mse | `mse_seed2023_lr2.0e-4` | 200 | 200 | 92 | 10.7 | 0 / 0 of 200 | 4 | 5 | “An elegant white handbag with a gold chain strap.” × 20 |

- **object named**: the caption contains the object name of the picture as a whole word (plural tolerant; synonyms do not count). A quick count from the dataset labels, not the stage-8 evaluation.
- **shuffled EEG**: every condition gets the EEG vector of another test condition.
- **mean-vector caption**: what the route writes for the average training EEG vector: contrastive: “Several colorful balloons float in the sky.”; mse: “An elegant black and white checkered tablecloth adorns a dining table.”.

**Upper bound (not an EEG result)**: the image-taught adapter `image_clip_vitl14` given the CLIP vector of each test picture instead of an EEG vector names the object in 78 of 200 captions (200 distinct captions).
