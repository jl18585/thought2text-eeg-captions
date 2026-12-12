# Stage 7 — captions generated from test EEG, `v1_qwen25_7b` (sub-01)

One caption per test condition and route (greedy decoding). This table only describes the generated text; it is not the evaluation — stage 8 compares the captions with the pictures and the references.

| route | run | captions | ended by end token | distinct | mean words | object named (real / shuffled EEG) | identical to shuffled-EEG caption | same as mean-vector caption | most common caption |
|---|---|---|---|---|---|---|---|---|---|
| contrastive | `contrastive_seed2023_lr2.0e-4` | 200 | 200 | 176 | 11.6 | 1 / 0 of 200 | 0 | 0 | “Several colorful candies in a bowl.” × 3 |
| mse | `mse_seed2023_lr2.0e-4` | 200 | 200 | 68 | 11.5 | 0 / 0 of 200 | 7 | 9 | “An elegant black pen with a gold cap rests on a white surface.” × 24 |

- **object named**: the caption contains the object name of the picture as a whole word (plural tolerant; synonyms do not count). A quick count from the dataset labels, not the stage-8 evaluation.
- **shuffled EEG**: every condition gets the EEG vector of another test condition.
- **mean-vector caption**: what the route writes for the average training EEG vector: contrastive: “A large, red fire hydrant stands tall in a green landscape.”; mse: “An elegant black and white checkered tablecloth adorns a dining table.”.
