# Stage 7 — captions generated from test picture vectors (no EEG), `v3s_img_k16` (sub-01)

One caption per test condition and route (greedy decoding). This table only describes the generated text; it is not the evaluation — stage 8 compares the captions with the pictures and the references.

| route | run | captions | ended by end token | distinct | mean words | object named (real / shuffled vector) | identical to shuffled-vector caption | same as mean-vector caption | most common caption |
|---|---|---|---|---|---|---|---|---|---|
| image | `image_clip_vitl14` | 200 | 200 | 199 | 6.9 | 84 / 0 of 200 | 0 | 0 | “A white shirt hanging on a hanger.” × 2 |

- **object named**: the caption contains the object name of the picture as a whole word (plural tolerant; synonyms do not count). A quick count from the dataset labels, not the stage-8 evaluation.
- **shuffled vector**: every condition gets the picture vector of another test condition.
- **mean-vector caption**: what the route writes for the average training picture vector: image: “A wooden saxophone on a wooden table.”.
