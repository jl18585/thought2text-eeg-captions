# Picture-vector adapters, tags `v3s_img_*` (sub-01)

The adapter reads the CLIP vector of the picture (no EEG) and writes k soft-prompt vectors for the frozen LLM. Reference captions: `qwen25vl7b_simple`. **Unseen concepts** = 100 training concepts kept out of adapter training (954 pictures for the loss, 200 of them for generated captions); the test split is not used here.

| tag | k | trainable parameters | epochs | best step / steps | val loss | val: object named (seen concepts) | unseen concepts: loss | unseen concepts: object named | with shuffled vectors |
|---|---|---|---|---|---|---|---|---|---|
| `v3s_img_k1` | 1 | 2,756,096 | 5 | 1750 / 2315 | 1.388 | 56.2% | 1.586 | 62 / 200 (31.0%) | 0 / 200 |
| `v3s_img_k4` | 4 | 11,024,384 | 5 | 1750 / 2315 | 1.274 | 67.7% | 1.589 | 79 / 200 (39.5%) | 0 / 200 |
| `v3s_img_k8e3` | 8 | 22,048,768 | 3 | 1389 / 1389 | 1.195 | 71.5% | 1.488 | 90 / 200 (45.0%) | 0 / 200 |
| `v3s_img_k8` | 8 | 22,048,768 | 5 | 1250 / 2250 | 1.210 | 70.7% | 1.499 | 95 / 200 (47.5%) | 0 / 200 |
| `v3s_img_k16` | 16 | 44,097,536 | 5 | 1250 / 2250 | 1.171 | 72.8% | 1.453 | 88 / 200 (44.0%) | 0 / 200 |
| `v3s_img_k32` | 32 | 88,195,072 | 5 | 1250 / 2250 | 1.142 | 71.9% | 1.447 | 88 / 200 (44.0%) | 0 / 200 |

- **val loss**: cross-entropy per caption token on the 740 validation pictures (new pictures, mostly of concepts seen in training); the checkpoint of each run is the one with the lowest val loss.
- **object named**: the generated caption contains the object name as a whole word (plural tolerant; synonyms do not count).
- With 200 captions, a difference of about 14 captions (7 percentage points) between two settings is within the 95% sampling range; the unseen-concept loss uses all pictures of the held-out concepts and is the steadier number.
