# GPU budget from the smoke run `b2t_gpusmoke`

## Measured

| smoke experiment | label in prompt | soft tokens | s / optimizer step | s / evaluation | captions / s | peak GPU memory (train / generate) |
|---|---|---|---|---|---|---|
| b2t_gpusmoke_k1/all_final | True | 1 | 0.287 | 10.71 | 44.3 | 22.08 / 22.08 GB |
| b2t_gpusmoke_k1/img_final | False | 1 | 0.254 | 7.4 | 53.32 | 21.45 / 21.45 GB |
| b2t_gpusmoke_k1/img_final_label | True | 1 | 0.284 | 10.57 | 45.84 | 22.06 / 22.06 GB |
| b2t_gpusmoke_k16/img_final | False | 16 | 0.452 | 9.73 | 64.67 | 24.36 / 24.36 GB |
| b2t_gpusmoke_k16/img_final_label | True | 16 | 0.454 | 13.57 | 60.59 | 24.98 / 24.98 GB |

## Decoding on validation data (no test data read)

| smoke experiment | input | validation captions ended by the end token / at the length limit | generated tokens (min / mean / max) | cached vs uncached decoding: identical captions | prompt lengths in that check (tokens, min-max) |
|---|---|---|---|---|---|
| b2t_gpusmoke_k1/all_final | eeg | 115 / 85 | 9 / 20.61 / 24 | 6 of 8 | 28-29 |
| b2t_gpusmoke_k1/img_final | image | 198 / 2 | 7 / 10.95 / 24 | 6 of 8 | 26-26 |
| b2t_gpusmoke_k1/img_final_label | image | 140 / 60 | 8 / 19.06 / 24 | 6 of 8 | 27-29 |
| b2t_gpusmoke_k16/img_final | image | 200 / 0 | 7 / 11.58 / 15 | 6 of 8 | 26-26 |
| b2t_gpusmoke_k16/img_final_label | image | 200 / 0 | 6 / 9.62 / 17 | 7 of 8 | 27-29 |

## Extrapolated to the protocol's jobs

Training time = steps x (s/step) + evaluations x (s/evaluation), at the maximum number of epochs (early stopping can only shorten it). Generation = captions / (captions per second). Model loading and the evaluation stage are not included.

| group / experiment | trains | training (min, upper bound) | validation captions (min) | test captions (min) | depends on |
|---|---|---|---|---|---|
| k1 / img_final_label | yes | 14 | 0.2 | 0.2 | align_final_contrastive |
| k1 / all_final | yes | 14 | 0.2 | 0.7 | img_final_label |
| k1 / all_final_nostage2 | yes | 14 | 0.2 | 0.7 | align_final_contrastive |
| k1 / img_final | yes | 12 | 0.1 | 0.2 | align_final_contrastive |
| k1 / eeg_final | yes | 12 | 0.1 | 0.3 | img_final |
| k1 / eeg_final_nostage2 | yes | 12 | 0.1 | 0.3 | align_final_contrastive |
| k1 / img_final_label_t2tloss | yes | 14 | 0.2 | 0.2 | align_final_contrastive |
| k1 / all_final_t2tloss | yes | 14 | 0.2 | 0.7 | img_final_label_t2tloss |
| k16 / img_final_label | yes | 21 | 0.1 | 0.2 | align_final_contrastive |
| k16 / all_final | yes | 21 | 0.1 | 0.5 | img_final_label |
| k16 / all_final_nostage2 | yes | 21 | 0.1 | 0.5 | align_final_contrastive |
| k16 / img_final | yes | 20 | 0.1 | 0.2 | align_final_contrastive |
| k16 / eeg_final | yes | 20 | 0.1 | 0.2 | img_final |
| k16 / eeg_final_nostage2 | yes | 20 | 0.1 | 0.2 | align_final_contrastive |
| k16 / img_mid | yes | 20 | 0.1 | 0.2 | align_l10_contrastive, align_l14_contrastive |
| k16 / eeg_mid | yes | 20 | 0.1 | 0.2 | img_mid |
| k16 / all_final_labelmid | no | 0 | 0.1 | 0.5 | all_final, align_l10_contrastive, align_l14_contrastive |
| k16 / frozen_direct | no | 0 | 0.1 | 0.2 | img_final |
| k16 / frozen_recenter | no | 0 | 0.1 | 0.2 | img_final |
| k16 / img_final_noise | yes | 20 | 0.1 | 0.2 | align_final_contrastive |
| k16 / frozen_noise_direct | no | 0 | 0.1 | 0.2 | img_final_noise |
| k16 / frozen_noise_recenter | no | 0 | 0.1 | 0.2 | img_final_noise |

Sum over all caption experiments: about 4.9 GPU hours (extrapolated; excludes model loading, alignment training and evaluation).
