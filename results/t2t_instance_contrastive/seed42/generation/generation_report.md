# Paired generation report, validation split: R0 and R1 (2026-12-01 09:48:27)

1994 trials, 333 target pictures. trials of a target picture averaged first; 10000 resamples of target pictures (seed 2023), shared by both arms; intervals describe validation-picture sampling for this training seed only.

## Instance specificity: target RGB against a same-class foil (chance 50%)

| | R0 | R1 | R1-R0 (pp) |
|---|---:|---:|---:|
| own predicted class as prompt | 50.7 [47.1, 54.4] | 49.7 [46.0, 53.5] | -1.0 [-3.1, +1.1] |
| fixed prompt (R0's prediction), own EEG | 50.7 [47.1, 54.4] | 50.9 [47.2, 54.6] | +0.2 [-1.7, +2.1] |
| fixed prompt, swapped EEG | 50.5 [47.0, 54.0] | 49.2 [45.8, 52.8] | -1.2 [-3.0, +0.5] |
| own EEG - swapped EEG (pp) | +0.2 [-1.9, +2.4] | +1.7 [-0.6, +3.9] | +1.4 [-1.2, +4.0] |

## General description quality (not picture-specific)

| | R0 | R1 | R1-R0 |
|---|---:|---:|---:|
| bertscore_f1_standard | 90.7 [90.6, 90.9] | 90.7 [90.5, 90.9] | -0.0 [-0.1, +0.1] |
| bleu1_standard | 28.0 [26.9, 29.2] | 28.1 [27.0, 29.2] | +0.0 [-0.6, +0.6] |
| bleu4_standard | 7.3 [6.6, 8.1] | 7.3 [6.7, 8.0] | -0.0 [-0.5, +0.4] |
| cross_class_choice_matched | 76.9 [74.4, 79.2] | 76.7 [74.3, 79.0] | -0.2 [-1.4, +1.0] |
| cross_class_choice_standard | 76.9 [74.4, 79.2] | 76.8 [74.5, 79.2] | -0.1 [-1.7, +1.6] |
| cross_class_choice_swapped | 76.1 [73.7, 78.6] | 76.7 [74.3, 79.1] | +0.6 [-0.5, +1.7] |
| meteor_standard | 28.5 [27.2, 29.8] | 28.8 [27.5, 30.1] | +0.3 [-0.3, +0.9] |
| own_label_right | 54.8 [52.2, 57.4] | 54.4 [51.9, 56.8] | -0.4 [-2.1, +1.4] |
| prompt_leak_standard | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | +0.0 [+0.0, +0.0] |
| refuse_standard | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | +0.0 [+0.0, +0.0] |
| rougeL_standard | 32.3 [31.1, 33.5] | 32.3 [31.1, 33.4] | -0.0 [-0.6, +0.5] |
| true_class_named_matched | 41.5 [38.3, 44.8] | 41.9 [38.7, 45.2] | +0.4 [-0.4, +1.2] |
| true_class_named_standard | 41.5 [38.3, 44.8] | 41.7 [38.6, 44.8] | +0.2 [-1.7, +1.9] |
| true_class_named_swapped | 42.1 [39.0, 45.4] | 42.2 [39.2, 45.4] | +0.1 [-0.8, +0.9] |
| words_standard | 11.1 [11.0, 11.3] | 11.3 [11.1, 11.5] | +0.2 [+0.0, +0.3] |

## Caption statistics

| arm | matched = swapped text % | distinct standard captions | same standard caption as the other arm % |
|---|---:|---:|---:|
| R0 | 8.6 | 1098 | 24.8 |
| R1 | 8.5 | 1099 | 24.8 |

Human review sheet: 200 rows, 100 pictures, **not scored**.
