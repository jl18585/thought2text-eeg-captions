# Token-KD groups, seed 42: val-split paired RGB scoring

1994 validation trials, 333 target pictures, 40 classes, 6 subjects. Scorer: `openai/clip-vit-large-patch14` (commit `32bd64288804d66eefd0ccbe215aa642df71cc41`), raw RGB pictures. Score per caption: 1 if the target picture beats a different picture of the same class, 0.5 on a tie, 0 otherwise; chance is 50.

Intervals: 95% percentile intervals from 10,000 resamples of target pictures (trials of a picture averaged first; the same resampled pictures for every group). They describe validation-picture sampling for training seed 42 only, not seed-to-seed variation.

## Main metric: adapted system (Stage 3), own predicted class in the prompt

| group | score, % | own class prediction right on these trials, % |
|---|---:|---:|
| A | 50.5 [46.7, 54.2] | 55.5 |
| B | 49.0 [45.3, 52.6] | 56.0 |
| C | 51.1 [47.3, 55.0] | 54.3 |
| D | 48.1 [44.5, 51.8] | 55.5 |
| E | 50.4 [46.8, 54.0] | 57.5 |

| contrast | difference, percentage points |
|---|---:|
| D − A | -2.3 [-4.8, +0.1] |
| D − B | -0.9 [-3.4, +1.7] |
| D − E | -2.3 [-4.8, +0.2] |
| C − A | +0.7 [-1.6, +3.0] |
| E − A | -0.1 [-2.5, +2.4] |

## Mechanism control: group A's predicted class in every prompt (right on 55.5% of trials)

`own EEG` and `swapped EEG` use the same prompt, target picture and foil; the swapped EEG comes from another picture of the same true class seen by the same subject.

### before adaptation (Stage 2 projector read directly)

| group | own EEG, % | swapped EEG, % | drop (own − swapped), pp | drop minus A's drop, pp | own EEG minus A, pp |
|---|---:|---:|---:|---:|---:|
| A | 49.3 [45.8, 52.8] | 50.2 [46.6, 53.8] | -0.9 [-3.1, +1.3] | — | — |
| B | 51.3 [47.7, 55.0] | 51.8 [48.2, 55.6] | -0.5 [-2.5, +1.4] | +0.4 [-2.5, +3.4] | +2.0 [-0.7, +4.7] |
| C | 49.0 [45.3, 52.8] | 50.2 [46.5, 54.1] | -1.2 [-2.9, +0.5] | -0.3 [-3.0, +2.5] | -0.3 [-3.1, +2.5] |
| D | 50.0 [46.2, 53.7] | 50.3 [46.6, 54.0] | -0.4 [-2.4, +1.8] | +0.6 [-2.4, +3.6] | +0.7 [-1.9, +3.3] |
| E | 49.6 [45.9, 53.2] | 48.9 [45.4, 52.5] | +0.6 [-1.5, +2.8] | +1.6 [-1.4, +4.5] | +0.3 [-2.5, +3.0] |

Trials whose swapped EEG does not come from the foil picture itself (1721 of 1994; in the other 273 the donor picture is the foil):

| group | own EEG, % | swapped EEG, % | drop, pp | drop minus A's drop, pp | swapped EEG when the donor is the foil, % |
|---|---:|---:|---:|---:|---:|
| A | 49.6 [46.0, 53.2] | 49.6 [46.0, 53.3] | +0.0 [-2.3, +2.4] | — | 54.8 [48.4, 61.3] |
| B | 51.1 [47.4, 54.8] | 50.7 [47.0, 54.5] | +0.4 [-1.7, +2.5] | +0.4 [-2.7, +3.5] | 60.0 [53.7, 66.7] |
| C | 49.0 [45.3, 52.9] | 49.9 [46.1, 53.8] | -0.9 [-2.7, +1.0] | -0.9 [-3.9, +2.1] | 55.3 [48.8, 61.8] |
| D | 49.6 [45.8, 53.4] | 49.9 [46.2, 53.7] | -0.3 [-2.5, +1.9] | -0.4 [-3.5, +2.8] | 56.3 [49.9, 62.8] |
| E | 48.7 [45.0, 52.3] | 48.3 [44.7, 51.9] | +0.4 [-1.8, +2.7] | +0.4 [-2.8, +3.6] | 54.5 [48.0, 61.0] |

### after adaptation (Stage 3)

| group | own EEG, % | swapped EEG, % | drop (own − swapped), pp | drop minus A's drop, pp | own EEG minus A, pp |
|---|---:|---:|---:|---:|---:|
| A | 50.5 [46.7, 54.2] | 50.9 [47.3, 54.6] | -0.5 [-2.4, +1.5] | — | — |
| B | 50.8 [47.2, 54.4] | 49.8 [46.3, 53.3] | +1.0 [-1.1, +3.1] | +1.4 [-1.3, +4.2] | +0.3 [-1.9, +2.6] |
| C | 50.6 [46.9, 54.3] | 49.5 [45.9, 53.2] | +1.1 [-0.8, +3.1] | +1.6 [-1.1, +4.3] | +0.2 [-1.9, +2.3] |
| D | 48.7 [45.1, 52.2] | 50.1 [46.6, 53.7] | -1.5 [-3.4, +0.5] | -1.0 [-3.7, +1.7] | -1.8 [-3.8, +0.2] |
| E | 51.3 [47.9, 54.8] | 52.4 [48.9, 55.9] | -1.0 [-3.0, +1.0] | -0.6 [-3.4, +2.2] | +0.9 [-1.3, +3.2] |

Trials whose swapped EEG does not come from the foil picture itself (1721 of 1994; in the other 273 the donor picture is the foil):

| group | own EEG, % | swapped EEG, % | drop, pp | drop minus A's drop, pp | swapped EEG when the donor is the foil, % |
|---|---:|---:|---:|---:|---:|
| A | 51.1 [47.3, 55.0] | 50.4 [46.7, 54.2] | +0.7 [-1.3, +2.8] | — | 56.1 [49.5, 62.7] |
| B | 50.3 [46.6, 53.9] | 49.6 [46.0, 53.2] | +0.7 [-1.6, +2.9] | -0.1 [-3.0, +2.9] | 51.7 [45.1, 58.1] |
| C | 50.4 [46.6, 54.2] | 49.0 [45.3, 52.8] | +1.4 [-0.6, +3.4] | +0.7 [-2.1, +3.4] | 52.9 [46.5, 59.6] |
| D | 47.7 [44.1, 51.3] | 50.1 [46.4, 53.9] | -2.4 [-4.6, -0.2] | -3.1 [-5.9, -0.2] | 52.9 [46.6, 59.4] |
| E | 50.9 [47.4, 54.4] | 51.8 [48.2, 55.4] | -1.0 [-3.1, +1.2] | -1.7 [-4.5, +1.2] | 56.8 [50.2, 63.3] |

### Change from before to after adaptation (Stage 3 − Stage 2), pp

| group | own label prompt | fixed prompt, own EEG | fixed prompt, swapped EEG | drop |
|---|---:|---:|---:|---:|
| A | +1.2 [-1.8, +4.0] | +1.2 [-1.8, +4.0] | +0.7 [-2.1, +3.5] | +0.5 [-2.4, +3.4] |
| B | -0.8 [-4.2, +2.6] | -0.5 [-3.6, +2.5] | -2.0 [-5.3, +1.1] | +1.5 [-1.5, +4.6] |
| C | +2.0 [-0.8, +4.6] | +1.6 [-1.2, +4.3] | -0.7 [-3.3, +1.8] | +2.3 [-0.2, +4.8] |
| D | -0.5 [-2.7, +1.7] | -1.3 [-3.5, +0.8] | -0.2 [-2.7, +2.2] | -1.1 [-3.8, +1.6] |
| E | +0.3 [-1.6, +2.3] | +1.8 [-0.3, +3.9] | +3.4 [+1.4, +5.5] | -1.7 [-4.2, +0.9] |

## Strata on the adapted system (class in the prompt right / wrong)

| group | own label right: score % (trials) | own label wrong: score % (trials) | fixed label right: drop pp | fixed label wrong: drop pp |
|---|---:|---:|---:|---:|
| A | 49.3 [44.7, 53.9] (1107) | 50.8 [46.3, 55.2] (887) | -1.0 [-3.9, +1.9] | +1.3 [-2.1, +4.7] |
| B | 50.4 [45.9, 54.8] (1116) | 48.9 [44.5, 53.3] (878) | +2.7 [-0.4, +5.9] | +0.7 [-2.8, +4.3] |
| C | 51.3 [46.5, 56.1] (1083) | 50.7 [46.3, 55.2] (911) | +1.1 [-1.5, +3.9] | +1.2 [-1.8, +4.3] |
| D | 47.5 [43.0, 52.0] (1106) | 49.8 [45.2, 54.4] (888) | -3.7 [-6.8, -0.6] | +1.4 [-2.1, +5.0] |
| E | 48.1 [43.6, 52.6] (1146) | 51.6 [47.3, 56.0] (848) | -1.5 [-4.4, +1.5] | +0.9 [-2.4, +4.4] |

Tie rate (score 0.5) on the adapted system: A 0.0%, B 0.0%, C 0.0%, D 0.0%, E 0.0%.

## Vector norms on the validation split

CLIP image vector (regression target, 333 pictures): median 11.36 [quartiles 11.06, 11.70].

| group | EEG vector norm, median [Q1, Q3] | EEG norm / image norm, median [Q1, Q3] | cosine to image vector, median |
|---|---:|---:|---:|
| A | 12.64 [11.90, 13.37] | 1.118 [1.044, 1.188] | 0.595 |
| B | 17.10 [15.48, 18.97] | 1.514 [1.351, 1.675] | 0.267 |
| C | 88.42 [77.13, 102.25] | 7.838 [6.808, 9.037] | 0.543 |
| D | 20.16 [18.74, 21.65] | 1.780 [1.636, 1.930] | 0.625 |
| E | 18.91 [17.09, 20.66] | 1.661 [1.503, 1.837] | 0.458 |

## Coverage

- RGB pictures: 333 of 333 val pictures have a decodable RGB file; scored 1994 of 1994 val trials (333 target pictures); problems: none
- control pairing, candidates: 1994
- control pairing, eligible: 1994
- control pairing, selected: 1994

