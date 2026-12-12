# Decision after the seed-42 validation scoring (2026-12-01)

**Stop: no candidate is selected, seeds 43/44 are not run, the test split is not used for generation.**

Rule fixed before the scores existed: select one candidate for seeds 43 and 44 only if a replacement group is
above group A on the main metric *and* the fixed-prompt EEG swap supports a gain in picture-specific information;
if validation shows only a lower loss, with no positive signal on the main metric or the swap control, finish the
validation report and stop.

What the validation split shows (333 target pictures, 1,994 trials, 95% intervals from 10,000 image-clustered
resamples; they cover validation-picture sampling for training seed 42 only):

| | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| main metric, % (chance 50) | 50.5 [46.7, 54.2] | 49.0 [45.3, 52.6] | 51.1 [47.3, 55.0] | 48.1 [44.5, 51.8] | 50.4 [46.8, 54.0] |
| difference from A, pp | — | — | +0.7 [−1.6, +3.0] | −2.3 [−4.8, +0.1] | −0.1 [−2.5, +2.4] |
| own EEG − swapped EEG, fixed prompt, pp | −0.5 [−2.4, +1.5] | +1.0 [−1.1, +3.1] | +1.1 [−0.8, +3.1] | −1.5 [−3.4, +0.5] | −1.0 [−3.0, +1.0] |
| that drop minus A's, pp | — | +1.4 [−1.3, +4.2] | +1.6 [−1.1, +4.3] | −1.0 [−3.7, +1.7] | −0.6 [−3.4, +2.2] |
| Stage-3 validation loss (one run) | 1.3796 | 1.4667 | 1.3285 | 1.3681 | 1.3772 |

Other pre-specified contrasts: D − B = −0.9 [−3.4, +1.7], D − E = −2.3 [−4.8, +0.2].

- No group is above A on the main metric; every absolute score is indistinguishable from chance.
- No group shows a positive drop when the EEG is swapped; none differs from A.
- Only the loss moves (C, D, E below A before adaptation; C lowest after).
- The scorer itself works: reference captions score 92.2 [89.2, 94.9], the foil's reference caption 6.9 [4.2, 9.6].
- The image teacher that C and D distil from scores 56.8 [51.4, 62.2] when it reads the true picture vector and
  42.6 [37.2, 48.0] with another picture of the class, so the ceiling for its students on this metric is low.

Correction (2026-12-01): the teacher probe above used the **true class** as the prompt, and "the ceiling for its
students is low" is an over-reading. 56.8% is what the teacher reached under this one condition (one soft token,
sketch vector, true-class prompt, greedy decoding, ViT-L/14 RGB scorer); no experiment here bounds the students.
The forced choice measures instance specificity only, not overall caption quality.

Disclosure: the Stage-1 test classification accuracy of all five groups had been looked at before this decision.
It was not used here; the decision uses validation generation results only, and no test-split captions exist.

Full report: `docs/t2t_kd_seed42_validation.md`.
