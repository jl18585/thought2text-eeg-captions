# Instance-contrastive pilot, seed 42: decision record

## Part 1. Rule, written before any pilot arm was trained (2026-12-01)

This part was committed together with the code, before the calibration and before R0, R1, R2 were run.

Arms: 10 epochs each from the selected Stage-1 checkpoint of group A (fresh optimizer and schedule, seed 42).
R0 = 0.5 CE + 0.5 MSE; R1 = R0 + lambda_global x InfoNCE over all training pictures; R2 = R0 + lambda_same x
InfoNCE over the training pictures of the trial's class. tau = 0.07. Each lambda is set once, from gradient
norms on the first 8 training batches, so that the added term starts at about 20% of the weighted MSE gradient.

Comparison point: the epoch-10 checkpoint of every arm (not the epoch with the best validation accuracy).
Data: validation split only. The test split is not evaluated for any arm.

Quantities (validation, encoder in eval mode, one candidate per validation picture, repeated trials of a
picture averaged first, 10,000 picture-clustered paired resamples):

- primary: same-class pairwise win rate, R1 - R0 and R2 - R0
- same-class MRR, R1 - R0 and R2 - R0
- cost: class accuracy, R1 - R0 and R2 - R0
- also reported: same-class Top-1, all-picture Top-1 / Top-5 / MRR, vector norm, MSE

Rule:

1. If at least one of R1, R2 is above R0 on **both** the same-class pairwise win rate and the same-class MRR,
   the candidate is the one with the higher same-class pairwise win rate. R0 and the candidate then get a
   Stage-3 adaptation (same frozen clean Stage-2 projector, 5 epochs, same selection rule) and the paired
   generation evaluation on the validation split.
2. If the candidate's gain is small (its paired 95% interval for the pairwise win rate includes 0), the
   per-epoch curves, the weight scale, the train/validation gap and the per-class and per-subject differences
   are looked at first, and the reasoning for going on or stopping is written below before any Stage-3 run.
3. If neither arm is above R0 on both quantities and training ran normally, the pilot ends with a negative
   report. That conclusion is limited to this starting checkpoint, these weights, tau = 0.07 and 10 epochs.

A clear loss of class accuracy in the candidate is recorded as a cost and weighed in the decision.

Disclosure: the Stage-1 test classification accuracy of groups A-E was seen during the token-KD work
(2026-11-30). No test-split result is used for any choice in this pilot.

## Part 2. Outcome of the three arms and the choice of candidate (2026-12-01, about 08:19 UTC)

Written after the epoch-10 comparison (`diagnosis_pilot_epoch10/`, commit `63704b4`) and before any Stage-3
run. Training ran normally: 10 epochs per arm, same start checkpoint (sha256 `2983a145...5a19`), same code
commit (`5cd717c`, clean tree), every other train setting identical, test split not evaluated.
Calibrated weights: lambda_global = 0.006377, lambda_same = 0.007804 (added gradient 0.18-0.21 of the weighted
MSE gradient on the 8 calibration batches).

Validation split, 333 target pictures, 1,994 trials, paired 95% intervals (10,000 picture resamples):

| | R0 | R1 | R2 | R1 - R0 | R2 - R0 |
|---|---:|---:|---:|---:|---:|
| same-class pairwise win rate, % (chance 50) | 49.7 [46.6, 52.8] | 50.5 [47.5, 53.5] | 50.1 [47.1, 53.2] | +0.79 [+0.03, +1.54] | +0.42 [-0.21, +1.06] |
| same-class MRR (chance 0.327) | 0.324 [0.300, 0.349] | 0.327 [0.304, 0.352] | 0.328 [0.303, 0.352] | +0.003 [-0.004, +0.011] | +0.004 [-0.003, +0.010] |
| class accuracy, % | 54.8 [52.2, 57.4] | 54.4 [51.9, 56.8] | 55.1 [52.6, 57.7] | -0.4 [-2.1, +1.4] | +0.4 [-1.3, +2.0] |
| all-picture Top-5, % (chance 1.5) | 12.6 [10.0, 15.2] | 14.6 [11.9, 17.4] | 13.0 [10.5, 15.7] | +2.1 [+1.0, +3.2] | +0.5 [-0.5, +1.4] |

Applying the rule:

- Both R1 and R2 are above R0 on the same-class pairwise win rate **and** on the same-class MRR (point
  estimates), so rule 1 applies. The candidate is the arm with the higher pairwise win rate: **R1**.
- R1's paired interval for the pairwise win rate does not include 0 (lower end +0.03 pp), so rule 2 does not
  hold the run back. No loss of class accuracy is seen (-0.4 pp, interval -2.1 to +1.4).
- Decision: **R0 and R1 go to Stage-3 adaptation and the paired generation evaluation on the validation split.**
  The candidate was chosen on the validation split, the same split the generation evaluation uses.

What this choice does not show, recorded here so the generation result is read correctly:

- Every arm is still at chance in absolute terms. R1's 50.5% has an interval of 47.5-53.5, and against shuffled
  EEG-picture pairings inside subject x class 3.5% of the shuffles reach R1's value. The gain is a difference
  between two numbers that are each indistinguishable from 50%.
- The gain is 0.8 pp, and the lower end of its interval is 0.03 pp. Two arms and several quantities were
  compared without correction.
- Per epoch, R1 - R0 on this quantity is -0.1, +0.1, 0.0, +0.2, +0.1, -0.1, +0.4, -0.1, +0.3, +0.8 pp: the
  +0.8 appears at the last epoch. R2 - R0 is positive in 9 of 10 epochs and at most 0.7 pp.
- By subject R1 - R0 is +1.3, +1.2, -0.1, +1.1, +0.7, +0.5 pp; by class it is positive in 29 of 40 classes.
- The training loss of the added terms: the same-class InfoNCE on the training batches stays where it started
  in all arms (epoch 10: R0 3.630, R1 3.621, R2 3.619; a uniform guess over 27-40 classmates gives about 3.5).
  R2's own term did not go down on the data it was trained on. The all-picture InfoNCE went down in R1
  (6.617 against 6.727 in R0), and what improved with it is all-picture retrieval, which class identity
  alone can raise.

So the expectation going into the generation evaluation is no measurable gain; it is run because the rule set
beforehand says so and because it turns "not tested" into a result.

Outside the rule (exploratory, started after the comparison above was seen, not used for this choice): arm R2
with 10x and 100x the calibrated weight, and the same retrieval scores on the training split, to tell
"the weight was too small to matter" apart from "there is nothing picture-specific to fit". Reported separately.


## Part 3. After the generation evaluation (2026-12-01, about 09:55 UTC)

R0 and R1 were adapted (5 epochs, lowest validation loss, same frozen clean Stage-2 projector) and every one of
the 1,994 validation trials was captioned with a pairing fixed beforehand (target, same-subject donor and scoring
foil are three different pictures; coverage 100%). Scorer: CLIP ViT-L/14 on the RGB pictures, as before.

| validation split, 333 target pictures | R0 | R1 | R1 - R0 |
|---|---:|---:|---:|
| same-class forced choice, own predicted class as prompt, % (chance 50) | 50.7 [47.1, 54.4] | 49.7 [46.0, 53.5] | -1.0 [-3.1, +1.1] |
| same-class forced choice, fixed prompt (R0's prediction), own EEG, % | 50.7 [47.1, 54.4] | 50.9 [47.2, 54.6] | +0.2 [-1.7, +2.1] |
| own EEG - swapped EEG under the fixed prompt, pp | +0.2 [-1.9, +2.4] | +1.7 [-0.6, +3.9] | +1.4 [-1.2, +4.0] |
| cross-class forced choice (class-level content), % | 76.9 [74.4, 79.2] | 76.8 [74.5, 79.2] | -0.1 [-1.7, +1.6] |
| true class named in the caption, % | 41.5 [38.3, 44.8] | 41.7 [38.6, 44.8] | +0.2 [-1.7, +1.9] |
| Stage-3 validation loss (one run each) | 1.3794 | 1.3840 | +0.0046 |

- The retrieval difference that selected R1 (+0.79 pp, at chance level in absolute terms) did **not** carry over
  to generation: no instance-specificity gain, no change in class-level content or reference overlap, no lower loss.
- Class accuracy cost of R1: none detected (-0.4 pp, interval -2.1 to +1.4).
- Exploratory arms (outside the rule): with 100x the same-class weight the encoder reaches 83.0% same-class
  pairwise win rate on the training pictures and 51.1% [48.8, 53.3] on validation pictures; with 10x, 54.7% and
  49.8%. A weight large enough to fit the training trials does not produce retrieval of unseen pictures.

Decision: **the pilot ends here.** No test-split evaluation, no from-scratch training and no seeds 43/44 for
these arms. Seeds would only narrow the interval around a difference of under one point between arms that all
sit at chance. Limits of this conclusion: common start from group A's epoch-54 checkpoint, tau = 0.07, the
calibrated weights, 10 epochs, seed 42, validation split.

The human review sheet (200 blinded captions, 100 pictures) has not been scored by a person.
