# Final comparison — sub-01, adapters `v1_qwen25_7b`, EEG models `v2_40ep`

Route A = contrastive alignment, route B = MSE alignment. Same data split, same LLM, same prompt, same budget.

## 1. Retrieval on the test split (stage 5): 200 EEG vectors x 200 candidate pictures

| route | Top-1 | Top-3 | Top-5 | Top-10 | MRR | median rank |
|---|---|---|---|---|---|---|
| contrastive | 17.5% [12.5, 23.0] | 29.5% [23.5, 36.0] | 43.5% [36.5, 50.5] | 59.0% [52.0, 66.0] | 0.297 | 8 |
| mse | 1.5% [0.0, 3.5] | 2.5% [0.5, 5.0] | 6.5% [3.5, 10.0] | 10.5% [6.5, 15.0] | 0.051 | 67 |

## 2. Adapters on the validation split (stage 6): cross-entropy per caption token

| route | val caption loss | shuffled EEG | mean vector | no EEG position |
|---|---|---|---|---|
| contrastive | 2.323 | 2.533 | 2.403 | 6.218 |
| mse | 2.226 | 2.346 | 2.293 | 6.218 |

## 3. Captions generated from test EEG (stages 7 and 8)

200 test conditions; every caption is scored against the reference caption of the picture the subject saw (metrics as in Thought2Text: https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; fluency and adequacy are 1–5, rated by `microsoft/phi-4`; CLIPScore compares the caption with the picture itself. **object named** = number of the 200 captions that contain the object name as a whole word.

| caption set | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| contrastive — real EEG | 24.3 | 4.9 | 22.3 | 21.4 | 3.9 | 20.4 | 0.889 | 4.97 | 1.14 | 0.22 | 1 |
| contrastive — shuffled EEG | 20.7 | 3.9 | 18.5 | 18.6 | 3.2 | 17.8 | 0.880 | 4.96 | 1.02 | 0.17 | 0 |
| contrastive — one caption for all (mean EEG vector) | 15.4 | 1.4 | 14.5 | 14.1 | 2.5 | 13.6 | 0.886 | 5.00 | 1.01 | 0.14 | 0 |
| mse — real EEG | 25.9 | 6.5 | 23.6 | 23.2 | 4.4 | 23.1 | 0.889 | 4.95 | 1.11 | 0.20 | 0 |
| mse — shuffled EEG | 22.7 | 5.7 | 21.0 | 20.1 | 4.2 | 20.6 | 0.884 | 4.96 | 1.04 | 0.18 | 0 |
| mse — one caption for all (mean EEG vector) | 18.7 | 2.0 | 17.1 | 17.0 | 2.9 | 15.4 | 0.869 | 5.00 | 1.06 | 0.21 | 1 |
| anchor — reference of another picture | 18.5 | 3.3 | 17.6 | 16.5 | 2.9 | 16.7 | 0.878 | 4.92 | 1.04 | 0.18 | 0 |
| anchor — the reference itself | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1.000 | 5.00 | 5.00 | 0.70 | 199 |

## 4. Is the EEG doing anything? Paired differences on the test split

Mean difference over the same 200 test conditions, 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

| difference (same test conditions) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore |
|---|---|---|---|---|---|---|---|---|---|---|
| contrastive:real − contrastive:shuffled | +3.5 [+1.8, +5.3] \* | +1.0 [-0.1, +2.1] | +3.7 [+2.0, +5.5] \* | +2.8 [+1.1, +4.5] \* | +0.7 [+0.2, +1.2] \* | +2.7 [+1.0, +4.3] \* | +0.008 [+0.006, +0.011] \* | +0.01 [-0.03, +0.04] | +0.12 [+0.07, +0.18] \* | +0.05 [+0.03, +0.07] \* |
| mse:real − mse:shuffled | +3.1 [+1.3, +5.0] \* | +0.7 [-0.5, +2.0] | +2.6 [+0.9, +4.3] \* | +3.1 [+1.3, +4.9] \* | +0.3 [-0.4, +0.9] | +2.5 [+0.4, +4.5] \* | +0.005 [+0.003, +0.008] \* | -0.01 [-0.07, +0.04] | +0.07 [+0.02, +0.12] \* | +0.02 [+0.01, +0.04] \* |
| contrastive:real − contrastive:constant | +8.9 [+7.1, +10.7] \* | +3.4 [+2.3, +4.6] \* | +7.8 [+6.1, +9.4] \* | +7.4 [+5.7, +9.0] \* | +1.4 [+1.0, +1.9] \* | +6.9 [+5.2, +8.6] \* | +0.003 [+0.001, +0.006] \* | -0.03 [-0.05, -0.01] \* | +0.13 [+0.07, +0.19] \* | +0.09 [+0.07, +0.11] \* |
| mse:real − mse:constant | +7.2 [+5.5, +8.9] \* | +4.5 [+3.4, +5.6] \* | +6.5 [+4.9, +8.1] \* | +6.2 [+4.6, +7.8] \* | +1.5 [+1.0, +2.0] \* | +7.7 [+5.8, +9.5] \* | +0.020 [+0.018, +0.022] \* | -0.06 [-0.10, -0.01] \* | +0.05 [+0.01, +0.10] \* | -0.00 [-0.02, +0.01] |
| contrastive:real − mse:real | -1.6 [-3.4, +0.2] | -1.6 [-2.9, -0.3] \* | -1.3 [-3.2, +0.5] | -1.8 [-3.5, -0.2] \* | -0.5 [-1.1, +0.1] | -2.6 [-4.6, -0.6] \* | -0.000 [-0.003, +0.002] | +0.03 [-0.01, +0.09] | +0.03 [-0.04, +0.10] | +0.02 [+0.00, +0.04] \* |

Rows `real − shuffled`: the same adapter, but every condition gets the EEG vector of another condition. Rows `real − constant`: against one fixed caption for all pictures. The anchors in section 3 show the range of each measure: the reference itself (top) and the reference of another picture (fluent, unrelated).
