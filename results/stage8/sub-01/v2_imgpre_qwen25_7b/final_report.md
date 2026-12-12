# Final comparison — sub-01, adapters `v2_imgpre_qwen25_7b`, EEG models `v2_40ep`

Route A = contrastive alignment, route B = MSE alignment. Same data split, same LLM, same prompt, same budget.

## 1. Retrieval on the test split (stage 5): 200 EEG vectors x 200 candidate pictures

| route | Top-1 | Top-3 | Top-5 | Top-10 | MRR | median rank |
|---|---|---|---|---|---|---|
| contrastive | 17.5% [12.5, 23.0] | 29.5% [23.5, 36.0] | 43.5% [36.5, 50.5] | 59.0% [52.0, 66.0] | 0.297 | 8 |
| mse | 1.5% [0.0, 3.5] | 2.5% [0.5, 5.0] | 6.5% [3.5, 10.0] | 10.5% [6.5, 15.0] | 0.051 | 67 |

## 2. Adapters on the validation split (stage 6): cross-entropy per caption token

| route | val caption loss | shuffled EEG | mean vector | no EEG position |
|---|---|---|---|---|
| contrastive | 2.303 | 2.561 | 2.433 | 6.218 |
| mse | 2.199 | 2.347 | 2.277 | 6.218 |

## 3. Captions generated from test EEG (stages 7 and 8)

200 test conditions; every caption is scored against the reference caption of the picture the subject saw (metrics as in Thought2Text: https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; fluency and adequacy are 1–5, rated by `microsoft/phi-4`; CLIPScore compares the caption with the picture itself. **object named** = number of the 200 captions that contain the object name as a whole word.

| caption set | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| contrastive — real EEG | 23.6 | 4.8 | 21.4 | 20.9 | 3.9 | 19.9 | 0.891 | 4.96 | 1.19 | 0.24 | 2 |
| contrastive — shuffled EEG | 19.5 | 2.9 | 17.6 | 17.3 | 2.9 | 16.1 | 0.881 | 4.94 | 1.05 | 0.18 | 0 |
| contrastive — one caption for all (mean EEG vector) | 4.7 | 0.4 | 4.6 | 3.6 | 0.7 | 6.7 | 0.887 | 5.00 | 1.00 | 0.18 | 0 |
| mse — real EEG | 22.6 | 4.1 | 20.5 | 20.1 | 3.5 | 18.0 | 0.885 | 4.96 | 1.08 | 0.20 | 0 |
| mse — shuffled EEG | 21.2 | 3.4 | 19.1 | 18.4 | 3.2 | 16.9 | 0.881 | 4.95 | 1.02 | 0.17 | 0 |
| mse — one caption for all (mean EEG vector) | 18.7 | 2.0 | 17.1 | 17.0 | 2.9 | 15.4 | 0.869 | 5.00 | 1.06 | 0.21 | 1 |
| upper — picture vector instead of EEG (upper bound) | 40.5 | 15.2 | 36.6 | 35.9 | 9.6 | 37.3 | 0.920 | 4.86 | 2.29 | 0.57 | 78 |
| anchor — reference of another picture | 18.5 | 3.3 | 17.6 | 16.5 | 2.9 | 16.7 | 0.878 | 4.92 | 1.04 | 0.18 | 0 |
| anchor — the reference itself | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1.000 | 5.00 | 5.00 | 0.70 | 199 |

## 4. Is the EEG doing anything? Paired differences on the test split

Mean difference over the same 200 test conditions, 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

| difference (same test conditions) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore |
|---|---|---|---|---|---|---|---|---|---|---|
| contrastive:real − contrastive:shuffled | +4.1 [+2.1, +6.0] \* | +1.9 [+0.8, +3.1] \* | +3.8 [+2.0, +5.7] \* | +3.6 [+1.8, +5.4] \* | +1.0 [+0.5, +1.6] \* | +3.8 [+2.0, +5.6] \* | +0.010 [+0.007, +0.013] \* | +0.02 [-0.03, +0.07] | +0.14 [+0.07, +0.21] \* | +0.06 [+0.04, +0.08] \* |
| mse:real − mse:shuffled | +1.4 [-0.4, +3.1] | +0.7 [-0.4, +1.8] | +1.5 [-0.2, +3.1] | +1.7 [+0.0, +3.3] \* | +0.3 [-0.2, +0.9] | +1.1 [-0.6, +2.7] | +0.004 [+0.002, +0.006] \* | +0.01 [-0.03, +0.04] | +0.06 [+0.02, +0.10] \* | +0.03 [+0.02, +0.05] \* |
| contrastive:real − contrastive:constant | +18.9 [+16.7, +21.0] \* | +4.4 [+3.4, +5.5] \* | +16.8 [+14.8, +18.7] \* | +17.2 [+15.3, +19.1] \* | +3.2 [+2.7, +3.8] \* | +13.1 [+11.4, +14.9] \* | +0.004 [+0.001, +0.006] \* | -0.04 [-0.07, -0.01] \* | +0.18 [+0.12, +0.26] \* | +0.05 [+0.04, +0.07] \* |
| mse:real − mse:constant | +3.9 [+2.3, +5.4] \* | +2.2 [+1.1, +3.3] \* | +3.4 [+1.9, +4.9] \* | +3.0 [+1.6, +4.5] \* | +0.6 [+0.1, +1.1] \* | +2.6 [+1.0, +4.1] \* | +0.016 [+0.014, +0.018] \* | -0.04 [-0.07, -0.01] \* | +0.01 [-0.04, +0.07] | -0.00 [-0.02, +0.02] |
| contrastive:real − mse:real | +1.0 [-0.9, +2.9] | +0.7 [-0.5, +1.9] | +0.9 [-0.9, +2.6] | +0.8 [-1.0, +2.6] | +0.4 [-0.2, +1.1] | +1.9 [+0.1, +3.7] \* | +0.006 [+0.004, +0.009] \* | +0.00 [-0.04, +0.04] | +0.11 [+0.04, +0.18] \* | +0.03 [+0.02, +0.05] \* |

Rows `real − shuffled`: the same adapter, but every condition gets the EEG vector of another condition. Rows `real − constant`: against one fixed caption for all pictures. The anchors in section 3 show the range of each measure: the reference itself (top) and the reference of another picture (fluent, unrelated).
