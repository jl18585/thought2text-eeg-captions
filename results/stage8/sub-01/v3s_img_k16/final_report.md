# Picture-vector adapter — sub-01, `v3s_img_k16` (no EEG)

The adapter was trained on CLIP picture vectors only (16 soft-prompt vector(s), reference captions `qwen25vl7b_simple`). At test time it receives the CLIP vector of each of the 200 test pictures, whose concepts never occur in training. This shows what the adapter and the LLM can do with a perfect input vector; it is not an EEG result.

## 1. Adapter on the validation split (stage 6): cross-entropy per caption token

| route | val caption loss | shuffled vectors | mean vector | no vector position |
|---|---|---|---|---|
| image | 1.171 | 4.605 | 3.589 | 8.088 |

Unseen-concept dev set (100 training concepts kept out of adapter training, 954 pictures): caption loss 1.453; object named in 88 of 200 generated captions (shuffled vectors: 0); validation pictures of seen concepts: 72.8% name the object.

## 2. Captions generated from the test picture vectors (stages 7 and 8)

200 test conditions; every caption is scored against the reference caption of the picture the subject saw (metrics as in Thought2Text: https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; fluency and adequacy are 1–5, rated by `microsoft/phi-4`; CLIPScore compares the caption with the picture itself. **object named** = number of the 200 captions that contain the object name as a whole word.

| caption set | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image — real picture vector | 51.4 | 27.2 | 50.5 | 46.7 | 19.3 | 49.6 | 0.943 | 4.78 | 2.69 | 0.59 | 84 |
| image — shuffled picture vector | 24.8 | 5.4 | 24.5 | 22.1 | 5.0 | 22.7 | 0.903 | 4.83 | 1.07 | 0.22 | 0 |
| image — one caption for all (mean picture vector) | 35.4 | 10.9 | 35.3 | 30.3 | 7.3 | 29.7 | 0.908 | 4.68 | 1.05 | 0.18 | 1 |
| anchor — reference of another picture | 22.8 | 4.0 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 0 |
| anchor — the reference itself | 99.9 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 199 |

## 3. Paired differences on the test split

Mean difference over the same 200 test conditions, 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

| difference (same test conditions) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore |
|---|---|---|---|---|---|---|---|---|---|---|
| image:real − image:shuffled | +26.6 [+23.3, +29.9] \* | +21.8 [+18.5, +25.2] \* | +26.0 [+22.7, +29.3] \* | +24.7 [+21.3, +28.0] \* | +14.3 [+11.4, +17.5] \* | +27.0 [+23.6, +30.4] \* | +0.041 [+0.037, +0.045] \* | -0.05 [-0.15, +0.05] | +1.62 [+1.47, +1.77] \* | +0.37 [+0.35, +0.39] \* |
| image:real − image:constant | +16.0 [+12.7, +19.3] \* | +16.3 [+12.8, +20.0] \* | +15.1 [+11.8, +18.5] \* | +16.4 [+13.2, +19.7] \* | +12.1 [+9.0, +15.3] \* | +19.9 [+16.2, +23.6] \* | +0.035 [+0.032, +0.039] \* | +0.10 [-0.02, +0.21] | +1.65 [+1.50, +1.80] \* | +0.41 [+0.39, +0.43] \* |

Rows `real − shuffled`: the same adapter, but every picture gets the vector of another test picture. Rows `real − constant`: against one fixed caption for all pictures. The anchors in section 2 show the range of each measure: the reference itself (top) and the reference of another picture (fluent, unrelated).
