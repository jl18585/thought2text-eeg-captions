# Picture-vector adapter — sub-01, `v3s_img_k1` (no EEG)

The adapter was trained on CLIP picture vectors only (1 soft-prompt vector(s), reference captions `qwen25vl7b_simple`). At test time it receives the CLIP vector of each of the 200 test pictures, whose concepts never occur in training. This shows what the adapter and the LLM can do with a perfect input vector; it is not an EEG result.

## 1. Adapter on the validation split (stage 6): cross-entropy per caption token

| route | val caption loss | shuffled vectors | mean vector | no vector position |
|---|---|---|---|---|
| image | 1.388 | 4.007 | 3.263 | 8.088 |

Unseen-concept dev set (100 training concepts kept out of adapter training, 954 pictures): caption loss 1.586; object named in 62 of 200 generated captions (shuffled vectors: 0); validation pictures of seen concepts: 56.2% name the object.

## 2. Captions generated from the test picture vectors (stages 7 and 8)

200 test conditions; every caption is scored against the reference caption of the picture the subject saw (metrics as in Thought2Text: https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; fluency and adequacy are 1–5, rated by `microsoft/phi-4`; CLIPScore compares the caption with the picture itself. **object named** = number of the 200 captions that contain the object name as a whole word.

| caption set | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image — real picture vector | 48.1 | 23.1 | 47.5 | 43.0 | 15.4 | 45.5 | 0.939 | 4.82 | 2.43 | 0.54 | 81 |
| image — shuffled picture vector | 25.3 | 4.9 | 24.9 | 22.4 | 4.7 | 22.8 | 0.902 | 4.84 | 1.08 | 0.22 | 0 |
| image — one caption for all (mean picture vector) | 15.5 | 0.4 | 15.5 | 14.1 | 2.8 | 14.6 | 0.897 | 5.00 | 1.01 | 0.22 | 0 |
| anchor — reference of another picture | 22.8 | 4.0 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 0 |
| anchor — the reference itself | 99.9 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 199 |

## 3. Paired differences on the test split

Mean difference over the same 200 test conditions, 95% bootstrap interval (10000 resamples, seed 2023). \* = the interval does not contain 0.

| difference (same test conditions) | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore |
|---|---|---|---|---|---|---|---|---|---|---|
| image:real − image:shuffled | +22.8 [+19.5, +26.1] \* | +18.2 [+15.1, +21.4] \* | +22.6 [+19.3, +25.9] \* | +20.6 [+17.3, +23.8] \* | +10.6 [+8.2, +13.2] \* | +22.7 [+19.3, +26.1] \* | +0.037 [+0.033, +0.040] \* | -0.03 [-0.13, +0.07] | +1.34 [+1.20, +1.50] \* | +0.32 [+0.30, +0.34] \* |
| image:real − image:constant | +32.5 [+29.1, +35.9] \* | +22.7 [+19.5, +25.9] \* | +31.9 [+28.5, +35.4] \* | +28.8 [+25.5, +32.2] \* | +12.6 [+10.1, +15.2] \* | +30.9 [+27.4, +34.3] \* | +0.042 [+0.039, +0.046] \* | -0.18 [-0.26, -0.11] \* | +1.42 [+1.27, +1.57] \* | +0.32 [+0.30, +0.35] \* |

Rows `real − shuffled`: the same adapter, but every picture gets the vector of another test picture. Rows `real − constant`: against one fixed caption for all pictures. The anchors in section 2 show the range of each measure: the reference itself (top) and the reference of another picture (fluent, unrelated).
