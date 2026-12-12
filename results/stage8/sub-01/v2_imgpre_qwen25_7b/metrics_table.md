# Stage 8 — caption evaluation, `v2_imgpre_qwen25_7b` (sub-01)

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
