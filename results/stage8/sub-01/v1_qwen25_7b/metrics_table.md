# Stage 8 — caption evaluation, `v1_qwen25_7b` (sub-01)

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
