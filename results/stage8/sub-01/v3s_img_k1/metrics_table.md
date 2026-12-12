# Stage 8 — caption evaluation, `v3s_img_k1` (sub-01)

200 test conditions; every caption is scored against the reference caption of the picture the subject saw (metrics as in Thought2Text: https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; fluency and adequacy are 1–5, rated by `microsoft/phi-4`; CLIPScore compares the caption with the picture itself. **object named** = number of the 200 captions that contain the object name as a whole word.

| caption set | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image — real picture vector | 48.1 | 23.1 | 47.5 | 43.0 | 15.4 | 45.5 | 0.939 | 4.82 | 2.43 | 0.54 | 81 |
| image — shuffled picture vector | 25.3 | 4.9 | 24.9 | 22.4 | 4.7 | 22.8 | 0.902 | 4.84 | 1.08 | 0.22 | 0 |
| image — one caption for all (mean picture vector) | 15.5 | 0.4 | 15.5 | 14.1 | 2.8 | 14.6 | 0.897 | 5.00 | 1.01 | 0.22 | 0 |
| anchor — reference of another picture | 22.8 | 4.0 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 0 |
| anchor — the reference itself | 99.9 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 199 |
