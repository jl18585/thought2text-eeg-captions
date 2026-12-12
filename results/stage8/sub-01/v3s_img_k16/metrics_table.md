# Stage 8 — caption evaluation, `v3s_img_k16` (sub-01)

200 test conditions; every caption is scored against the reference caption of the picture the subject saw (metrics as in Thought2Text: https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)). BLEU, ROUGE and METEOR are shown ×100; BERTScore is 0–1; fluency and adequacy are 1–5, rated by `microsoft/phi-4`; CLIPScore compares the caption with the picture itself. **object named** = number of the 200 captions that contain the object name as a whole word.

| caption set | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | object named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image — real picture vector | 51.4 | 27.2 | 50.5 | 46.7 | 19.3 | 49.6 | 0.943 | 4.78 | 2.69 | 0.59 | 84 |
| image — shuffled picture vector | 24.8 | 5.4 | 24.5 | 22.1 | 5.0 | 22.7 | 0.903 | 4.83 | 1.07 | 0.22 | 0 |
| image — one caption for all (mean picture vector) | 35.4 | 10.9 | 35.3 | 30.3 | 7.3 | 29.7 | 0.908 | 4.68 | 1.05 | 0.18 | 1 |
| anchor — reference of another picture | 22.8 | 4.0 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 0 |
| anchor — the reference itself | 99.9 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 199 |
