# Thought2Text Subject-Wise (Qwen2.5-7B-Instruct, protocol=author)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `subject-1:ALL` | 161 | 17.4 | 3.4 | 14.5 | 14.9 | 2.9 | 19.1 | 0.871 | 4.91 | 1.19 | 48.4 | 36.6 | 76.4 | 16.8 | 0.0 |
| `subject-1:NO_STAGE2` | 161 | 5.8 | 0.8 | 5.3 | 4.8 | 1.1 | 9.4 | 0.855 | 4.99 | 1.11 | 48.4 | 9.3 | 22.4 | 79.5 | 0.0 |
