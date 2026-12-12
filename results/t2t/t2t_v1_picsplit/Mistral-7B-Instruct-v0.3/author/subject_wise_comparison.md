# Thought2Text Subject-Wise (Mistral-7B-Instruct-v0.3, protocol=author)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `subject-1:ALL` | 161 | 25.8 | 6.2 | 23.1 | 21.5 | 4.3 | 22.5 | 0.891 | 4.96 | 1.34 | 48.4 | 42.2 | 76.4 | 0.0 | 0.0 |
| `subject-1:NO_STAGE2` | 161 | 18.1 | 4.1 | 15.3 | 15.8 | 3.2 | 21.2 | 0.882 | 4.96 | 1.33 | 48.4 | 39.1 | 77.6 | 0.0 | 0.0 |
