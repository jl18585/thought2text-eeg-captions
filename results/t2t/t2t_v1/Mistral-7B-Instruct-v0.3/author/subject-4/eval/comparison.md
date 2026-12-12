# Thought2Text (Mistral-7B-Instruct-v0.3, protocol=author, scope=subject-4)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 164 | 29.3 | 7.2 | 25.9 | 24.8 | 4.9 | 26.0 | 0.895 | 4.97 | 1.51 | 66.5 | 50.6 | 76.2 | 0.0 | 0.0 |
| `NO_STAGE2` | 164 | 22.8 | 6.6 | 19.4 | 19.5 | 4.5 | 26.3 | 0.888 | 4.99 | 1.70 | 66.5 | 54.3 | 82.9 | 0.0 | 0.0 |
