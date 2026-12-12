# Thought2Text (Mistral-7B-Instruct-v0.3, protocol=author, scope=subject-1)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 163 | 28.4 | 8.2 | 25.3 | 23.6 | 5.4 | 26.5 | 0.897 | 4.94 | 1.61 | 76.1 | 60.7 | 79.1 | 0.0 | 0.0 |
| `NO_STAGE2` | 163 | 19.5 | 4.6 | 16.7 | 16.2 | 3.3 | 22.9 | 0.885 | 4.98 | 1.67 | 76.1 | 58.3 | 77.3 | 0.0 | 0.0 |
