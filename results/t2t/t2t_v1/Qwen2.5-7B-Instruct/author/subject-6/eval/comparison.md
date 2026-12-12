# Thought2Text (Qwen2.5-7B-Instruct, protocol=author, scope=subject-6)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 161 | 19.6 | 4.7 | 16.9 | 16.3 | 3.2 | 20.2 | 0.876 | 4.91 | 1.34 | 50.9 | 39.8 | 75.8 | 14.3 | 0.0 |
| `NO_STAGE2` | 161 | 4.7 | 0.6 | 4.0 | 3.8 | 0.7 | 8.9 | 0.854 | 4.99 | 1.12 | 50.9 | 11.2 | 16.1 | 83.2 | 0.0 |
