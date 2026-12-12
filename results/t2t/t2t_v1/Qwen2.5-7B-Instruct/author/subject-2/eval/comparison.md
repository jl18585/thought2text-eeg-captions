# Thought2Text (Qwen2.5-7B-Instruct, protocol=author, scope=subject-2)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 163 | 17.9 | 3.1 | 15.3 | 15.2 | 2.7 | 19.0 | 0.876 | 4.91 | 1.31 | 65.0 | 44.2 | 71.8 | 17.2 | 0.0 |
| `NO_STAGE2` | 163 | 4.5 | 0.6 | 4.1 | 3.4 | 0.7 | 9.3 | 0.854 | 5.00 | 1.15 | 65.0 | 10.4 | 16.0 | 84.7 | 0.0 |
