# Thought2Text (Qwen2.5-7B-Instruct, protocol=author, scope=subject-5)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 162 | 19.1 | 5.0 | 16.2 | 16.5 | 3.7 | 21.5 | 0.878 | 4.91 | 1.39 | 60.5 | 50.0 | 77.8 | 9.9 | 0.0 |
| `NO_STAGE2` | 162 | 5.6 | 1.3 | 5.1 | 4.6 | 1.2 | 10.2 | 0.856 | 5.00 | 1.14 | 60.5 | 11.7 | 21.6 | 74.7 | 0.0 |
