# Thought2Text (Qwen2.5-7B-Instruct, protocol=author, scope=subject-1)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 163 | 16.8 | 3.6 | 13.7 | 13.6 | 2.9 | 19.7 | 0.874 | 4.86 | 1.39 | 76.1 | 54.6 | 73.6 | 19.6 | 0.0 |
| `NO_STAGE2` | 163 | 4.6 | 0.6 | 4.1 | 3.4 | 0.7 | 8.5 | 0.854 | 4.99 | 1.11 | 76.1 | 11.0 | 16.0 | 82.8 | 0.0 |
