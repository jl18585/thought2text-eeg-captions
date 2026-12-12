# Thought2Text (Qwen2.5-7B-Instruct, protocol=author, scope=subject-3)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 164 | 18.7 | 4.0 | 15.7 | 16.0 | 3.2 | 20.3 | 0.875 | 4.84 | 1.36 | 61.6 | 47.6 | 78.7 | 15.9 | 0.0 |
| `NO_STAGE2` | 164 | 4.8 | 0.5 | 4.3 | 3.7 | 0.7 | 9.2 | 0.855 | 4.99 | 1.12 | 61.6 | 11.6 | 17.1 | 82.9 | 0.0 |
