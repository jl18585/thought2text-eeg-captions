# Thought2Text (Mistral-7B-Instruct-v0.3, protocol=author, scope=subject-3)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 164 | 28.3 | 7.5 | 25.6 | 23.5 | 5.5 | 23.6 | 0.894 | 4.96 | 1.47 | 61.6 | 49.4 | 76.2 | 0.0 | 0.0 |
| `NO_STAGE2` | 164 | 20.5 | 5.5 | 18.3 | 17.7 | 3.9 | 23.9 | 0.885 | 4.95 | 1.54 | 61.6 | 47.0 | 79.3 | 0.0 | 0.0 |
