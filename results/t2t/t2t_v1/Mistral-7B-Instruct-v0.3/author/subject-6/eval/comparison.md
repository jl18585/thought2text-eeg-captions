# Thought2Text (Mistral-7B-Instruct-v0.3, protocol=author, scope=subject-6)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 161 | 28.0 | 6.7 | 25.3 | 23.1 | 4.6 | 22.6 | 0.893 | 4.91 | 1.38 | 50.9 | 41.0 | 77.6 | 0.0 | 0.0 |
| `NO_STAGE2` | 161 | 19.3 | 4.8 | 16.3 | 16.6 | 3.5 | 22.1 | 0.880 | 4.97 | 1.48 | 50.9 | 34.8 | 72.0 | 0.0 | 0.0 |
