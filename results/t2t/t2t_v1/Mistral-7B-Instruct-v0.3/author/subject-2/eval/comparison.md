# Thought2Text (Mistral-7B-Instruct-v0.3, protocol=author, scope=subject-2)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 163 | 28.6 | 7.1 | 25.4 | 24.0 | 5.0 | 24.5 | 0.897 | 4.92 | 1.53 | 65.0 | 50.9 | 77.3 | 0.0 | 0.0 |
| `NO_STAGE2` | 163 | 20.2 | 4.6 | 17.5 | 17.8 | 3.4 | 23.4 | 0.885 | 4.94 | 1.61 | 65.0 | 50.3 | 77.3 | 0.0 | 0.0 |
