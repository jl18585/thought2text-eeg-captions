# Thought2Text (Mistral-7B-Instruct-v0.3, protocol=author, scope=subject-5)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 162 | 29.9 | 7.7 | 26.8 | 24.9 | 5.2 | 25.1 | 0.896 | 4.93 | 1.44 | 60.5 | 48.1 | 82.1 | 0.0 | 0.0 |
| `NO_STAGE2` | 162 | 19.4 | 4.7 | 16.8 | 16.6 | 3.6 | 22.8 | 0.884 | 4.98 | 1.54 | 60.5 | 50.0 | 79.6 | 0.0 | 0.0 |
