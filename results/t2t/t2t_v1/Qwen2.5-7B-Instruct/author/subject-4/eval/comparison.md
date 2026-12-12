# Thought2Text (Qwen2.5-7B-Instruct, protocol=author, scope=subject-4)

BLEU/ROUGE/METEOR 和诊断比例均为百分比（×100）；BERTScore 为 0–1；Fluency / Adequacy 为 1–5。

| System | N | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | 164 | 18.4 | 4.5 | 15.5 | 15.2 | 3.6 | 19.7 | 0.874 | 4.88 | 1.40 | 66.5 | 48.2 | 73.8 | 20.1 | 0.0 |
| `NO_STAGE2` | 164 | 4.3 | 1.0 | 3.7 | 3.4 | 0.8 | 9.4 | 0.856 | 4.99 | 1.16 | 66.5 | 12.2 | 16.5 | 82.3 | 0.0 |
