# Token-KD runs, seed 42: frozen table

Rebuilt from each run's `summary.json`, `config.yaml` and `train.log` by `scripts/t2t_kd_freeze.py`.
One run per group; no confidence intervals. Stage-3 validation loss is the teacher-forced caption
cross-entropy with the true class label in the prompt.

| group | regression term (weight, δ) | token term (weight, T) | Stage-1 epoch | val acc % | test acc % | test mse | test cos | Stage-3 val loss before adaptation | Stage-3 best epoch | Stage-3 best val loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | MSE (0.500) | none | 54 | 55.52 | 54.15 | 0.233 | 0.595 | 1.8187 | 5 | 1.3796 |
| B | Huber (0.500, δ=0.500) | none | 49 | 55.97 | 52.79 | 0.685 | 0.212 | 2.5842 | 5 | 1.4667 |
| C | none | KL (0.500, T=1) | 66 | 54.31 | 51.89 | 15.001 | 0.537 | 1.4226 | 4 | 1.3285 |
| D | Huber (0.500, δ=0.500) | KL (0.500, T=1) | 57 | 55.47 | 53.95 | 0.508 | 0.622 | 1.4433 | 4 | 1.3681 |
| E | Huber (0.500, δ=0.500) | caption CE (0.500) | 47 | 57.47 | 55.46 | 0.590 | 0.457 | 1.4030 | 3 | 1.3772 |

Every group also has the 40-way classification cross-entropy with weight 0.5.

## Shared settings

- Code commit recorded by the runs: `4150c882a92edb1cb767791f4083dec7592458b9`; working tree dirty: [False]
- Image teacher (frozen Stage-2 projector, trained once with seed 42): sha256 `e55826d68f01087a9ef69766b293b0676d228d826418ad15961a4141dc3ff50e`
- Split file sha256: `ce3b4387cba3948f75c28c0be9df2352d23b24ece4caac9c9a39958384ebc4d8`; split counts: {'test': 1987, 'train': 7959, 'val': 1994}
- Stage-3 selection: `select_checkpoint: best`; decoding: `{"ablation_do_sample": false, "all_do_sample": false, "max_new_tokens": 100, "only_obj_mode": "clean", "rand_emb_mode": "matched_norm_gaussian", "repetition_penalty": 1.1}`
- Identical across groups: teacher sha256 used by the token objective (C/D/E): yes, split sha256 recorded by the token objective: yes, data section: yes, split counts: yes, Stage-1 train settings (without the token objective): yes, Stage-3 train settings: yes, Stage-3 selection rule: yes, decoding parameters: yes, prompt templates: yes, git commit recorded by the runs: yes

## Problems found

- none

## Check against the numbers reported on 2026-11-30

35 of 35 values agree after rounding to the reported precision.
