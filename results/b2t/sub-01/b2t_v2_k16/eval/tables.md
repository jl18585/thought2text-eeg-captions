# Unified evaluation — tag `b2t_v2_k16`, sub-01, protocol `b2t_v2`

200 test conditions, reference captions `qwen25vl7b_simple`. Systems marked as references use the picture feature or the true label and are not EEG results. Rows of another tag (another soft-token count) are in that tag's own file and are not compared here.

## Labels put in the prompt at inference (predicted from EEG; true labels only in `ref:oracle_label`)

| experiment | candidate gallery | retrieval | label accuracy on the test split (%) |
|---|---|---|---|
| all_final | 200 test pictures, features clip_vitl14 (vector cache nice_final) | raw | 15.5 (31 of 200) |
| all_final_nostage2 | 200 test pictures, features clip_vitl14 (vector cache nice_final) | raw | 15.5 (31 of 200) |
| img_final_label | 200 test pictures, features clip_vitl14 (vector cache nice_final) | raw | 15.5 (31 of 200) |

## Paper settings — inference ablations of ONE trained label adapter

`ALL`, `ONLY_OBJ`, `ONLY_EEG`, `OBJ+RAND_EMB` are produced by the same adapter of each experiment listed; only the inference input differs. The label is the one predicted from EEG. An experiment whose name ends in `_nostage2` is the separately trained NO_STAGE2 variant.


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k16 / all_final | ALL | 200 | 34.1 | 33.4 | 30.6 | 8.8 | 29.0 | 0.917 | 4.70 | 1.49 | 0.33 | 22.5 | 15.5 | 15.5 | 0.63 | 3.15 | 155 |
| b2t_v2_k16 / all_final | ONLY_OBJ | 200 | 6.9 | 6.1 | 4.9 | 0.9 | 12.9 | 0.866 | 4.83 | 1.30 | 0.34 | 15.0 | 10.0 | 10.0 | 0.17 | 7.68 | 45 |
| b2t_v2_k16 / all_final | ONLY_EEG | 200 | 23.9 | 21.4 | 19.5 | 3.2 | 21.8 | 0.894 | 4.91 | 1.03 | 0.19 | 4.0 | 0.5 | 0.5 | 1.15 | 2.40 | 101 |
| b2t_v2_k16 / all_final | OBJ+RAND_EMB | 200 | 27.1 | 25.9 | 24.1 | 4.7 | 23.7 | 0.905 | 4.63 | 1.32 | 0.31 | 22.0 | 15.5 | 15.5 | 0.87 | 3.36 | 173 |
| b2t_v2_k16 / all_final_nostage2 | ALL | 200 | 35.9 | 35.5 | 31.6 | 8.3 | 31.1 | 0.919 | 4.67 | 1.49 | 0.32 | 22.5 | 15.5 | 15.5 | 0.57 | 2.88 | 144 |
| b2t_v2_k16 / all_final_nostage2 | ONLY_OBJ | 200 | 6.9 | 6.1 | 4.9 | 0.9 | 12.9 | 0.866 | 4.83 | 1.30 | 0.34 | 15.0 | 10.0 | 10.0 | 0.17 | 7.68 | 45 |
| b2t_v2_k16 / all_final_nostage2 | ONLY_EEG | 200 | 26.0 | 23.4 | 22.1 | 3.8 | 22.1 | 0.900 | 4.93 | 1.04 | 0.21 | 4.5 | 0.5 | 0.5 | 1.20 | 2.23 | 131 |
| b2t_v2_k16 / all_final_nostage2 | OBJ+RAND_EMB | 200 | 31.0 | 30.5 | 27.1 | 5.8 | 27.5 | 0.912 | 4.74 | 1.40 | 0.32 | 21.0 | 15.5 | 15.5 | 0.66 | 2.93 | 135 |

## Controls of the label systems (not in the paper)

`ALL:shuffled_vec_fixed_label` keeps every sample's own predicted label and swaps only the EEG vector; `ALL:shuffled_joint` swaps vector and label together; `ALL:constant_mean_fixed_label` gives every sample the training-mean vector.


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k16 / all_final | ALL:shuffled_vec_fixed_label | 200 | 32.3 | 31.8 | 28.6 | 6.2 | 27.7 | 0.915 | 4.78 | 1.39 | 0.32 | 23.0 | 15.5 | 15.5 | 0.60 | 3.24 | 161 |
| b2t_v2_k16 / all_final | ALL:shuffled_joint | 200 | 26.3 | 25.9 | 23.0 | 4.7 | 22.6 | 0.903 | 4.75 | 1.06 | 0.23 | 3.0 | 0.0 | 0.0 | 0.63 | 3.98 | 154 |
| b2t_v2_k16 / all_final | ALL:constant_mean_fixed_label | 200 | 32.4 | 31.5 | 28.4 | 6.6 | 26.9 | 0.913 | 4.58 | 1.35 | 0.31 | 21.0 | 15.0 | 15.0 | 0.64 | 3.33 | 71 |
| b2t_v2_k16 / all_final_nostage2 | ALL:shuffled_vec_fixed_label | 200 | 33.2 | 32.8 | 29.2 | 6.7 | 28.1 | 0.917 | 4.69 | 1.43 | 0.32 | 20.5 | 15.5 | 15.5 | 0.57 | 2.90 | 155 |
| b2t_v2_k16 / all_final_nostage2 | ALL:shuffled_joint | 200 | 27.6 | 27.2 | 24.0 | 5.2 | 23.7 | 0.905 | 4.78 | 1.08 | 0.23 | 2.5 | 0.5 | 0.5 | 0.57 | 3.56 | 144 |
| b2t_v2_k16 / all_final_nostage2 | ALL:constant_mean_fixed_label | 200 | 31.9 | 31.5 | 28.0 | 6.2 | 26.8 | 0.914 | 4.63 | 1.38 | 0.32 | 21.5 | 15.5 | 15.5 | 0.68 | 2.83 | 71 |

## Systems trained and run without a label (independent of the paper's ONLY_EEG)


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k16 / eeg_final | eeg:real | 200 | 28.9 | 27.6 | 26.0 | 5.1 | 24.6 | 0.910 | 4.88 | 1.18 | 0.25 | 8.5 | 0.0 | 0.0 | 0.96 | 2.01 | 162 |
| b2t_v2_k16 / eeg_final | eeg:shuffled_vec | 200 | 25.9 | 25.0 | 23.1 | 4.5 | 22.1 | 0.902 | 4.86 | 1.04 | 0.22 | 2.5 | 0.0 | 0.0 | 0.96 | 2.51 | 162 |
| b2t_v2_k16 / eeg_final | eeg:constant_mean | 200 | 35.4 | 33.4 | 31.6 | 6.4 | 28.9 | 0.918 | 4.67 | 1.17 | 0.23 | 2.5 | 0.5 | 0.5 | 1.24 | 2.41 | 1 |
| b2t_v2_k16 / eeg_final_nostage2 | eeg:real | 200 | 28.2 | 27.3 | 25.2 | 5.3 | 24.8 | 0.909 | 4.89 | 1.20 | 0.26 | 11.0 | 0.5 | 0.5 | 1.06 | 2.03 | 140 |
| b2t_v2_k16 / eeg_final_nostage2 | eeg:shuffled_vec | 200 | 25.1 | 24.2 | 22.3 | 4.5 | 21.9 | 0.901 | 4.90 | 1.05 | 0.21 | 1.5 | 0.0 | 0.0 | 1.06 | 2.42 | 139 |
| b2t_v2_k16 / eeg_final_nostage2 | eeg:constant_mean | 200 | 28.7 | 28.4 | 26.0 | 5.4 | 26.5 | 0.890 | 4.75 | 1.02 | 0.25 | 2.5 | 0.0 | 0.0 | 1.12 | 2.27 | 1 |

## References — not EEG results

These use the picture feature, the true label or the reference caption itself. `ref:image_feature` is an empirical reference for this adapter and LLM, not an upper bound.


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k16 / all_final | ref:oracle_label (reference, not EEG) | 200 | 49.7 | 48.5 | 44.0 | 15.4 | 44.9 | 0.945 | 4.68 | 2.62 | 0.60 | 98.5 | 100.0 | 100.0 | 0.60 | 1.26 | 200 |
| b2t_v2_k16 / all_final | ref:image_feature (reference, not EEG) | 200 | 39.2 | 38.2 | 34.2 | 9.9 | 33.8 | 0.923 | 4.54 | 1.54 | 0.35 | 26.5 | 15.5 | 15.5 | 0.53 | 2.92 | 157 |
| b2t_v2_k16 / all_final_nostage2 | ref:oracle_label (reference, not EEG) | 200 | 51.2 | 50.3 | 45.0 | 16.8 | 46.8 | 0.946 | 4.68 | 2.69 | 0.60 | 97.0 | 98.5 | 98.5 | 0.57 | 1.23 | 200 |
| b2t_v2_k16 / all_final_nostage2 | ref:image_feature (reference, not EEG) | 200 | 33.6 | 33.3 | 30.3 | 7.3 | 29.8 | 0.917 | 4.84 | 1.48 | 0.33 | 22.0 | 15.0 | 15.0 | 0.61 | 2.80 | 144 |
| b2t_v2_k16 / eeg_final | ref:image_feature (reference, not EEG) | 200 | 43.1 | 42.5 | 38.7 | 12.8 | 39.4 | 0.935 | 4.67 | 2.08 | 0.47 | 67.5 | 22.5 | 22.5 | 0.67 | 1.48 | 185 |
| b2t_v2_k16 / eeg_final_nostage2 | ref:image_feature (reference, not EEG) | 200 | 29.6 | 28.7 | 26.5 | 5.7 | 26.7 | 0.913 | 4.87 | 1.26 | 0.28 | 13.0 | 1.5 | 1.5 | 1.02 | 1.91 | 125 |
| b2t_v2_k16 / img_final | ref:image_feature (reference, not EEG) | 200 | 49.4 | 48.3 | 43.9 | 15.4 | 45.9 | 0.943 | 4.70 | 2.56 | 0.57 | 92.0 | 42.0 | 42.0 | 0.48 | 1.24 | 200 |
| b2t_v2_k16 / img_final | ref:image_shuffled (reference, not EEG) | 200 | 26.0 | 25.5 | 23.3 | 5.2 | 23.9 | 0.904 | 4.84 | 1.09 | 0.21 | 2.0 | 0.0 | 0.0 | 0.48 | 4.13 | 200 |
| b2t_v2_k16 / img_final | ref:image_constant (reference, not EEG) | 200 | 33.4 | 32.7 | 30.8 | 8.3 | 30.2 | 0.908 | 4.72 | 1.08 | 0.28 | 2.5 | 0.0 | 0.0 | 0.75 | 2.88 | 1 |
| b2t_v2_k16 / img_final_label | ref:image_feature (reference, not EEG) | 200 | 41.7 | 40.9 | 37.3 | 11.0 | 37.7 | 0.925 | 4.64 | 1.67 | 0.38 | 35.0 | 16.5 | 16.5 | 0.44 | 2.77 | 185 |
| b2t_v2_k16 / img_final_label | ref:image_shuffled (reference, not EEG) | 200 | 30.7 | 29.9 | 27.3 | 6.0 | 26.9 | 0.914 | 4.63 | 1.31 | 0.31 | 19.5 | 15.5 | 15.5 | 0.48 | 3.64 | 195 |
| b2t_v2_k16 / img_final_label | ref:image_constant (reference, not EEG) | 200 | 35.5 | 34.5 | 31.4 | 8.0 | 31.2 | 0.918 | 4.61 | 1.40 | 0.33 | 21.0 | 15.5 | 15.5 | 0.49 | 3.47 | 71 |
| b2t_v2_k16 / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 22.8 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 2.5 | 0.0 | 0.0 | – | – | 200 |
| b2t_v2_k16 / anchor | anchor:reference (reference, not EEG) | 200 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 100.0 | 99.5 | 99.5 | – | – | 200 |

## Paired comparisons

**Paper ablation: EEG embedding on top of the label (ALL - ONLY_OBJ)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 6.9 | +27.2 \* | [+24.6, +29.8] | sample (200) | 200 |
| ROUGE-L | 33.4 | 6.1 | +27.3 \* | [+24.7, +29.9] | sample (200) | 200 |
| BLEU-1 | 30.6 | 4.9 | +25.7 \* | [+23.2, +28.3] | sample (200) | 200 |
| BLEU-4 | 8.8 | 0.9 | +7.9 \* | [+6.2, +9.8] | sample (200) | 200 |
| METEOR | 29.0 | 12.9 | +16.1 \* | [+13.5, +18.7] | sample (200) | 200 |
| BERTScore | 0.917 | 0.866 | +0.052 \* | [+0.048, +0.055] | sample (200) | 200 |
| Fluency | 4.70 | 4.83 | -0.13 \* | [-0.25, -0.01] | sample (200) | 200 |
| Adequacy | 1.49 | 1.30 | +0.19 \* | [+0.08, +0.30] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.34 | -0.02 | [-0.03, +0.00] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 15.0 | +7.5 \* | [+2.5, +13.0] | sample (200) | 200 |
| Obj named | 15.5 | 10.0 | +5.5 \* | [+2.5, +9.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 10.0 | +5.5 \* | [+2.5, +9.0] | sample (200) | 200 |
| Gen NLL | 0.63 | 0.17 | +0.46 \* | [+0.42, +0.49] | sample (200) | 200 |
| Ref NLL | 3.15 | 7.68 | -4.53 \* | [-4.71, -4.35] | sample (200) | 200 |

**Paper ablation: label on top of the EEG embedding (ALL - ONLY_EEG)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 23.9 | +10.2 \* | [+7.7, +12.7] | sample (200) | 200 |
| ROUGE-L | 33.4 | 21.4 | +12.0 \* | [+9.4, +14.6] | sample (200) | 200 |
| BLEU-1 | 30.6 | 19.5 | +11.1 \* | [+8.7, +13.6] | sample (200) | 200 |
| BLEU-4 | 8.8 | 3.2 | +5.6 \* | [+3.9, +7.6] | sample (200) | 200 |
| METEOR | 29.0 | 21.8 | +7.1 \* | [+4.6, +9.7] | sample (200) | 200 |
| BERTScore | 0.917 | 0.894 | +0.023 \* | [+0.020, +0.027] | sample (200) | 200 |
| Fluency | 4.70 | 4.91 | -0.20 \* | [-0.32, -0.10] | sample (200) | 200 |
| Adequacy | 1.49 | 1.03 | +0.46 \* | [+0.35, +0.57] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.19 | +0.14 \* | [+0.12, +0.17] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 4.0 | +18.5 \* | [+12.5, +25.0] | sample (200) | 200 |
| Obj named | 15.5 | 0.5 | +15.0 \* | [+10.5, +20.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 0.5 | +15.0 \* | [+10.5, +20.0] | sample (200) | 200 |
| Gen NLL | 0.63 | 1.15 | -0.52 \* | [-0.56, -0.48] | sample (200) | 200 |
| Ref NLL | 3.15 | 2.40 | +0.76 \* | [+0.60, +0.91] | sample (200) | 200 |

**Paper ablation: real vs random embedding with the label (ALL - OBJ+RAND_EMB)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 27.1 | +7.0 \* | [+4.8, +9.3] | sample (200) | 200 |
| ROUGE-L | 33.4 | 25.9 | +7.5 \* | [+5.3, +9.7] | sample (200) | 200 |
| BLEU-1 | 30.6 | 24.1 | +6.5 \* | [+4.4, +8.7] | sample (200) | 200 |
| BLEU-4 | 8.8 | 4.7 | +4.1 \* | [+2.5, +6.0] | sample (200) | 200 |
| METEOR | 29.0 | 23.7 | +5.3 \* | [+3.0, +7.7] | sample (200) | 200 |
| BERTScore | 0.917 | 0.905 | +0.012 \* | [+0.009, +0.014] | sample (200) | 200 |
| Fluency | 4.70 | 4.63 | +0.07 | [-0.03, +0.17] | sample (200) | 200 |
| Adequacy | 1.49 | 1.32 | +0.17 \* | [+0.09, +0.27] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.31 | +0.02 \* | [+0.01, +0.03] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 22.0 | +0.5 | [-3.5, +4.5] | sample (200) | 200 |
| Obj named | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.63 | 0.87 | -0.25 \* | [-0.28, -0.22] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.36 | -0.21 \* | [-0.29, -0.13] | sample (200) | 200 |

**Paper ablation: picture pre-training (all_final ALL - all_final_nostage2 ALL)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 35.9 | -1.8 \* | [-3.7, -0.1] | sample (200) | 200 |
| ROUGE-L | 33.4 | 35.5 | -2.1 \* | [-3.9, -0.3] | sample (200) | 200 |
| BLEU-1 | 30.6 | 31.6 | -1.0 | [-2.7, +0.7] | sample (200) | 200 |
| BLEU-4 | 8.8 | 8.3 | +0.4 | [-0.7, +1.7] | sample (200) | 200 |
| METEOR | 29.0 | 31.1 | -2.1 \* | [-4.1, -0.2] | sample (200) | 200 |
| BERTScore | 0.917 | 0.919 | -0.002 | [-0.004, +0.000] | sample (200) | 200 |
| Fluency | 4.70 | 4.67 | +0.04 | [-0.07, +0.14] | sample (200) | 200 |
| Adequacy | 1.49 | 1.49 | +0.01 | [-0.06, +0.07] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.32 | +0.00 | [-0.00, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 22.5 | +0.0 | [-2.5, +2.5] | sample (200) | 200 |
| Obj named | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.63 | 0.57 | +0.06 \* | [+0.03, +0.09] | sample (200) | 200 |
| Ref NLL | 3.15 | 2.88 | +0.27 \* | [+0.21, +0.32] | sample (200) | 200 |

**Label fixed, only the EEG embedding shuffled (ALL - ALL:shuffled_vec_fixed_label)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 32.3 | +1.8 | [-0.6, +4.3] | sample (200) | 200 |
| ROUGE-L | 33.4 | 31.8 | +1.6 | [-0.7, +4.1] | sample (200) | 200 |
| BLEU-1 | 30.6 | 28.6 | +2.0 | [-0.2, +4.4] | sample (200) | 200 |
| BLEU-4 | 8.8 | 6.2 | +2.6 \* | [+1.0, +4.5] | sample (200) | 200 |
| METEOR | 29.0 | 27.7 | +1.2 | [-1.1, +3.7] | sample (200) | 200 |
| BERTScore | 0.917 | 0.915 | +0.003 \* | [+0.000, +0.005] | sample (200) | 200 |
| Fluency | 4.70 | 4.78 | -0.07 | [-0.17, +0.02] | sample (200) | 200 |
| Adequacy | 1.49 | 1.39 | +0.10 \* | [+0.04, +0.18] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.32 | +0.01 | [-0.00, +0.02] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 23.0 | -0.5 | [-3.5, +2.5] | sample (200) | 200 |
| Obj named | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.63 | 0.60 | +0.03 | [-0.00, +0.06] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.24 | -0.09 \* | [-0.15, -0.03] | sample (200) | 200 |

**Label fixed, constant mean embedding (ALL - ALL:constant_mean_fixed_label)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 32.4 | +1.7 | [-0.2, +3.7] | sample (200) | 200 |
| ROUGE-L | 33.4 | 31.5 | +1.9 \* | [+0.1, +3.9] | sample (200) | 200 |
| BLEU-1 | 30.6 | 28.4 | +2.2 \* | [+0.4, +4.2] | sample (200) | 200 |
| BLEU-4 | 8.8 | 6.6 | +2.2 \* | [+0.6, +4.1] | sample (200) | 200 |
| METEOR | 29.0 | 26.9 | +2.0 | [-0.0, +4.2] | sample (200) | 200 |
| BERTScore | 0.917 | 0.913 | +0.004 \* | [+0.002, +0.006] | sample (200) | 200 |
| Fluency | 4.70 | 4.58 | +0.12 \* | [+0.01, +0.21] | sample (200) | 200 |
| Adequacy | 1.49 | 1.35 | +0.14 \* | [+0.07, +0.21] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.31 | +0.02 \* | [+0.01, +0.03] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 21.0 | +1.5 | [-1.0, +4.0] | sample (200) | 200 |
| Obj named | 15.5 | 15.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Gen NLL | 0.63 | 0.64 | -0.01 | [-0.03, +0.01] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.33 | -0.17 \* | [-0.22, -0.12] | sample (200) | 200 |

**Oracle label reference (ref:oracle_label - ALL)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 49.7 | 34.1 | +15.6 \* | [+12.9, +18.3] | sample (200) | 200 |
| ROUGE-L | 48.5 | 33.4 | +15.1 \* | [+12.4, +18.0] | sample (200) | 200 |
| BLEU-1 | 44.0 | 30.6 | +13.4 \* | [+10.8, +15.9] | sample (200) | 200 |
| BLEU-4 | 15.4 | 8.8 | +6.7 \* | [+4.6, +8.8] | sample (200) | 200 |
| METEOR | 44.9 | 29.0 | +16.0 \* | [+13.0, +18.9] | sample (200) | 200 |
| BERTScore | 0.945 | 0.917 | +0.028 \* | [+0.024, +0.031] | sample (200) | 200 |
| Fluency | 4.68 | 4.70 | -0.01 | [-0.12, +0.09] | sample (200) | 200 |
| Adequacy | 2.62 | 1.49 | +1.14 \* | [+1.00, +1.26] | sample (200) | 200 |
| CLIPScore | 0.60 | 0.33 | +0.28 \* | [+0.25, +0.30] | sample (200) | 200 |
| Cap2Img@5 | 98.5 | 22.5 | +76.0 \* | [+70.0, +81.5] | sample (200) | 200 |
| Obj named | 100.0 | 15.5 | +84.5 \* | [+79.0, +89.5] | sample (200) | 200 |
| Obj named (alias) | 100.0 | 15.5 | +84.5 \* | [+79.0, +89.5] | sample (200) | 200 |
| Gen NLL | 0.60 | 0.63 | -0.02 | [-0.06, +0.01] | sample (200) | 200 |
| Ref NLL | 1.26 | 3.15 | -1.90 \* | [-2.05, -1.74] | sample (200) | 200 |

**Picture input before vs after EEG training, label system (img_final_label - all_final, same picture features)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 41.7 | 39.2 | +2.4 \* | [+0.1, +4.8] | sample (200) | 200 |
| ROUGE-L | 40.9 | 38.2 | +2.7 \* | [+0.2, +5.1] | sample (200) | 200 |
| BLEU-1 | 37.3 | 34.2 | +3.1 \* | [+0.8, +5.4] | sample (200) | 200 |
| BLEU-4 | 11.0 | 9.9 | +1.1 | [-0.7, +2.8] | sample (200) | 200 |
| METEOR | 37.7 | 33.8 | +3.9 \* | [+1.3, +6.5] | sample (200) | 200 |
| BERTScore | 0.925 | 0.923 | +0.002 | [-0.001, +0.004] | sample (200) | 200 |
| Fluency | 4.64 | 4.54 | +0.11 \* | [+0.01, +0.20] | sample (200) | 200 |
| Adequacy | 1.67 | 1.54 | +0.13 \* | [+0.05, +0.21] | sample (200) | 200 |
| CLIPScore | 0.38 | 0.35 | +0.03 \* | [+0.02, +0.04] | sample (200) | 200 |
| Cap2Img@5 | 35.0 | 26.5 | +8.5 \* | [+4.5, +12.5] | sample (200) | 200 |
| Obj named | 16.5 | 15.5 | +1.0 | [+0.0, +2.5] | sample (200) | 200 |
| Obj named (alias) | 16.5 | 15.5 | +1.0 | [+0.0, +2.5] | sample (200) | 200 |
| Gen NLL | 0.44 | 0.53 | -0.09 \* | [-0.11, -0.07] | sample (200) | 200 |
| Ref NLL | 2.77 | 2.92 | -0.15 \* | [-0.21, -0.10] | sample (200) | 200 |

**No-label system: EEG embedding contribution (eeg_final real - shuffled)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 28.9 | 25.9 | +3.0 \* | [+0.9, +5.2] | sample (200) | 200 |
| ROUGE-L | 27.6 | 25.0 | +2.7 \* | [+0.6, +4.7] | sample (200) | 200 |
| BLEU-1 | 26.0 | 23.1 | +2.9 \* | [+0.8, +5.0] | sample (200) | 200 |
| BLEU-4 | 5.1 | 4.5 | +0.5 | [-0.2, +1.3] | sample (200) | 200 |
| METEOR | 24.6 | 22.1 | +2.5 \* | [+0.3, +4.7] | sample (200) | 200 |
| BERTScore | 0.910 | 0.902 | +0.008 \* | [+0.005, +0.011] | sample (200) | 200 |
| Fluency | 4.88 | 4.86 | +0.01 | [-0.07, +0.10] | sample (200) | 200 |
| Adequacy | 1.18 | 1.04 | +0.13 \* | [+0.07, +0.19] | sample (200) | 200 |
| CLIPScore | 0.25 | 0.22 | +0.03 \* | [+0.01, +0.05] | sample (200) | 200 |
| Cap2Img@5 | 8.5 | 2.5 | +6.0 \* | [+1.5, +10.5] | sample (200) | 200 |
| Obj named | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.96 | 0.96 | +0.00 | [-0.04, +0.04] | sample (200) | 200 |
| Ref NLL | 2.01 | 2.51 | -0.50 \* | [-0.58, -0.42] | sample (200) | 200 |

**No-label system: real vs constant mean (eeg_final)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 28.9 | 35.4 | -6.5 \* | [-8.5, -4.5] | sample (200) | 200 |
| ROUGE-L | 27.6 | 33.4 | -5.7 \* | [-7.6, -3.8] | sample (200) | 200 |
| BLEU-1 | 26.0 | 31.6 | -5.7 \* | [-7.6, -3.7] | sample (200) | 200 |
| BLEU-4 | 5.1 | 6.4 | -1.4 \* | [-2.0, -0.7] | sample (200) | 200 |
| METEOR | 24.6 | 28.9 | -4.3 \* | [-6.4, -2.1] | sample (200) | 200 |
| BERTScore | 0.910 | 0.918 | -0.007 \* | [-0.010, -0.005] | sample (200) | 200 |
| Fluency | 4.88 | 4.67 | +0.20 \* | [+0.12, +0.28] | sample (200) | 200 |
| Adequacy | 1.18 | 1.17 | +0.01 | [-0.06, +0.07] | sample (200) | 200 |
| CLIPScore | 0.25 | 0.23 | +0.03 \* | [+0.01, +0.04] | sample (200) | 200 |
| Cap2Img@5 | 8.5 | 2.5 | +6.0 \* | [+2.0, +10.5] | sample (200) | 200 |
| Obj named | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Gen NLL | 0.96 | 1.24 | -0.28 \* | [-0.31, -0.25] | sample (200) | 200 |
| Ref NLL | 2.01 | 2.41 | -0.40 \* | [-0.47, -0.34] | sample (200) | 200 |

**No-label system: picture pre-training (eeg_final - eeg_final_nostage2)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 28.9 | 28.2 | +0.8 | [-1.2, +2.8] | sample (200) | 200 |
| ROUGE-L | 27.6 | 27.3 | +0.4 | [-1.7, +2.3] | sample (200) | 200 |
| BLEU-1 | 26.0 | 25.2 | +0.8 | [-1.3, +2.7] | sample (200) | 200 |
| BLEU-4 | 5.1 | 5.3 | -0.2 | [-1.0, +0.6] | sample (200) | 200 |
| METEOR | 24.6 | 24.8 | -0.2 | [-2.2, +1.7] | sample (200) | 200 |
| BERTScore | 0.910 | 0.909 | +0.001 | [-0.001, +0.003] | sample (200) | 200 |
| Fluency | 4.88 | 4.89 | -0.02 | [-0.09, +0.04] | sample (200) | 200 |
| Adequacy | 1.18 | 1.20 | -0.02 | [-0.09, +0.04] | sample (200) | 200 |
| CLIPScore | 0.25 | 0.26 | -0.00 | [-0.02, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 8.5 | 11.0 | -2.5 | [-7.5, +2.5] | sample (200) | 200 |
| Obj named | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Gen NLL | 0.96 | 1.06 | -0.10 \* | [-0.14, -0.06] | sample (200) | 200 |
| Ref NLL | 2.01 | 2.03 | -0.02 | [-0.06, +0.01] | sample (200) | 200 |

**Label-trained ALL vs independent no-label system (all_final ALL - eeg_final)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 34.1 | 28.9 | +5.2 \* | [+2.7, +7.6] | sample (200) | 200 |
| ROUGE-L | 33.4 | 27.6 | +5.7 \* | [+3.2, +8.2] | sample (200) | 200 |
| BLEU-1 | 30.6 | 26.0 | +4.7 \* | [+2.4, +6.9] | sample (200) | 200 |
| BLEU-4 | 8.8 | 5.1 | +3.7 \* | [+2.0, +5.5] | sample (200) | 200 |
| METEOR | 29.0 | 24.6 | +4.4 \* | [+1.8, +7.0] | sample (200) | 200 |
| BERTScore | 0.917 | 0.910 | +0.007 \* | [+0.004, +0.010] | sample (200) | 200 |
| Fluency | 4.70 | 4.88 | -0.17 \* | [-0.28, -0.08] | sample (200) | 200 |
| Adequacy | 1.49 | 1.18 | +0.32 \* | [+0.21, +0.43] | sample (200) | 200 |
| CLIPScore | 0.33 | 0.25 | +0.07 \* | [+0.05, +0.10] | sample (200) | 200 |
| Cap2Img@5 | 22.5 | 8.5 | +14.0 \* | [+7.5, +20.5] | sample (200) | 200 |
| Obj named | 15.5 | 0.0 | +15.5 \* | [+10.5, +21.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 0.0 | +15.5 \* | [+10.5, +21.0] | sample (200) | 200 |
| Gen NLL | 0.63 | 0.96 | -0.34 \* | [-0.37, -0.30] | sample (200) | 200 |
| Ref NLL | 3.15 | 2.01 | +1.14 \* | [+1.00, +1.28] | sample (200) | 200 |

**Inference ablation vs separately trained no-label system (all_final ONLY_EEG - eeg_final)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 23.9 | 28.9 | -5.0 \* | [-6.8, -3.2] | sample (200) | 200 |
| ROUGE-L | 21.4 | 27.6 | -6.3 \* | [-8.0, -4.5] | sample (200) | 200 |
| BLEU-1 | 19.5 | 26.0 | -6.4 \* | [-8.2, -4.7] | sample (200) | 200 |
| BLEU-4 | 3.2 | 5.1 | -1.9 \* | [-2.5, -1.4] | sample (200) | 200 |
| METEOR | 21.8 | 24.6 | -2.8 \* | [-4.7, -1.0] | sample (200) | 200 |
| BERTScore | 0.894 | 0.910 | -0.017 \* | [-0.019, -0.014] | sample (200) | 200 |
| Fluency | 4.91 | 4.88 | +0.03 | [-0.06, +0.12] | sample (200) | 200 |
| Adequacy | 1.03 | 1.18 | -0.14 \* | [-0.20, -0.09] | sample (200) | 200 |
| CLIPScore | 0.19 | 0.25 | -0.07 \* | [-0.09, -0.05] | sample (200) | 200 |
| Cap2Img@5 | 4.0 | 8.5 | -4.5 \* | [-8.5, -0.5] | sample (200) | 200 |
| Obj named | 0.5 | 0.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Obj named (alias) | 0.5 | 0.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Gen NLL | 1.15 | 0.96 | +0.18 \* | [+0.15, +0.22] | sample (200) | 200 |
| Ref NLL | 2.40 | 2.01 | +0.39 \* | [+0.33, +0.44] | sample (200) | 200 |

**Improvement A, no label (eeg_mid - eeg_final)** — not computed: "no rows for {'experiment': 'eeg_mid', 'system': 'eeg:real'}"

**Improvement A, label source only (all_final_labelmid ALL - all_final ALL)** — not computed: "no rows for {'experiment': 'all_final_labelmid', 'system': 'ALL'}"

**Improvement B, recentering with the clean adapter (frozen_recenter - frozen_direct)** — not computed: "no rows for {'experiment': 'frozen_recenter', 'system': 'eeg:real'}"

**Improvement B, recentering with the noise-trained adapter (frozen_noise_recenter - frozen_noise_direct)** — not computed: "no rows for {'experiment': 'frozen_noise_recenter', 'system': 'eeg:real'}"

**Improvement B, noise training with direct input (frozen_noise_direct - frozen_direct)** — not computed: "no rows for {'experiment': 'frozen_noise_direct', 'system': 'eeg:real'}"

**Improvement B combination vs EEG adaptation (frozen_noise_recenter - eeg_final)** — not computed: "no rows for {'experiment': 'frozen_noise_recenter', 'system': 'eeg:real'}"

## Split by whether the predicted label was right

Same captions as above, tabulated separately for test samples whose EEG-predicted label was right / wrong. For `ONLY_EEG` the label is not in the prompt; its two rows show how the same two sample groups fare without it.

### Protocol `b2t_v2`

| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k16 / all_final — label wrong | ALL | 169 | 30.1 | 29.4 | 27.1 | 6.0 | 25.0 | 0.911 | 4.70 | 1.23 | 0.28 | 8.3 | 0.0 | 0.0 | 0.63 | 3.51 | 131 |
| b2t_v2_k16 / all_final — label right | ALL | 31 | 55.7 | 55.3 | 49.8 | 23.7 | 50.6 | 0.950 | 4.71 | 2.90 | 0.62 | 100.0 | 100.0 | 100.0 | 0.62 | 1.19 | 31 |
| b2t_v2_k16 / all_final — label wrong | ONLY_OBJ | 169 | 5.7 | 5.0 | 4.1 | 0.8 | 11.1 | 0.862 | 4.83 | 1.06 | 0.31 | 5.9 | 0.0 | 0.0 | 0.17 | 8.00 | 37 |
| b2t_v2_k16 / all_final — label right | ONLY_OBJ | 31 | 13.5 | 12.1 | 9.5 | 1.8 | 22.6 | 0.883 | 4.84 | 2.61 | 0.53 | 64.5 | 64.5 | 64.5 | 0.19 | 5.99 | 23 |
| b2t_v2_k16 / all_final — label wrong | ONLY_EEG | 169 | 23.9 | 21.3 | 19.4 | 3.1 | 21.7 | 0.893 | 4.90 | 1.02 | 0.19 | 3.0 | 0.0 | 0.0 | 1.15 | 2.40 | 85 |
| b2t_v2_k16 / all_final — label right | ONLY_EEG | 31 | 24.2 | 22.1 | 20.3 | 3.4 | 22.5 | 0.899 | 4.94 | 1.10 | 0.18 | 9.7 | 3.2 | 3.2 | 1.10 | 2.37 | 26 |
| b2t_v2_k16 / all_final — label wrong | OBJ+RAND_EMB | 169 | 24.9 | 23.6 | 22.0 | 4.2 | 21.3 | 0.901 | 4.68 | 1.11 | 0.25 | 8.3 | 0.0 | 0.0 | 0.87 | 3.69 | 146 |
| b2t_v2_k16 / all_final — label right | OBJ+RAND_EMB | 31 | 39.3 | 38.6 | 35.3 | 7.4 | 36.4 | 0.929 | 4.39 | 2.48 | 0.59 | 96.8 | 100.0 | 100.0 | 0.88 | 1.57 | 31 |
| b2t_v2_k16 / all_final — label wrong | ALL:shuffled_vec_fixed_label | 169 | 29.9 | 29.2 | 26.4 | 5.2 | 24.9 | 0.910 | 4.79 | 1.19 | 0.27 | 10.1 | 0.0 | 0.0 | 0.60 | 3.59 | 136 |
| b2t_v2_k16 / all_final — label right | ALL:shuffled_vec_fixed_label | 31 | 45.7 | 45.7 | 40.3 | 11.2 | 43.1 | 0.941 | 4.68 | 2.45 | 0.58 | 93.5 | 100.0 | 100.0 | 0.61 | 1.35 | 31 |
| b2t_v2_k16 / all_final — label wrong | ALL:shuffled_joint | 169 | 26.6 | 26.3 | 23.3 | 4.8 | 22.9 | 0.903 | 4.76 | 1.07 | 0.23 | 3.6 | 0.0 | 0.0 | 0.62 | 3.97 | 134 |
| b2t_v2_k16 / all_final — label right | ALL:shuffled_joint | 31 | 24.5 | 23.7 | 21.1 | 4.3 | 21.1 | 0.902 | 4.71 | 1.03 | 0.22 | 0.0 | 0.0 | 0.0 | 0.64 | 4.03 | 29 |
| b2t_v2_k16 / all_final — label wrong | ALL:constant_mean_fixed_label | 169 | 29.5 | 28.6 | 25.9 | 5.4 | 24.0 | 0.908 | 4.61 | 1.14 | 0.26 | 7.1 | 0.0 | 0.0 | 0.64 | 3.69 | 59 |
| b2t_v2_k16 / all_final — label right | ALL:constant_mean_fixed_label | 31 | 48.2 | 47.3 | 42.0 | 12.9 | 42.8 | 0.941 | 4.45 | 2.52 | 0.58 | 96.8 | 96.8 | 96.8 | 0.64 | 1.32 | 31 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ALL | 169 | 32.3 | 31.7 | 28.4 | 6.2 | 27.5 | 0.913 | 4.67 | 1.23 | 0.27 | 8.3 | 0.0 | 0.0 | 0.57 | 3.20 | 121 |
| b2t_v2_k16 / all_final_nostage2 — label right | ALL | 31 | 56.1 | 56.1 | 49.3 | 19.8 | 50.3 | 0.951 | 4.61 | 2.87 | 0.61 | 100.0 | 100.0 | 100.0 | 0.53 | 1.16 | 31 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ONLY_OBJ | 169 | 5.7 | 5.0 | 4.1 | 0.8 | 11.1 | 0.862 | 4.83 | 1.06 | 0.31 | 5.9 | 0.0 | 0.0 | 0.17 | 8.00 | 37 |
| b2t_v2_k16 / all_final_nostage2 — label right | ONLY_OBJ | 31 | 13.5 | 12.1 | 9.5 | 1.8 | 22.6 | 0.883 | 4.84 | 2.61 | 0.53 | 64.5 | 64.5 | 64.5 | 0.19 | 5.99 | 23 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ONLY_EEG | 169 | 25.8 | 23.3 | 21.8 | 3.8 | 22.2 | 0.899 | 4.92 | 1.05 | 0.21 | 4.1 | 0.0 | 0.0 | 1.21 | 2.25 | 116 |
| b2t_v2_k16 / all_final_nostage2 — label right | ONLY_EEG | 31 | 27.1 | 23.7 | 24.0 | 3.8 | 21.3 | 0.902 | 5.00 | 1.00 | 0.22 | 6.5 | 3.2 | 3.2 | 1.13 | 2.16 | 26 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | OBJ+RAND_EMB | 169 | 28.5 | 28.0 | 25.3 | 5.3 | 25.0 | 0.908 | 4.73 | 1.17 | 0.27 | 7.1 | 0.0 | 0.0 | 0.66 | 3.21 | 116 |
| b2t_v2_k16 / all_final_nostage2 — label right | OBJ+RAND_EMB | 31 | 44.8 | 44.4 | 37.2 | 8.8 | 40.9 | 0.938 | 4.77 | 2.65 | 0.59 | 96.8 | 100.0 | 100.0 | 0.65 | 1.40 | 31 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ALL:shuffled_vec_fixed_label | 169 | 30.4 | 29.8 | 26.6 | 5.4 | 25.3 | 0.912 | 4.69 | 1.20 | 0.27 | 6.5 | 0.0 | 0.0 | 0.56 | 3.19 | 131 |
| b2t_v2_k16 / all_final_nostage2 — label right | ALL:shuffled_vec_fixed_label | 31 | 48.9 | 48.9 | 42.9 | 13.4 | 43.5 | 0.945 | 4.68 | 2.68 | 0.60 | 96.8 | 100.0 | 100.0 | 0.59 | 1.35 | 31 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ALL:shuffled_joint | 169 | 27.4 | 27.3 | 23.9 | 5.1 | 23.7 | 0.905 | 4.79 | 1.07 | 0.23 | 2.4 | 0.0 | 0.0 | 0.56 | 3.57 | 127 |
| b2t_v2_k16 / all_final_nostage2 — label right | ALL:shuffled_joint | 31 | 29.0 | 26.2 | 24.4 | 5.6 | 23.5 | 0.908 | 4.71 | 1.13 | 0.22 | 3.2 | 3.2 | 3.2 | 0.63 | 3.52 | 26 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ALL:constant_mean_fixed_label | 169 | 29.3 | 28.9 | 25.8 | 5.2 | 24.1 | 0.909 | 4.64 | 1.17 | 0.28 | 7.7 | 0.0 | 0.0 | 0.68 | 3.11 | 59 |
| b2t_v2_k16 / all_final_nostage2 — label right | ALL:constant_mean_fixed_label | 31 | 45.9 | 45.9 | 39.9 | 11.7 | 41.4 | 0.942 | 4.55 | 2.52 | 0.59 | 96.8 | 100.0 | 100.0 | 0.66 | 1.32 | 31 |
| b2t_v2_k16 / all_final — label wrong | ref:oracle_label (reference, not EEG) | 169 | 48.6 | 47.3 | 42.9 | 13.9 | 43.9 | 0.944 | 4.68 | 2.57 | 0.60 | 98.2 | 100.0 | 100.0 | 0.60 | 1.27 | 169 |
| b2t_v2_k16 / all_final — label right | ref:oracle_label (reference, not EEG) | 31 | 55.7 | 55.3 | 49.8 | 23.7 | 50.6 | 0.950 | 4.71 | 2.90 | 0.62 | 100.0 | 100.0 | 100.0 | 0.61 | 1.19 | 31 |
| b2t_v2_k16 / all_final_nostage2 — label wrong | ref:oracle_label (reference, not EEG) | 169 | 50.3 | 49.3 | 44.3 | 16.2 | 46.2 | 0.945 | 4.69 | 2.66 | 0.60 | 96.4 | 98.2 | 98.2 | 0.58 | 1.24 | 169 |
| b2t_v2_k16 / all_final_nostage2 — label right | ref:oracle_label (reference, not EEG) | 31 | 56.1 | 56.1 | 49.3 | 19.8 | 50.3 | 0.951 | 4.61 | 2.87 | 0.61 | 100.0 | 100.0 | 100.0 | 0.52 | 1.16 | 31 |

## Checks

- CLIPScore scaling: {"checked": true, "weight": 2.5, "n": 6800, "max_abs_error_scaled_once": 0.0, "scaled_once": true, "looks_scaled_twice": false, "cos_range": [-0.033624515105467365, 0.3579747668050858]}
- Paired intervals resample test conditions for fixed models; they do not cover training-seed or subject variance.
