# Unified evaluation — tag `b2t_v2_k1`, sub-01, protocol `b2t_v2`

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
| b2t_v2_k1 / all_final | ALL | 200 | 35.2 | 34.6 | 30.9 | 7.9 | 30.8 | 0.918 | 4.67 | 1.45 | 0.32 | 23.0 | 15.5 | 15.5 | 0.55 | 3.15 | 140 |
| b2t_v2_k1 / all_final | ONLY_OBJ | 200 | 6.9 | 6.1 | 4.9 | 0.9 | 12.9 | 0.866 | 4.83 | 1.30 | 0.34 | 15.0 | 10.0 | 10.0 | 0.17 | 7.68 | 45 |
| b2t_v2_k1 / all_final | ONLY_EEG | 200 | 25.3 | 24.4 | 21.1 | 4.1 | 23.5 | 0.898 | 4.96 | 1.06 | 0.18 | 2.0 | 0.0 | 0.0 | 1.11 | 2.34 | 102 |
| b2t_v2_k1 / all_final | OBJ+RAND_EMB | 200 | 31.8 | 31.1 | 27.7 | 6.3 | 27.7 | 0.912 | 4.67 | 1.38 | 0.32 | 21.5 | 15.5 | 15.5 | 0.58 | 3.49 | 134 |
| b2t_v2_k1 / all_final_nostage2 | ALL | 200 | 32.8 | 31.7 | 29.4 | 7.5 | 29.0 | 0.914 | 4.82 | 1.44 | 0.31 | 21.5 | 15.0 | 15.0 | 0.59 | 3.09 | 153 |
| b2t_v2_k1 / all_final_nostage2 | ONLY_OBJ | 200 | 6.9 | 6.1 | 4.9 | 0.9 | 12.9 | 0.866 | 4.83 | 1.30 | 0.34 | 15.0 | 10.0 | 10.0 | 0.17 | 7.68 | 45 |
| b2t_v2_k1 / all_final_nostage2 | ONLY_EEG | 200 | 27.3 | 26.6 | 24.0 | 5.3 | 24.1 | 0.906 | 4.99 | 1.05 | 0.21 | 5.5 | 1.0 | 1.0 | 0.90 | 2.44 | 83 |
| b2t_v2_k1 / all_final_nostage2 | OBJ+RAND_EMB | 200 | 30.2 | 29.3 | 27.1 | 5.8 | 26.2 | 0.911 | 4.64 | 1.35 | 0.30 | 20.5 | 15.0 | 15.0 | 0.45 | 3.49 | 138 |

## Controls of the label systems (not in the paper)

`ALL:shuffled_vec_fixed_label` keeps every sample's own predicted label and swaps only the EEG vector; `ALL:shuffled_joint` swaps vector and label together; `ALL:constant_mean_fixed_label` gives every sample the training-mean vector.


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k1 / all_final | ALL:shuffled_vec_fixed_label | 200 | 33.4 | 32.6 | 29.3 | 6.9 | 28.7 | 0.915 | 4.73 | 1.45 | 0.32 | 22.5 | 15.5 | 15.5 | 0.57 | 3.22 | 142 |
| b2t_v2_k1 / all_final | ALL:shuffled_joint | 200 | 27.9 | 27.2 | 24.2 | 5.2 | 24.2 | 0.905 | 4.82 | 1.07 | 0.23 | 3.0 | 0.0 | 0.0 | 0.55 | 4.00 | 142 |
| b2t_v2_k1 / all_final | ALL:constant_mean_fixed_label | 200 | 33.3 | 32.6 | 29.1 | 6.7 | 27.6 | 0.917 | 4.61 | 1.43 | 0.32 | 22.5 | 15.5 | 15.5 | 0.64 | 3.22 | 71 |
| b2t_v2_k1 / all_final_nostage2 | ALL:shuffled_vec_fixed_label | 200 | 30.9 | 29.7 | 27.3 | 5.4 | 27.1 | 0.912 | 4.74 | 1.37 | 0.30 | 21.0 | 15.0 | 15.0 | 0.60 | 3.12 | 162 |
| b2t_v2_k1 / all_final_nostage2 | ALL:shuffled_joint | 200 | 25.4 | 24.5 | 22.4 | 4.4 | 22.2 | 0.900 | 4.83 | 1.04 | 0.22 | 1.0 | 0.0 | 0.0 | 0.59 | 3.91 | 147 |
| b2t_v2_k1 / all_final_nostage2 | ALL:constant_mean_fixed_label | 200 | 29.9 | 28.8 | 26.7 | 5.2 | 27.2 | 0.908 | 4.74 | 1.40 | 0.30 | 21.5 | 15.0 | 15.0 | 0.66 | 3.16 | 71 |

## Systems trained and run without a label (independent of the paper's ONLY_EEG)


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k1 / eeg_final | eeg:real | 200 | 27.3 | 26.3 | 23.9 | 4.8 | 24.1 | 0.908 | 4.86 | 1.17 | 0.25 | 7.5 | 0.0 | 0.0 | 1.04 | 2.07 | 118 |
| b2t_v2_k1 / eeg_final | eeg:shuffled_vec | 200 | 23.8 | 22.9 | 21.0 | 4.0 | 21.1 | 0.899 | 4.87 | 1.04 | 0.21 | 3.0 | 0.0 | 0.0 | 1.05 | 2.42 | 118 |
| b2t_v2_k1 / eeg_final | eeg:constant_mean | 200 | 31.2 | 30.9 | 28.6 | 5.9 | 27.6 | 0.911 | 4.88 | 1.15 | 0.25 | 2.5 | 0.5 | 0.5 | 1.05 | 2.26 | 1 |
| b2t_v2_k1 / eeg_final_nostage2 | eeg:real | 200 | 29.2 | 27.9 | 26.4 | 5.2 | 25.0 | 0.910 | 4.86 | 1.18 | 0.25 | 5.5 | 0.5 | 0.5 | 1.12 | 2.03 | 134 |
| b2t_v2_k1 / eeg_final_nostage2 | eeg:shuffled_vec | 200 | 25.0 | 23.9 | 22.6 | 4.2 | 21.1 | 0.901 | 4.88 | 1.04 | 0.21 | 1.5 | 0.0 | 0.0 | 1.12 | 2.43 | 135 |
| b2t_v2_k1 / eeg_final_nostage2 | eeg:constant_mean | 200 | 35.4 | 33.4 | 31.6 | 6.4 | 28.9 | 0.917 | 4.81 | 1.13 | 0.23 | 2.5 | 0.5 | 0.5 | 1.32 | 2.28 | 1 |

## References — not EEG results

These use the picture feature, the true label or the reference caption itself. `ref:image_feature` is an empirical reference for this adapter and LLM, not an upper bound.


| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k1 / all_final | ref:oracle_label (reference, not EEG) | 200 | 52.0 | 51.1 | 45.6 | 15.8 | 48.5 | 0.947 | 4.62 | 2.73 | 0.61 | 99.0 | 100.0 | 100.0 | 0.56 | 1.22 | 200 |
| b2t_v2_k1 / all_final | ref:image_feature (reference, not EEG) | 200 | 27.6 | 26.7 | 24.1 | 4.9 | 25.1 | 0.906 | 4.86 | 1.42 | 0.32 | 23.0 | 15.0 | 15.0 | 0.57 | 3.91 | 131 |
| b2t_v2_k1 / all_final_nostage2 | ref:oracle_label (reference, not EEG) | 200 | 50.0 | 49.3 | 44.4 | 15.0 | 47.0 | 0.943 | 4.67 | 2.69 | 0.60 | 97.0 | 98.5 | 98.5 | 0.58 | 1.30 | 200 |
| b2t_v2_k1 / all_final_nostage2 | ref:image_feature (reference, not EEG) | 200 | 31.3 | 30.2 | 27.6 | 5.9 | 27.8 | 0.912 | 4.74 | 1.39 | 0.30 | 22.0 | 15.0 | 15.0 | 0.61 | 3.28 | 159 |
| b2t_v2_k1 / eeg_final | ref:image_feature (reference, not EEG) | 200 | 24.8 | 23.0 | 21.0 | 4.2 | 22.2 | 0.899 | 4.56 | 1.16 | 0.29 | 5.5 | 0.5 | 0.5 | 1.23 | 2.45 | 138 |
| b2t_v2_k1 / eeg_final_nostage2 | ref:image_feature (reference, not EEG) | 200 | 28.4 | 27.9 | 25.4 | 5.1 | 25.8 | 0.909 | 4.85 | 1.22 | 0.28 | 11.0 | 0.5 | 0.5 | 1.00 | 1.91 | 106 |
| b2t_v2_k1 / img_final | ref:image_feature (reference, not EEG) | 200 | 43.0 | 41.9 | 38.2 | 11.0 | 39.1 | 0.933 | 4.81 | 2.17 | 0.49 | 79.0 | 22.5 | 22.5 | 0.60 | 1.55 | 198 |
| b2t_v2_k1 / img_final | ref:image_shuffled (reference, not EEG) | 200 | 25.0 | 24.6 | 22.2 | 5.1 | 22.7 | 0.901 | 4.89 | 1.06 | 0.22 | 2.0 | 0.0 | 0.0 | 0.60 | 3.39 | 198 |
| b2t_v2_k1 / img_final | ref:image_constant (reference, not EEG) | 200 | 35.4 | 35.3 | 28.4 | 6.1 | 27.8 | 0.920 | 4.72 | 1.14 | 0.28 | 2.5 | 0.5 | 0.5 | 0.75 | 3.03 | 1 |
| b2t_v2_k1 / img_final_label | ref:image_feature (reference, not EEG) | 200 | 39.9 | 39.3 | 35.8 | 10.5 | 35.7 | 0.921 | 4.75 | 1.54 | 0.34 | 25.0 | 15.5 | 15.5 | 0.46 | 2.97 | 182 |
| b2t_v2_k1 / img_final_label | ref:image_shuffled (reference, not EEG) | 200 | 31.1 | 30.8 | 27.1 | 6.4 | 28.0 | 0.914 | 4.61 | 1.44 | 0.31 | 20.5 | 15.5 | 15.5 | 0.47 | 3.49 | 180 |
| b2t_v2_k1 / img_final_label | ref:image_constant (reference, not EEG) | 200 | 37.6 | 36.8 | 32.9 | 8.6 | 31.9 | 0.922 | 4.57 | 1.46 | 0.31 | 21.0 | 15.0 | 15.0 | 0.45 | 3.26 | 71 |
| b2t_v2_k1 / anchor | anchor:reference_shuffled (reference, not EEG) | 200 | 22.8 | 22.4 | 20.1 | 4.1 | 21.4 | 0.899 | 4.79 | 1.08 | 0.21 | 2.5 | 0.0 | 0.0 | – | – | 200 |
| b2t_v2_k1 / anchor | anchor:reference (reference, not EEG) | 200 | 99.9 | 99.9 | 100.0 | 99.8 | 99.8 | 1.000 | 5.00 | 5.00 | 0.66 | 100.0 | 99.5 | 99.5 | – | – | 200 |

## Paired comparisons

**Paper ablation: EEG embedding on top of the label (ALL - ONLY_OBJ)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 6.9 | +28.2 \* | [+25.7, +30.9] | sample (200) | 200 |
| ROUGE-L | 34.6 | 6.1 | +28.4 \* | [+25.9, +31.0] | sample (200) | 200 |
| BLEU-1 | 30.9 | 4.9 | +26.0 \* | [+23.5, +28.5] | sample (200) | 200 |
| BLEU-4 | 7.9 | 0.9 | +7.0 \* | [+5.8, +8.5] | sample (200) | 200 |
| METEOR | 30.8 | 12.9 | +17.9 \* | [+15.2, +20.7] | sample (200) | 200 |
| BERTScore | 0.918 | 0.866 | +0.053 \* | [+0.049, +0.056] | sample (200) | 200 |
| Fluency | 4.67 | 4.83 | -0.16 \* | [-0.28, -0.04] | sample (200) | 200 |
| Adequacy | 1.45 | 1.30 | +0.14 \* | [+0.04, +0.25] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.34 | -0.02 \* | [-0.04, -0.01] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 15.0 | +8.0 \* | [+3.5, +13.0] | sample (200) | 200 |
| Obj named | 15.5 | 10.0 | +5.5 \* | [+2.5, +9.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 10.0 | +5.5 \* | [+2.5, +9.0] | sample (200) | 200 |
| Gen NLL | 0.55 | 0.17 | +0.38 \* | [+0.35, +0.41] | sample (200) | 200 |
| Ref NLL | 3.15 | 7.68 | -4.54 \* | [-4.71, -4.36] | sample (200) | 200 |

**Paper ablation: label on top of the EEG embedding (ALL - ONLY_EEG)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 25.3 | +9.8 \* | [+7.3, +12.4] | sample (200) | 200 |
| ROUGE-L | 34.6 | 24.4 | +10.2 \* | [+7.7, +12.7] | sample (200) | 200 |
| BLEU-1 | 30.9 | 21.1 | +9.8 \* | [+7.4, +12.3] | sample (200) | 200 |
| BLEU-4 | 7.9 | 4.1 | +3.9 \* | [+2.5, +5.4] | sample (200) | 200 |
| METEOR | 30.8 | 23.5 | +7.3 \* | [+4.5, +10.2] | sample (200) | 200 |
| BERTScore | 0.918 | 0.898 | +0.020 \* | [+0.017, +0.023] | sample (200) | 200 |
| Fluency | 4.67 | 4.96 | -0.28 \* | [-0.39, -0.19] | sample (200) | 200 |
| Adequacy | 1.45 | 1.06 | +0.38 \* | [+0.27, +0.50] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.18 | +0.14 \* | [+0.11, +0.16] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 2.0 | +21.0 \* | [+15.0, +27.0] | sample (200) | 200 |
| Obj named | 15.5 | 0.0 | +15.5 \* | [+10.5, +21.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 0.0 | +15.5 \* | [+10.5, +21.0] | sample (200) | 200 |
| Gen NLL | 0.55 | 1.11 | -0.56 \* | [-0.59, -0.53] | sample (200) | 200 |
| Ref NLL | 3.15 | 2.34 | +0.80 \* | [+0.64, +0.96] | sample (200) | 200 |

**Paper ablation: real vs random embedding with the label (ALL - OBJ+RAND_EMB)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 31.8 | +3.4 \* | [+1.2, +5.6] | sample (200) | 200 |
| ROUGE-L | 34.6 | 31.1 | +3.4 \* | [+1.3, +5.6] | sample (200) | 200 |
| BLEU-1 | 30.9 | 27.7 | +3.2 \* | [+1.2, +5.3] | sample (200) | 200 |
| BLEU-4 | 7.9 | 6.3 | +1.6 \* | [+0.3, +3.0] | sample (200) | 200 |
| METEOR | 30.8 | 27.7 | +3.1 \* | [+0.9, +5.4] | sample (200) | 200 |
| BERTScore | 0.918 | 0.912 | +0.006 \* | [+0.004, +0.008] | sample (200) | 200 |
| Fluency | 4.67 | 4.67 | +0.01 | [-0.10, +0.10] | sample (200) | 200 |
| Adequacy | 1.45 | 1.38 | +0.07 \* | [+0.01, +0.14] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.32 | -0.00 | [-0.01, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 21.5 | +1.5 | [-1.0, +4.5] | sample (200) | 200 |
| Obj named | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.55 | 0.58 | -0.03 \* | [-0.06, -0.00] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.49 | -0.35 \* | [-0.40, -0.29] | sample (200) | 200 |

**Paper ablation: picture pre-training (all_final ALL - all_final_nostage2 ALL)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 32.8 | +2.4 \* | [+0.4, +4.4] | sample (200) | 200 |
| ROUGE-L | 34.6 | 31.7 | +2.9 \* | [+0.9, +4.9] | sample (200) | 200 |
| BLEU-1 | 30.9 | 29.4 | +1.5 | [-0.4, +3.4] | sample (200) | 200 |
| BLEU-4 | 7.9 | 7.5 | +0.5 | [-0.8, +1.7] | sample (200) | 200 |
| METEOR | 30.8 | 29.0 | +1.8 | [-0.3, +3.8] | sample (200) | 200 |
| BERTScore | 0.918 | 0.914 | +0.004 \* | [+0.002, +0.006] | sample (200) | 200 |
| Fluency | 4.67 | 4.82 | -0.14 \* | [-0.25, -0.04] | sample (200) | 200 |
| Adequacy | 1.45 | 1.44 | +0.01 | [-0.07, +0.09] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.31 | +0.01 \* | [+0.00, +0.02] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 21.5 | +1.5 | [-1.0, +4.0] | sample (200) | 200 |
| Obj named | 15.5 | 15.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Gen NLL | 0.55 | 0.59 | -0.04 \* | [-0.06, -0.01] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.09 | +0.06 | [-0.02, +0.13] | sample (200) | 200 |

**Label fixed, only the EEG embedding shuffled (ALL - ALL:shuffled_vec_fixed_label)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 33.4 | +1.8 | [-0.2, +3.8] | sample (200) | 200 |
| ROUGE-L | 34.6 | 32.6 | +2.0 | [-0.1, +4.0] | sample (200) | 200 |
| BLEU-1 | 30.9 | 29.3 | +1.5 | [-0.4, +3.6] | sample (200) | 200 |
| BLEU-4 | 7.9 | 6.9 | +1.1 | [-0.3, +2.5] | sample (200) | 200 |
| METEOR | 30.8 | 28.7 | +2.2 \* | [+0.1, +4.2] | sample (200) | 200 |
| BERTScore | 0.918 | 0.915 | +0.003 \* | [+0.000, +0.005] | sample (200) | 200 |
| Fluency | 4.67 | 4.73 | -0.06 | [-0.15, +0.03] | sample (200) | 200 |
| Adequacy | 1.45 | 1.45 | +0.00 | [-0.07, +0.07] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.32 | -0.00 | [-0.01, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 22.5 | +0.5 | [-1.5, +2.5] | sample (200) | 200 |
| Obj named | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.55 | 0.57 | -0.02 | [-0.05, +0.01] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.22 | -0.07 \* | [-0.13, -0.02] | sample (200) | 200 |

**Label fixed, constant mean embedding (ALL - ALL:constant_mean_fixed_label)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 33.3 | +1.8 | [-0.3, +3.9] | sample (200) | 200 |
| ROUGE-L | 34.6 | 32.6 | +1.9 | [-0.2, +4.1] | sample (200) | 200 |
| BLEU-1 | 30.9 | 29.1 | +1.8 | [-0.2, +3.8] | sample (200) | 200 |
| BLEU-4 | 7.9 | 6.7 | +1.3 | [-0.0, +2.7] | sample (200) | 200 |
| METEOR | 30.8 | 27.6 | +3.2 \* | [+1.2, +5.2] | sample (200) | 200 |
| BERTScore | 0.918 | 0.917 | +0.001 | [-0.001, +0.003] | sample (200) | 200 |
| Fluency | 4.67 | 4.61 | +0.07 | [-0.01, +0.14] | sample (200) | 200 |
| Adequacy | 1.45 | 1.43 | +0.01 | [-0.05, +0.08] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.32 | +0.00 | [-0.01, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 22.5 | +0.5 | [-2.0, +3.0] | sample (200) | 200 |
| Obj named | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.5 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 0.55 | 0.64 | -0.08 \* | [-0.11, -0.06] | sample (200) | 200 |
| Ref NLL | 3.15 | 3.22 | -0.08 \* | [-0.12, -0.03] | sample (200) | 200 |

**Oracle label reference (ref:oracle_label - ALL)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 52.0 | 35.2 | +16.8 \* | [+14.2, +19.6] | sample (200) | 200 |
| ROUGE-L | 51.1 | 34.6 | +16.6 \* | [+13.9, +19.4] | sample (200) | 200 |
| BLEU-1 | 45.6 | 30.9 | +14.7 \* | [+12.2, +17.3] | sample (200) | 200 |
| BLEU-4 | 15.8 | 7.9 | +7.8 \* | [+5.8, +10.0] | sample (200) | 200 |
| METEOR | 48.5 | 30.8 | +17.7 \* | [+14.7, +20.8] | sample (200) | 200 |
| BERTScore | 0.947 | 0.918 | +0.029 \* | [+0.026, +0.032] | sample (200) | 200 |
| Fluency | 4.62 | 4.67 | -0.06 | [-0.17, +0.07] | sample (200) | 200 |
| Adequacy | 2.73 | 1.45 | +1.28 \* | [+1.14, +1.43] | sample (200) | 200 |
| CLIPScore | 0.61 | 0.32 | +0.29 \* | [+0.26, +0.31] | sample (200) | 200 |
| Cap2Img@5 | 99.0 | 23.0 | +76.0 \* | [+70.0, +82.0] | sample (200) | 200 |
| Obj named | 100.0 | 15.5 | +84.5 \* | [+79.0, +89.5] | sample (200) | 200 |
| Obj named (alias) | 100.0 | 15.5 | +84.5 \* | [+79.0, +89.5] | sample (200) | 200 |
| Gen NLL | 0.56 | 0.55 | +0.01 | [-0.02, +0.04] | sample (200) | 200 |
| Ref NLL | 1.22 | 3.15 | -1.93 \* | [-2.09, -1.77] | sample (200) | 200 |

**Picture input before vs after EEG training, label system (img_final_label - all_final, same picture features)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 39.9 | 27.6 | +12.3 \* | [+9.7, +14.9] | sample (200) | 200 |
| ROUGE-L | 39.3 | 26.7 | +12.6 \* | [+10.1, +15.1] | sample (200) | 200 |
| BLEU-1 | 35.8 | 24.1 | +11.7 \* | [+9.2, +14.2] | sample (200) | 200 |
| BLEU-4 | 10.5 | 4.9 | +5.6 \* | [+3.9, +7.5] | sample (200) | 200 |
| METEOR | 35.7 | 25.1 | +10.6 \* | [+7.9, +13.2] | sample (200) | 200 |
| BERTScore | 0.921 | 0.906 | +0.015 \* | [+0.013, +0.018] | sample (200) | 200 |
| Fluency | 4.75 | 4.86 | -0.10 \* | [-0.21, -0.01] | sample (200) | 200 |
| Adequacy | 1.54 | 1.42 | +0.12 \* | [+0.04, +0.21] | sample (200) | 200 |
| CLIPScore | 0.34 | 0.32 | +0.02 \* | [+0.01, +0.03] | sample (200) | 200 |
| Cap2Img@5 | 25.0 | 23.0 | +2.0 | [-1.5, +5.5] | sample (200) | 200 |
| Obj named | 15.5 | 15.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 15.0 | +0.5 | [+0.0, +1.5] | sample (200) | 200 |
| Gen NLL | 0.46 | 0.57 | -0.12 \* | [-0.14, -0.09] | sample (200) | 200 |
| Ref NLL | 2.97 | 3.91 | -0.94 \* | [-1.04, -0.84] | sample (200) | 200 |

**No-label system: EEG embedding contribution (eeg_final real - shuffled)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 27.3 | 23.8 | +3.5 \* | [+1.3, +5.7] | sample (200) | 200 |
| ROUGE-L | 26.3 | 22.9 | +3.4 \* | [+1.2, +5.4] | sample (200) | 200 |
| BLEU-1 | 23.9 | 21.0 | +2.9 \* | [+0.9, +4.9] | sample (200) | 200 |
| BLEU-4 | 4.8 | 4.0 | +0.8 \* | [+0.0, +1.6] | sample (200) | 200 |
| METEOR | 24.1 | 21.1 | +3.0 \* | [+0.9, +5.1] | sample (200) | 200 |
| BERTScore | 0.908 | 0.899 | +0.009 \* | [+0.006, +0.012] | sample (200) | 200 |
| Fluency | 4.86 | 4.87 | -0.01 | [-0.07, +0.07] | sample (200) | 200 |
| Adequacy | 1.17 | 1.04 | +0.12 \* | [+0.06, +0.20] | sample (200) | 200 |
| CLIPScore | 0.25 | 0.21 | +0.04 \* | [+0.02, +0.06] | sample (200) | 200 |
| Cap2Img@5 | 7.5 | 3.0 | +4.5 \* | [+0.5, +8.5] | sample (200) | 200 |
| Obj named | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 1.04 | 1.05 | -0.00 | [-0.05, +0.05] | sample (200) | 200 |
| Ref NLL | 2.07 | 2.42 | -0.35 \* | [-0.41, -0.30] | sample (200) | 200 |

**No-label system: real vs constant mean (eeg_final)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 27.3 | 31.2 | -3.9 \* | [-5.7, -2.0] | sample (200) | 200 |
| ROUGE-L | 26.3 | 30.9 | -4.6 \* | [-6.4, -2.8] | sample (200) | 200 |
| BLEU-1 | 23.9 | 28.6 | -4.7 \* | [-6.5, -3.0] | sample (200) | 200 |
| BLEU-4 | 4.8 | 5.9 | -1.1 \* | [-1.7, -0.3] | sample (200) | 200 |
| METEOR | 24.1 | 27.6 | -3.5 \* | [-5.3, -1.6] | sample (200) | 200 |
| BERTScore | 0.908 | 0.911 | -0.004 \* | [-0.006, -0.001] | sample (200) | 200 |
| Fluency | 4.86 | 4.88 | -0.03 | [-0.09, +0.03] | sample (200) | 200 |
| Adequacy | 1.17 | 1.15 | +0.01 | [-0.05, +0.08] | sample (200) | 200 |
| CLIPScore | 0.25 | 0.25 | +0.00 | [-0.01, +0.01] | sample (200) | 200 |
| Cap2Img@5 | 7.5 | 2.5 | +5.0 \* | [+1.0, +9.0] | sample (200) | 200 |
| Obj named | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Gen NLL | 1.04 | 1.05 | -0.00 | [-0.03, +0.03] | sample (200) | 200 |
| Ref NLL | 2.07 | 2.26 | -0.19 \* | [-0.23, -0.15] | sample (200) | 200 |

**No-label system: picture pre-training (eeg_final - eeg_final_nostage2)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 27.3 | 29.2 | -1.8 \* | [-3.8, -0.0] | sample (200) | 200 |
| ROUGE-L | 26.3 | 27.9 | -1.6 | [-3.5, +0.1] | sample (200) | 200 |
| BLEU-1 | 23.9 | 26.4 | -2.5 \* | [-4.3, -0.8] | sample (200) | 200 |
| BLEU-4 | 4.8 | 5.2 | -0.4 | [-1.3, +0.5] | sample (200) | 200 |
| METEOR | 24.1 | 25.0 | -0.9 | [-2.9, +1.1] | sample (200) | 200 |
| BERTScore | 0.908 | 0.910 | -0.002 | [-0.004, +0.001] | sample (200) | 200 |
| Fluency | 4.86 | 4.86 | +0.00 | [-0.06, +0.06] | sample (200) | 200 |
| Adequacy | 1.17 | 1.18 | -0.01 | [-0.08, +0.05] | sample (200) | 200 |
| CLIPScore | 0.25 | 0.25 | +0.00 | [-0.01, +0.02] | sample (200) | 200 |
| Cap2Img@5 | 7.5 | 5.5 | +2.0 | [-2.0, +6.0] | sample (200) | 200 |
| Obj named | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.5 | -0.5 | [-1.5, +0.0] | sample (200) | 200 |
| Gen NLL | 1.04 | 1.12 | -0.07 \* | [-0.11, -0.03] | sample (200) | 200 |
| Ref NLL | 2.07 | 2.03 | +0.05 \* | [+0.02, +0.07] | sample (200) | 200 |

**Label-trained ALL vs independent no-label system (all_final ALL - eeg_final)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 35.2 | 27.3 | +7.8 \* | [+5.4, +10.4] | sample (200) | 200 |
| ROUGE-L | 34.6 | 26.3 | +8.3 \* | [+5.8, +10.8] | sample (200) | 200 |
| BLEU-1 | 30.9 | 23.9 | +6.9 \* | [+4.7, +9.3] | sample (200) | 200 |
| BLEU-4 | 7.9 | 4.8 | +3.1 \* | [+1.8, +4.7] | sample (200) | 200 |
| METEOR | 30.8 | 24.1 | +6.7 \* | [+4.2, +9.3] | sample (200) | 200 |
| BERTScore | 0.918 | 0.908 | +0.010 \* | [+0.007, +0.013] | sample (200) | 200 |
| Fluency | 4.67 | 4.86 | -0.19 \* | [-0.29, -0.10] | sample (200) | 200 |
| Adequacy | 1.45 | 1.17 | +0.28 \* | [+0.17, +0.40] | sample (200) | 200 |
| CLIPScore | 0.32 | 0.25 | +0.07 \* | [+0.05, +0.10] | sample (200) | 200 |
| Cap2Img@5 | 23.0 | 7.5 | +15.5 \* | [+9.0, +22.0] | sample (200) | 200 |
| Obj named | 15.5 | 0.0 | +15.5 \* | [+10.5, +21.0] | sample (200) | 200 |
| Obj named (alias) | 15.5 | 0.0 | +15.5 \* | [+10.5, +21.0] | sample (200) | 200 |
| Gen NLL | 0.55 | 1.04 | -0.49 \* | [-0.53, -0.45] | sample (200) | 200 |
| Ref NLL | 3.15 | 2.07 | +1.08 \* | [+0.92, +1.22] | sample (200) | 200 |

**Inference ablation vs separately trained no-label system (all_final ONLY_EEG - eeg_final)**

| metric | A | B | A − B | 95% CI | unit | n |
|---|---|---|---|---|---|---|
| ROUGE-1 | 25.3 | 27.3 | -2.0 \* | [-3.9, -0.1] | sample (200) | 200 |
| ROUGE-L | 24.4 | 26.3 | -1.9 \* | [-3.8, -0.1] | sample (200) | 200 |
| BLEU-1 | 21.1 | 23.9 | -2.8 \* | [-4.7, -1.0] | sample (200) | 200 |
| BLEU-4 | 4.1 | 4.8 | -0.7 | [-1.5, +0.1] | sample (200) | 200 |
| METEOR | 23.5 | 24.1 | -0.6 | [-2.7, +1.4] | sample (200) | 200 |
| BERTScore | 0.898 | 0.908 | -0.010 \* | [-0.013, -0.007] | sample (200) | 200 |
| Fluency | 4.96 | 4.86 | +0.10 \* | [+0.04, +0.16] | sample (200) | 200 |
| Adequacy | 1.06 | 1.17 | -0.10 \* | [-0.17, -0.04] | sample (200) | 200 |
| CLIPScore | 0.18 | 0.25 | -0.06 \* | [-0.08, -0.05] | sample (200) | 200 |
| Cap2Img@5 | 2.0 | 7.5 | -5.5 \* | [-9.5, -1.5] | sample (200) | 200 |
| Obj named | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Obj named (alias) | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | sample (200) | 200 |
| Gen NLL | 1.11 | 1.04 | +0.07 \* | [+0.03, +0.11] | sample (200) | 200 |
| Ref NLL | 2.34 | 2.07 | +0.27 \* | [+0.23, +0.31] | sample (200) | 200 |

**Fidelity check: loss scope (all_final_t2tloss ALL - all_final ALL)** — not computed: "no rows for {'experiment': 'all_final_t2tloss', 'system': 'ALL'}"

## Split by whether the predicted label was right

Same captions as above, tabulated separately for test samples whose EEG-predicted label was right / wrong. For `ONLY_EEG` the label is not in the prompt; its two rows show how the same two sample groups fare without it.

### Protocol `b2t_v2`

| tag / experiment | system | n | ROUGE-1 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Fluency | Adequacy | CLIPScore | Cap2Img@5 | Obj named | Obj named (alias) | Gen NLL | Ref NLL | unique captions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2t_v2_k1 / all_final — label wrong | ALL | 169 | 31.5 | 30.9 | 27.6 | 6.1 | 27.2 | 0.912 | 4.68 | 1.19 | 0.27 | 9.5 | 0.0 | 0.0 | 0.56 | 3.51 | 117 |
| b2t_v2_k1 / all_final — label right | ALL | 31 | 55.1 | 54.3 | 48.9 | 18.1 | 50.5 | 0.949 | 4.61 | 2.84 | 0.59 | 96.8 | 100.0 | 100.0 | 0.50 | 1.17 | 31 |
| b2t_v2_k1 / all_final — label wrong | ONLY_OBJ | 169 | 5.7 | 5.0 | 4.1 | 0.8 | 11.1 | 0.862 | 4.83 | 1.07 | 0.31 | 5.9 | 0.0 | 0.0 | 0.17 | 8.00 | 37 |
| b2t_v2_k1 / all_final — label right | ONLY_OBJ | 31 | 13.5 | 12.1 | 9.5 | 1.8 | 22.6 | 0.883 | 4.84 | 2.61 | 0.53 | 64.5 | 64.5 | 64.5 | 0.19 | 5.99 | 23 |
| b2t_v2_k1 / all_final — label wrong | ONLY_EEG | 169 | 24.9 | 24.0 | 20.6 | 4.0 | 23.2 | 0.897 | 4.95 | 1.07 | 0.19 | 2.4 | 0.0 | 0.0 | 1.12 | 2.34 | 89 |
| b2t_v2_k1 / all_final — label right | ONLY_EEG | 31 | 27.8 | 26.7 | 23.6 | 4.7 | 25.3 | 0.901 | 4.97 | 1.06 | 0.18 | 0.0 | 0.0 | 0.0 | 1.08 | 2.35 | 29 |
| b2t_v2_k1 / all_final — label wrong | OBJ+RAND_EMB | 169 | 29.2 | 28.5 | 25.6 | 5.0 | 24.9 | 0.908 | 4.69 | 1.15 | 0.27 | 7.1 | 0.0 | 0.0 | 0.58 | 3.88 | 112 |
| b2t_v2_k1 / all_final — label right | OBJ+RAND_EMB | 31 | 45.6 | 45.6 | 39.2 | 13.4 | 43.3 | 0.939 | 4.52 | 2.61 | 0.59 | 100.0 | 100.0 | 100.0 | 0.60 | 1.38 | 31 |
| b2t_v2_k1 / all_final — label wrong | ALL:shuffled_vec_fixed_label | 169 | 30.7 | 29.8 | 27.2 | 5.3 | 25.7 | 0.910 | 4.75 | 1.20 | 0.27 | 8.9 | 0.0 | 0.0 | 0.57 | 3.57 | 122 |
| b2t_v2_k1 / all_final — label right | ALL:shuffled_vec_fixed_label | 31 | 47.9 | 47.9 | 41.2 | 15.4 | 44.8 | 0.944 | 4.61 | 2.81 | 0.59 | 96.8 | 100.0 | 100.0 | 0.59 | 1.31 | 31 |
| b2t_v2_k1 / all_final — label wrong | ALL:shuffled_joint | 169 | 27.8 | 27.3 | 24.1 | 5.1 | 24.0 | 0.905 | 4.83 | 1.07 | 0.23 | 3.6 | 0.0 | 0.0 | 0.54 | 4.01 | 123 |
| b2t_v2_k1 / all_final — label right | ALL:shuffled_joint | 31 | 28.5 | 26.9 | 24.7 | 5.8 | 25.6 | 0.908 | 4.71 | 1.13 | 0.21 | 0.0 | 0.0 | 0.0 | 0.59 | 3.93 | 28 |
| b2t_v2_k1 / all_final — label wrong | ALL:constant_mean_fixed_label | 169 | 30.4 | 29.6 | 26.8 | 5.2 | 24.5 | 0.912 | 4.62 | 1.20 | 0.27 | 8.9 | 0.0 | 0.0 | 0.64 | 3.58 | 59 |
| b2t_v2_k1 / all_final — label right | ALL:constant_mean_fixed_label | 31 | 49.2 | 49.2 | 41.4 | 14.7 | 44.2 | 0.945 | 4.55 | 2.68 | 0.59 | 96.8 | 100.0 | 100.0 | 0.63 | 1.31 | 31 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ALL | 169 | 29.1 | 27.9 | 26.1 | 5.6 | 25.1 | 0.908 | 4.85 | 1.17 | 0.26 | 7.7 | 0.0 | 0.0 | 0.60 | 3.42 | 131 |
| b2t_v2_k1 / all_final_nostage2 — label right | ALL | 31 | 52.5 | 52.2 | 47.4 | 17.5 | 50.2 | 0.947 | 4.65 | 2.87 | 0.59 | 96.8 | 96.8 | 96.8 | 0.53 | 1.29 | 31 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ONLY_OBJ | 169 | 5.7 | 5.0 | 4.1 | 0.8 | 11.1 | 0.862 | 4.83 | 1.07 | 0.31 | 5.9 | 0.0 | 0.0 | 0.17 | 8.00 | 37 |
| b2t_v2_k1 / all_final_nostage2 — label right | ONLY_OBJ | 31 | 13.5 | 12.1 | 9.5 | 1.8 | 22.6 | 0.883 | 4.84 | 2.61 | 0.53 | 64.5 | 64.5 | 64.5 | 0.19 | 5.99 | 23 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ONLY_EEG | 169 | 27.3 | 26.5 | 24.1 | 5.3 | 24.4 | 0.905 | 4.99 | 1.05 | 0.20 | 4.7 | 0.6 | 0.6 | 0.91 | 2.44 | 73 |
| b2t_v2_k1 / all_final_nostage2 — label right | ONLY_EEG | 31 | 27.5 | 26.7 | 23.6 | 5.3 | 22.3 | 0.911 | 5.00 | 1.06 | 0.23 | 9.7 | 3.2 | 3.2 | 0.85 | 2.42 | 20 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | OBJ+RAND_EMB | 169 | 27.4 | 26.5 | 24.6 | 4.7 | 23.2 | 0.906 | 4.65 | 1.12 | 0.25 | 6.5 | 0.0 | 0.0 | 0.45 | 3.83 | 115 |
| b2t_v2_k1 / all_final_nostage2 — label right | OBJ+RAND_EMB | 31 | 45.5 | 44.7 | 40.5 | 12.0 | 42.1 | 0.938 | 4.58 | 2.65 | 0.58 | 96.8 | 96.8 | 96.8 | 0.46 | 1.64 | 31 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ALL:shuffled_vec_fixed_label | 169 | 28.5 | 27.4 | 25.1 | 4.6 | 24.5 | 0.907 | 4.76 | 1.16 | 0.26 | 7.1 | 0.0 | 0.0 | 0.60 | 3.43 | 140 |
| b2t_v2_k1 / all_final_nostage2 — label right | ALL:shuffled_vec_fixed_label | 31 | 43.8 | 42.7 | 39.0 | 9.7 | 40.9 | 0.938 | 4.65 | 2.52 | 0.57 | 96.8 | 96.8 | 96.8 | 0.59 | 1.47 | 31 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ALL:shuffled_joint | 169 | 25.1 | 24.3 | 22.2 | 4.4 | 22.0 | 0.900 | 4.85 | 1.03 | 0.22 | 0.6 | 0.0 | 0.0 | 0.59 | 3.88 | 128 |
| b2t_v2_k1 / all_final_nostage2 — label right | ALL:shuffled_joint | 31 | 27.2 | 25.4 | 23.9 | 4.6 | 23.2 | 0.901 | 4.77 | 1.10 | 0.19 | 3.2 | 0.0 | 0.0 | 0.57 | 4.05 | 26 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ALL:constant_mean_fixed_label | 169 | 26.9 | 25.9 | 24.3 | 4.4 | 24.4 | 0.903 | 4.78 | 1.17 | 0.25 | 7.7 | 0.0 | 0.0 | 0.66 | 3.48 | 59 |
| b2t_v2_k1 / all_final_nostage2 — label right | ALL:constant_mean_fixed_label | 31 | 45.9 | 44.8 | 40.1 | 9.4 | 42.2 | 0.933 | 4.48 | 2.61 | 0.57 | 96.8 | 96.8 | 96.8 | 0.67 | 1.42 | 31 |
| b2t_v2_k1 / all_final — label wrong | ref:oracle_label (reference, not EEG) | 169 | 51.3 | 50.4 | 44.9 | 15.3 | 48.0 | 0.946 | 4.62 | 2.70 | 0.61 | 99.4 | 100.0 | 100.0 | 0.57 | 1.22 | 169 |
| b2t_v2_k1 / all_final — label right | ref:oracle_label (reference, not EEG) | 31 | 55.6 | 55.2 | 49.2 | 18.4 | 51.4 | 0.950 | 4.58 | 2.84 | 0.59 | 96.8 | 100.0 | 100.0 | 0.50 | 1.17 | 31 |
| b2t_v2_k1 / all_final_nostage2 — label wrong | ref:oracle_label (reference, not EEG) | 169 | 49.6 | 48.8 | 43.9 | 14.5 | 46.3 | 0.942 | 4.67 | 2.65 | 0.60 | 97.0 | 98.8 | 98.8 | 0.59 | 1.30 | 169 |
| b2t_v2_k1 / all_final_nostage2 — label right | ref:oracle_label (reference, not EEG) | 31 | 52.5 | 52.2 | 47.3 | 17.2 | 50.4 | 0.948 | 4.65 | 2.90 | 0.59 | 96.8 | 96.8 | 96.8 | 0.53 | 1.30 | 31 |

## Checks

- CLIPScore scaling: {"checked": true, "weight": 2.5, "n": 6800, "max_abs_error_scaled_once": 0.0, "scaled_once": true, "looks_scaled_twice": false, "cos_range": [-0.05412809506181214, 0.35797472866326757]}
- Paired intervals resample test conditions for fixed models; they do not cover training-seed or subject variance.
