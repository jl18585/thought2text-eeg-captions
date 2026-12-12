# Stage 1 audit — sub-01

Created: 2026-11-22 23:21:47  
Result: **OK** — 30 pass, 0 fail, 3 warn, 0 skip

| Status | Check | Detail |
|---|---|---|
| ✅ PASS | [train] EEG file exists | /scratch/NETID/b2l/data/raw/things-eeg2/Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy |
| ✅ PASS | [train] EEG shape == (16540, 4, 63, 250) | got (16540, 4, 63, 250) |
| ✅ PASS | [train] all EEG values finite | non-finite = 0 |
| ✅ PASS | [train] no duplicated EEG conditions | duplicates = 0 |
| ✅ PASS | [train] ch_names length == 63 | got 63 |
| ⚠️ WARN | [train] times length == 250 | file lists 300 time points (-0.200..0.996 s) but the data has 250; this matches the 50 pre-stimulus samples having been cropped, so the data is taken to cover 0.000..0.996 s (inferred from counts, not stored in the file) |
| ✅ PASS | [test] EEG file exists | /scratch/NETID/b2l/data/raw/things-eeg2/Preprocessed_data_250Hz/sub-01/preprocessed_eeg_test.npy |
| ✅ PASS | [test] EEG shape == (200, 80, 63, 250) | got (200, 80, 63, 250) |
| ✅ PASS | [test] all EEG values finite | non-finite = 0 |
| ✅ PASS | [test] no duplicated EEG conditions | duplicates = 0 |
| ✅ PASS | [test] ch_names length == 63 | got 63 |
| ⚠️ WARN | [test] times length == 250 | file lists 300 time points (-0.200..0.996 s) but the data has 250; this matches the 50 pre-stimulus samples having been cropped, so the data is taken to cover 0.000..0.996 s (inferred from counts, not stored in the file) |
| ✅ PASS | SHA-256 matches source: preprocessed_eeg_training.npy | a6a023c7d8983690aba43f2eaf2e9982739bc0f51981e2e392cb89e014698237 |
| ✅ PASS | SHA-256 matches source: preprocessed_eeg_test.npy | 0489b80781c1a79afa2f952309af30c4a8c1396c5518cdb316b4f3b251a154b9 |
| ✅ PASS | train/test use identical channel order |  |
| ✅ PASS | [train] #images == n_train | got 16540 |
| ✅ PASS | [test] #images == n_test | got 200 |
| ✅ PASS | [train] #concepts == 1654 | got 1654 |
| ✅ PASS | [train] exactly 10 image(s) per concept | min 10, max 10 |
| ✅ PASS | [train] concept numbers are 1..1654 and contiguous | first [1, 2, 3], last [1652, 1653, 1654] |
| ✅ PASS | [train] file name prefix matches its concept | 0 mismatches, e.g. [] |
| ✅ PASS | [train] no duplicated image file names | duplicates = 0 |
| ✅ PASS | [train] images are grouped by concept in ascending order |  |
| ✅ PASS | [test] #concepts == 200 | got 200 |
| ✅ PASS | [test] exactly 1 image(s) per concept | min 1, max 1 |
| ✅ PASS | [test] concept numbers are 1..200 and contiguous | first [1, 2, 3], last [198, 199, 200] |
| ✅ PASS | [test] file name prefix matches its concept | 0 mismatches, e.g. [] |
| ✅ PASS | [test] no duplicated image file names | duplicates = 0 |
| ✅ PASS | [test] images are grouped by concept in ascending order |  |
| ✅ PASS | train/test concepts are disjoint (zero-shot test) | 0 shared, e.g. [] |
| ✅ PASS | [train] folder order == official image_metadata.npy order | len 16540 vs 16540; first mismatches at [] |
| ✅ PASS | [test] folder order == official image_metadata.npy order | len 200 vs 200; first mismatches at [] |
| ⚠️ WARN | EEG condition i <-> i-th sorted image (dataset convention) | Preprocessed EEG files carry no per-condition image IDs; the mapping follows the THINGS-EEG2 convention (OSF wiki). It is verified empirically later by the stage-5 shuffled/shift control. |

**eeg_train**: shape [16540, 4, 63, 250], dtype float64, mean -0.009951, std 1.123, times {'n': 300, 'first_s': -0.2, 'last_s': 0.996, 'sfreq_hz': 250.0, 'inferred_data_window_s': [0.0, 0.996]}

**eeg_test**: shape [200, 80, 63, 250], dtype float64, mean -0.009301, std 1.164, times {'n': 300, 'first_s': -0.2, 'last_s': 0.996, 'sfreq_hz': 250.0, 'inferred_data_window_s': [0.0, 0.996]}
