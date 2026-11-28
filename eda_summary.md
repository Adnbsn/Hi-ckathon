# EDA summary — Hi!ckathon #7

_Generated on 2026-11-28 14:25 — MAX_ROWS=None, TRAIN_FRAC=0.2, BASELINE_N=50000, SEED=2026_

## 1. Inventory
- Missing files: ['dictionnaire_thematiques_parlement.xlsx'].
- x_train_final.csv: 218 columns.
- x_test_final.csv: 218 columns.
- x_Italia.csv: 216 columns.
- sample_x_test.csv: 218 columns.
- train: targets present = []; text_en present = False; missing families = ['E', 'I']; columns not in dictionary = ['id', 'clean_text', 'date', 'source'].
- test: targets present = []; text_en present = False; missing families = ['E', 'I']; columns not in dictionary = ['id', 'clean_text', 'date', 'source'].
- italia: targets present = []; text_en present = False; missing families = ['E', 'I']; columns not in dictionary = ['clean_text', 'date'].
- sample: targets present = []; text_en present = False; missing families = ['E', 'I']; columns not in dictionary = ['id', 'clean_text', 'date', 'source'].
- 214 usable features (present in the test set), of which 60 NRC (families B+H). 0 features present in the training set but not in the test set (unusable at inference).

## 2. Loading
- train: 869,896 rows read in 11.1 s; sample 174,365 rows; memory light 49.6 MB, sample 229.1 MB.
- test: 372,812 rows read in 4.7 s; sample 75,120 rows; memory light 21.3 MB, sample 99.3 MB.
- italia: 438,394 rows read in 5.1 s; sample 88,299 rows; memory light 21.0 MB, sample 112.5 MB.
- sample: 10,000 rows read in 0.2 s; sample 10,000 rows; memory light 0.5 MB, sample 13.1 MB.
- ⚠️ No target in x_train_final.csv and none of ['y_train.csv', 'y_train_final.csv', 'y_train_valence_arousal.csv'] found: sections 3, 6-9 and 12 are limited.

## 3. Targets
- Targets unavailable (no training targets): section skipped.

## 4. Quality
- train: 0 columns with NaN (max 0.0% for log_n_characters); 0 constant []; 0 infinite values.
- train: missing meta values (sample) = {'date': 0, 'source': 0, 'empty_clean_text': 0}.
- test: 0 columns with NaN (max 0.0% for log_n_characters); 0 constant []; 0 infinite values.
- test: missing meta values (sample) = {'date': 0, 'source': 0, 'empty_clean_text': 0}.
- italia: 0 columns with NaN (max 0.0% for log_n_characters); 6 constant ['interruption_cue_present', 'native_uncertainty_density', 'native_certainty_density', 'native_applause_cue', 'native_laughter_cue', 'native_interruption_cue']; 0 infinite values.
- italia: missing meta values (sample) = {'date': 40, 'empty_clean_text': 0}.
- sample: 0 columns with NaN (max 0.0% for log_n_characters); 0 constant []; 0 infinite values.
- sample: missing meta values (sample) = {'date': 0, 'source': 0, 'empty_clean_text': 0}.

## 5. Train vs test
- train: dates 1988-11-22 → 2026-06-17, id 0 → 869895, sources {'assemblee': 0.25, 'senat': 0.25, 'uk_commons': 0.25, 'us_congress': 0.25}.
- train: Spearman(id, date) overall=-0.244, per source={'assemblee': 0.582, 'senat': 1.0, 'uk_commons': 1.0, 'us_congress': 1.0}.
- test: dates 1988-11-22 → 2026-06-17, id 869896 → 1242707, sources {'assemblee': 0.25, 'senat': 0.25, 'uk_commons': 0.25, 'us_congress': 0.25}.
- test: Spearman(id, date) overall=-0.244, per source={'assemblee': 0.581, 'senat': 1.0, 'uk_commons': 1.0, 'us_congress': 1.0}.
- italia: dates 2006-04-28 → 2022-09-28, id None → None, sources n/a.
- sample: dates 1988-11-22 → 2026-06-03, id 31 → 869721, sources {'assemblee': 0.244, 'senat': 0.25, 'uk_commons': 0.261, 'us_congress': 0.245}.
- sample: Spearman(id, date) overall=-0.244, per source={'assemblee': 0.574, 'senat': 1.0, 'uk_commons': 1.0, 'us_congress': 1.0}.
- Adversarial train vs test: AUC features=0.610±0.002; features+year=0.609±0.002.
- train vs test: largest SMD = glove_mean_31 (+0.16).
- Adversarial test vs italia: AUC features=1.000±0.000; features+year=1.000±0.000.
- test vs italia: largest SMD = median_word_length (+0.82).

## 6. Length
- train: median 203 characters; <50 chars = 23.0%; <20 chars = 5.1%; >2000 chars = 1.6%.
- test: median 215 characters; <50 chars = 20.8%; <20 chars = 7.7%; >2000 chars = 1.6%.
- italia: median 109 characters; <50 chars = 23.9%; <20 chars = 12.1%; >2000 chars = 2.0%.
- sample: median 200 characters; <50 chars = 23.5%; <20 chars = 5.3%; >2000 chars = 1.6%.

## 8. Correlations
- No training targets: section skipped.

## 9. Baselines
- No training targets: section skipped.

## 10. Duplicates
- train: 21.5% of rows have a text that appears several times; 18,197 distinct duplicated texts.
- test: 19.6% of rows have a text that appears several times; 8,032 distinct duplicated texts.
- italia: 34.3% of rows have a text that appears several times; 14,797 distinct duplicated texts.
- sample: 11.5% of rows have a text that appears several times; 167 distinct duplicated texts.
- 0.1% of test rows have a text identical to a training text.
- sample_x_test: 100.0% of its ids are in the training set; same text for 100.0% of them.

## 11. Italy
- 438,394 rows, 216 columns; targets present = []; id present = False; source present = False; dates 2006-04-28 → 2022-09-28.
- KS vs train: {'nrc_V_mean': 0.09, 'nrc_A_mean': 0.099, 'nrc_word_coverage': 0.112, 'nrc_hit_count_log': 0.137, 'log_n_characters': 0.114, 'exclamation_density': 0.066}.
- Years covered: 2006–2022, most frequent year 2015 (43,115 rows).

## 12. Examples
- No training targets: section skipped.

## 13. Submission
- y_test_zero.csv: 372,812 rows, columns ['id', 'valence_chunks_weighted_mean', 'arousal_chunks_weighted_mean'], non-zero values = 0.
- y_test_sample_valence.csv: 372,812 rows, columns ['id', 'valence_chunks_weighted_mean', 'arousal_chunks_weighted_mean'], non-zero values = 0.
- y_test_sample_arousal.csv: 372,812 rows, columns ['id', 'valence_chunks_weighted_mean', 'arousal_chunks_weighted_mean'], non-zero values = 0.
- y_test_sample_valence.csv identical to y_test_zero.csv: True.
- y_test_sample_arousal.csv identical to y_test_zero.csv: True.
- test ids unique: True; same ids as y_test_zero (as a set): True; same order: True (MAX_ROWS=None).
