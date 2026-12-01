# Evaluation protocol

1. Create one reproducible, stratified train/test split and reuse it across all four model/input combinations. Record the seed and split sizes.
2. Fit data-dependent preprocessing, compare the smaller feature subset, and tune Random Forest using only training folds. Use macro-F1 for validation and record the selection rationale.
3. Select the first-semester pipeline for the demo using validation results. Score all four configurations on the held-out students.
4. Report macro-F1, dropout precision and recall, and the selected model’s confusion matrix. Discuss one recurring error and compare training and validation scores to assess overfitting.
5. Compare both feature sets within each model to measure the added value of first-semester results. Compare models within each feature set to measure the impact of model choice.

## Held-out results

| Inputs | Model | Macro-F1 | Dropout precision | Dropout recall |
|---|---|---|---|---|
| Enrollment | Logistic Regression | 0.455 | 0.560 | 0.489 |
| Enrollment | Random Forest | 0.447 | 0.525 | 0.518 |
| Enrollment + semester one | Logistic Regression | 0.604 | 0.719 | 0.722 |
| Enrollment + semester one | Random Forest | 0.602 | 0.699 | 0.662 |

Document the split, preprocessing, hyperparameters, feature subset, and observed error patterns alongside these results. Interpret the scores as performance on recorded degree outcomes. Individual dropout dates are unavailable in the public dataset.

## Person B results

The frozen split contains 3,539 training and 885 held-out students. Five shuffled stratified folds (seed 42) selected forests by macro-F1 using training data only. Both selected 100 trees, unlimited depth, minimum leaf size 1 and max_features 0.5. The selected training CV scores are 0.459 and 0.620, respectively; selection makes them potentially optimistic.

| Inputs | Random Forest held-out macro-F1 | Dropout precision | Dropout recall | Accuracy |
|---|---:|---:|---:|---:|
| Enrollment | 0.447 | 0.525 | 0.518 | 0.560 |
| First semester | 0.602 | 0.699 | 0.662 | 0.704 |

Logistic Regression test macro-F1 is 0.455 and 0.604 respectively. The matched forest CV comparison (depth 10, leaf 5, sqrt features) rises from 0.413 to 0.510 with first-semester inputs. Separately tuned comparisons also reflect selection; differences between model families do not isolate nonlinearity. Macro-F1 treats classes equally; dropout precision and recall reveal false positive and false negative tradeoffs obscured by accuracy. The first-semester forest's Enrolled recall is 0.239; the cause is not established. Results describe recorded outcomes rather than dropout timing or causation.

## Predefined smaller feature subset

The smaller Logistic Regression subset retains all 18 enrollment inputs and adds
only first-semester approved-unit count and grade. These two fields summarize
academic progress and performance. Both configurations use the same fixed
classifier and five shuffled stratified training folds (seed 42). Preprocessing
fits inside each fold. The scores below are mean macro-F1 ± standard deviation
across folds.

| Inputs | Count | Training CV macro-F1 |
|---|---:|---:|
| Enrollment + approved units and grade | 20 | 0.591 ± 0.008 |
| Enrollment + all semester-one inputs | 24 | 0.615 ± 0.009 |

The full set scored 0.024 higher in training CV. The subset experiment did not
use the held-out students or change the four main configurations or demo model.

Reproduce with `PYTHONPATH=src python src/compare_feature_subset.py`.
