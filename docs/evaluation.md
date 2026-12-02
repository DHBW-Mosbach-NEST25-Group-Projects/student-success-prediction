# Evaluation protocol and results

## Design

The project predicts the retrospective recorded outcome `Dropout`, `Enrolled` or
`Graduate`, not an individual dropout date. It compares two permitted prediction
moments: **enrollment only** (18 inputs) and **end of first semester** (the same
18 plus six first-semester inputs). All scenarios exclude the target, every
second-semester feature and time-ambiguous finance/macro fields. Exact inputs and
timing decisions are in [the data dictionary](DATA_DICTIONARY.md).

One persisted stratified 80/20 split (`random_state=42`) supplies 3,539 training
and 885 held-out records for every model/scenario. Preprocessing is fit inside a
sklearn Pipeline: category-coded integers are one-hot encoded; numeric values are
imputed and standardized for Logistic Regression. Five shuffled stratified folds
on **training records only** provide Logistic Regression generalization estimates,
Random Forest tuning and the predefined feature-subset comparison. The held-out
set was used once for final comparison, never for selection.

Macro-F1 is the primary metric because the three classes are imbalanced. We also
report accuracy, weighted-F1, per-class precision/recall/F1, confusion matrices
and Dropout precision/recall. The persisted split metadata includes a
row-order-sensitive dataset fingerprint to prevent accidental row/split mismatch.

## Required majority benchmark

A `DummyClassifier(strategy="most_frequent")` fitted on training labels predicts
`Graduate` for every record. As it does not use inputs, its result is identical
for both scenarios.

| Model | Held-out accuracy | Held-out macro-F1 | Dropout recall |
|---|---:|---:|---:|
| Majority class (`Graduate`) | 0.499 | 0.222 | 0.000 |

The benchmark is recorded separately in `results/majority_class_metrics.csv`; it
does not replace any of the four main model configurations.

## Held-out comparison

| Inputs | Model | Accuracy | Macro-F1 | Dropout precision | Dropout recall |
|---|---|---:|---:|---:|---:|
| Enrollment | Logistic Regression | 0.575 | 0.455 | 0.560 | 0.489 |
| Enrollment | Random Forest | 0.560 | 0.447 | 0.525 | 0.518 |
| First semester | Logistic Regression | 0.714 | 0.604 | 0.719 | 0.722 |
| First semester | Random Forest | 0.704 | 0.602 | 0.699 | 0.662 |

First-semester information increases held-out macro-F1 by 0.149 for Logistic
Regression and 0.155 for Random Forest. The differences between model families
are much smaller (0.008 enrollment and 0.002 first semester); they do not
establish that one family is superior. The selected forests' CV scores (0.459 and
0.620) were used for selection, so they can be optimistic. Logistic Regression's
fixed-config CV macro-F1 was 0.492 and 0.615.

The recurring weakness is `Enrolled`: held-out recall is 0.101 for enrollment
Logistic Regression, 0.201 for first-semester Logistic Regression, and 0.239 for
the first-semester forest. These are descriptive error patterns, not explanations
of why a student remains enrolled or proof that an intervention would change an
outcome.

## Predefined Logistic Regression feature subsets

The following nested comparisons use the same fixed Logistic Regression pipeline
and five training-only folds. They were planned before final held-out comparison;
no test score selected a subset or changed the four main configurations.

| Inputs | Input count | CV macro-F1 (mean ± population SD) |
|---|---:|---:|
| Enrollment only | 18 | 0.492 ± 0.018 |
| Enrollment + approved units | 19 | 0.576 ± 0.010 |
| Enrollment + grade | 19 | 0.560 ± 0.015 |
| Enrollment + approved units and grade | 20 | 0.591 ± 0.008 |
| Enrollment + all first-semester inputs | 24 | 0.615 ± 0.009 |

Approved-unit count and grade together recover about 80% of the CV improvement
from enrollment-only to all six first-semester fields:
`(0.591 - 0.492) / (0.615 - 0.492) = 0.80`. This is a descriptive result for
these correlated, nested inputs—not a causal attribution or general feature
importance statement. Per-fold scores and summaries are in
`results/logistic_regression_feature_subset_cv.csv` and
`results/logistic_regression_feature_subset_summary.csv`.

## Logistic Regression coefficients

`results/logistic_regression_coefficients.csv` and
`figures/logistic_regression/coefficient_summary_{scenario}.png` describe the
saved full pipelines. Numeric coefficients correspond to one standard-deviation
changes after training-data scaling. Categorical values are one-hot indicators.
Each multinomial coefficient affects the class score relative to the other class
scores; it is **not** an independent causal effect, probability change or
standalone odds ratio. Correlated inputs, category prevalence and L2 regularization
mean that only the qualitative, model-specific patterns should be discussed.
In the first-semester model, approved-unit count is the largest numeric pattern:
its standardized coefficient is -1.722 for the Dropout score and +2.163 for the
Graduate score. This is consistent with the subset-CV improvement, but neither
result establishes that approving an additional unit causes graduation. Large
one-hot coefficients can represent small categories, so the plots should not be
used to rank demographic groups or infer sensitive-attribute effects.

## Reproduction

```bash
PYTHONPATH=src python src/majority_class_benchmark.py
PYTHONPATH=src python src/regenerate_evaluation_reports.py
PYTHONPATH=src python src/compare_feature_subset.py
PYTHONPATH=src python src/analyze_logistic_coefficients.py
PYTHONPATH=src python -m pytest -q
```

The report-regeneration and coefficient commands load persisted pipelines; they do
not refit or tune the four principal models. `src/train_logistic_regression.py`
and `src/train_random_forest.py` retrain their respective models and should be
used only when deliberate re-execution is required.

## Limitations

This is one institution's historic data, evaluated with one internal random
hold-out. It does not establish prospective performance at DHBW or later cohorts,
causal relationships, calibration of individual risk, or the time at which a
student could be contacted. The public demo must present outputs as uncalibrated
model scores for a recorded outcome, not punitive or automated decisions.
