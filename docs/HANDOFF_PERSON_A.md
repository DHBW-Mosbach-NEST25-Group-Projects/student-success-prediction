# Person A handoff — data, EDA and Logistic Regression

## Shared contract

- Dataset: `data/processed/student_success.csv` (4,424 rows, 37 columns).
- Frozen split: `data/processed/split_indices.npz`, stratified 80/20 with seed 42
  (3,539 train / 885 test). Do not regenerate it for ordinary work.
- `data/processed/split_metadata.json` and `dataset_metadata.json` contain the
  row-order-sensitive SHA-256 fingerprint. `src/prepare_data.py` refuses to
  overwrite changed processed data, and the shared dataset/split loaders reject
  reordered or modified rows before frozen indices are consumed.
- Feature lists: `student_success.features.get_feature_columns(scenario)` where
  `scenario` is `enrollment_only` (18) or `first_semester` (24). Neither includes
  `Target`, any second-semester field or time-ambiguous finance/macro fields.
- Preprocessing: `build_preprocessor(X_train, model_kind)` returns an unfitted
  `ColumnTransformer`. Fit it only inside a Pipeline/fold. Category-coded integers
  remain categorical; valid curricular-unit zeroes remain values.

## Person A outputs

| Output | Purpose |
|---|---|
| `results/baseline_metrics.csv` | LR train, training-CV and held-out metrics |
| `artifacts/logistic_regression_{scenario}.joblib` | Full fitted LR pipelines |
| `artifacts/logistic_regression_{scenario}_metadata.json` | Input order/types, labels, estimator settings and labeled version provenance; the original training environment was not recorded |
| `results/majority_class_*.csv` | Required most-frequent (`Graduate`) benchmark; held-out macro-F1 0.222 |
| `results/logistic_regression_feature_subset_{cv,summary}.csv` | Training-only fold-level subset results |
| `results/logistic_regression_coefficients.csv` | Descriptive fitted-pipeline multinomial coefficients |
| `figures/logistic_regression/coefficient_summary_*.png` | Top absolute coefficients by class |
| `data/processed/category_labels.json` | Authoritative UCI code-to-label mappings reusable by the app |
| `docs/DATA_DICTIONARY.md` | All columns, units/types, timing and scenario decisions |

Corrected classification reports contain only the three classes plus macro and
weighted averages; scalar accuracy belongs in the tidy metric files. The outputs
were regenerated from persisted pipelines, without refitting LR/RF.

## Reproduce Person A outputs

```bash
PYTHONPATH=src python src/majority_class_benchmark.py
PYTHONPATH=src python src/regenerate_evaluation_reports.py
PYTHONPATH=src python src/compare_feature_subset.py
PYTHONPATH=src python src/analyze_logistic_coefficients.py
PYTHONPATH=src python -m pytest -q
```

`src/train_logistic_regression.py` performs five-fold training-only CV and fits
new LR artifacts; it is not needed merely to regenerate reports or descriptive
analysis.

## For Fabian (Person B)

Keep using `evaluate_classifier` and `multiclass_scoring` from
`student_success.evaluation`, exact feature lists and the persisted split. The
shared report convention deliberately excludes a fabricated scalar-accuracy row.
Do not overwrite `results/baseline_metrics.csv`; use `results/model_comparison.csv`
for the four main configurations. The current Random Forest artifact and results
remain unchanged by this handoff.

## For Mohamed (Person C)

`category_labels.json` supports human-readable selectors while model inputs must
remain the original numeric values. Use `format_category_value` from
`student_success.category_labels` when suitable. Unknown codes must remain codes,
not guessed labels. The demo continues to use the selected first-semester Random
Forest pipeline; Person A's LR artifacts are baselines. Present probability values
as uncalibrated model scores and retain the retrospective/non-causal disclaimer.

## Interpretation and caveats

The main finding is that first-semester information improves macro-F1 far more
than changing LR to RF. Approved-unit count and grade recover about 80% of the
LR CV improvement, but that is not causal attribution. `Enrolled` remains the
weakest class. Predictions are retrospective recorded outcomes, not dropout dates
or eligibility decisions; do not use sensitive attributes to claim causes or make
punitive decisions.
