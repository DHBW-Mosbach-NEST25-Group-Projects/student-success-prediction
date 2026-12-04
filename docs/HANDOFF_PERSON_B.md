# Person B handoff

The first-semester pipeline is `artifacts/random_forest_first_semester.joblib`; it includes preprocessing. Its ordered raw features, pandas storage types, estimator class order, selected parameters and package versions are in `artifacts/random_forest_first_semester_metadata.json`. Semantic categorical/numeric types are in `data/processed/feature_metadata.json`. The target order is Dropout, Enrolled, Graduate.

```python
import joblib
import pandas as pd
model = joblib.load('artifacts/random_forest_first_semester.joblib')
metadata = __import__('json').load(open('artifacts/random_forest_first_semester_metadata.json'))
frame = pd.read_csv('data/processed/student_success.csv')
print(model.predict(frame.loc[[0], metadata['feature_columns']]))
```

`results/held_out_predictions.csv` uses zero-based original processed CSV row positions and includes all four configurations. `results/random_forest_confusion_matrices.csv`, `results/random_forest_classification_reports.csv` and `results/model_comparison.csv` contain evaluation results. The model was checked against its reloaded serialized version on all held-out rows.

First-semester training CV macro-F1 is 0.620 for the selected forest and 0.615 for the fixed Logistic Regression baseline. The exploratory balanced Logistic Regression refit scores 0.635, the highest mean among the four weighting configurations. The course rubric calls for model progression and a public demo, while this forest export fulfills the project's handoff. See the [selection discussion](evaluation.md#what-the-weighting-results-mean-for-model-selection) for how to assess an alternative independently.

For Person C, the first-semester held-out predictions show different errors despite
similar macro-F1. Logistic Regression correctly identifies 205 of 284 Dropout students
and 32 of 159 Enrolled students. Random Forest correctly identifies 188 Dropout and
38 Enrolled students. After aligning by `row_id`, Logistic Regression alone is correct
for 66 students and Random Forest alone is correct for 57. Use the paired rows in
`results/held_out_predictions.csv` for the detailed follow-up.
