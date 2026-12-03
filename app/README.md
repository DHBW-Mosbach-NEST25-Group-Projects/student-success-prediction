# Streamlit demo

An interactive research demo of the experiment, built on the exported pipelines in `artifacts/` and the result files in `results/`.

| Tab                  | Content                                                                                                                                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Overview             | Research question, UCI source, prediction timing, outcome definitions, class distribution, headline finding, repository link                                                                            |
| Model Comparison     | Held-out metrics for all four configurations plus the majority benchmark, macro-F1 chart, interpretation                                                                                                |
| Errors & Limitations | Confusion matrices, per-class metrics, Enrolled error analysis, LR-vs-RF paired errors, Dropout threshold and calibration views (validation data), LR coefficients, responsible-use notes               |
| Student Predictor    | Held-out example students, grouped inputs with help text, Random Forest or Logistic Regression, enrollment-only or first-semester inputs, side-by-side cutoff comparison, what-if analysis, diagnostics |

The app keeps raw feature names, category codes, dtypes and column order from the artifact metadata; only the displayed labels are translated (official UCI mappings from `data/processed/category_labels.json`). Inputs are limited to the observed data range, and semester-1 inputs must satisfy constraints that hold for every recorded student (approved ≤ enrolled, approved ≤ evaluations, grade is 0 exactly when no unit is approved).

## Local run

From the repository root:

```bash
streamlit run app/streamlit_app.py
```

## Prediction parity check

Check every held-out row for all four exported pipelines against `results/held_out_predictions.csv` (also checks that probabilities sum to 1):

```bash
python app/verify_prediction_parity.py
```

Print a single-row comparison (useful in the live demo):

```bash
python app/verify_prediction_parity.py --row-id 1853 --model "Random Forest" --scenario first_semester
```

The app's own input path (form values → metadata dtypes → pipeline) is tested in `tests/test_streamlit_app.py`, which also runs a fresh app session headlessly (predict, what-if, cutoff comparison).

## Validation probabilities (threshold and calibration views)

`results/validation_oof_probabilities.csv` holds out-of-fold probabilities from 5-fold stratified CV (seed 42) on the **training split only**, using unfitted clones of the exported pipelines. Regenerate with:

```bash
python app/build_validation_probabilities.py
```

## 90-second live demo

1. **Overview (15 s):** research question and headline finding – timing matters more than the algorithm.
2. **Model Comparison (15 s):** macro-F1 jumps by about 0.15 with semester-1 inputs; LR and RF are within 0.01.
3. **Student Predictor (40 s):** select a held-out student, switch to _Compare prediction cutoffs_, press _Predict outcome_, then lower _units approved_ in the what-if panel and show the before/after probabilities.
4. **Errors & Limitations (20 s):** Enrolled recall is only about 24 %, 96 dropouts are missed; probabilities are uncalibrated and the results do not establish causation.

Backup: run the app locally (`streamlit run app/streamlit_app.py`) if the public URL is unavailable.

## Deploy checklist (Person C)

Before deploy:

```bash
python -m pytest tests -q
python app/verify_prediction_parity.py
```

Deploy target app entrypoint: `app/streamlit_app.py`

After deploy:

1. Open the public URL in a signed-out browser window.
2. Open all four tabs; select a profile and run a prediction with each model and both input cutoffs.
3. Confirm the app responds without missing-file errors and the deployed commit matches `git rev-parse HEAD`.
4. Record the check in `README.md` and tick _Live deployment_ in `docs/team-and-submission.md`.
