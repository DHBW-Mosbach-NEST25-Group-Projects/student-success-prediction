# Student Success Prediction

A DHBW Data Science group project. We ask: **how much does information available
at the end of the first semester improve prediction of a student's recorded degree
outcome, compared with information available at enrollment?**

The three outcome labels are **Dropout**, **Enrolled**, and **Graduate**. They describe students’ status at the end of the normal program duration. The dataset does not provide individual withdrawal dates, so this analysis cannot establish how far in advance an adviser could have acted.

## Experiment

We compare a fixed Logistic Regression baseline and a training-CV-tuned Random
Forest at two permitted prediction moments. Both use the same persisted,
stratified 80/20 split (`random_state=42`), Pipeline-based preprocessing and
five-fold training-only CV. The test set is reserved for final scoring.

| Inputs                             | Logistic Regression macro-F1 | Random Forest macro-F1 |
| ---------------------------------- | ---------------------------: | ---------------------: |
| Enrollment only                    |                        0.455 |                  0.447 |
| Enrollment + first-semester inputs |                        0.604 |                  0.602 |

On the held-out students, first-semester information improves macro-F1 by about
0.15 for both model families. The model-family differences are much smaller and
do not establish a winner. A majority-class (`Graduate`) benchmark reaches 0.499
accuracy but only 0.222 macro-F1 and no Dropout recall. See the full
[evaluation protocol and results](docs/evaluation.md).

**Find an experiment, figure or CSV** in the [experiment catalog](docs/experiment-catalog.md).

## Data

[UCI Predict Students’ Dropout and Academic Success](https://doi.org/10.24432/C5MC89)
by Realinho, Vieira Martins, Machado, and Baptista (2021), licensed under CC BY
4.0. See the [data dictionary and timing audit](docs/DATA_DICTIONARY.md) and
[data preparation notes](data/README.md).

## Setup

with pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python src/download_data.py
PYTHONPATH=src python src/prepare_data.py
python -m pytest tests -q
```

alternatively with uv:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest tests -q
```

`data/raw/` is local and ignored. The validated shared CSV, frozen split, and feature metadata are in `data/processed/`.

`prepare_data.py` validates the exact source schema, class counts, missingness
and duplicates. It records a row-order-sensitive fingerprint and refuses to
overwrite the frozen split if the processed rows differ. The shared dataset and
split loaders also check this fingerprint before training or evaluation.

## Logistic Regression baseline

Run Person A's two fixed, leakage-safe baselines with:

```bash
PYTHONPATH=src python src/train_logistic_regression.py
```

The command performs five-fold stratified CV on training data, evaluates each
fixed scenario once on the held-out split, and writes pipelines, metrics,
classification reports, and confusion matrices. See
[`docs/HANDOFF_PERSON_A.md`](docs/HANDOFF_PERSON_A.md) for the shared
comparison interface.

To regenerate Person A's derived outputs without retraining the principal models:

```bash
PYTHONPATH=src python src/majority_class_benchmark.py
PYTHONPATH=src python src/regenerate_evaluation_reports.py
PYTHONPATH=src python src/compare_feature_subset.py
PYTHONPATH=src python src/analyze_logistic_coefficients.py
```

## Repository structure

| Location                                                   | Purpose                                            |
| ---------------------------------------------------------- | -------------------------------------------------- |
| [data/](data/README.md)                                    | Data source, feature timing, and processed dataset |
| [src/](src/README.md)                                      | Preprocessing, training, and evaluation code       |
| [app/](app/README.md)                                      | Streamlit demo and model integration               |
| [presentation/](presentation/README.md)                    | 15-slide deck, speaker notes and rehearsal plan    |
| [docs/evaluation.md](docs/evaluation.md)                   | Evaluation protocol, experiments, and findings     |
| [docs/team-and-submission.md](docs/team-and-submission.md) | Ownership, rubric, and submission checklist        |

## Limitations and responsible use

The labels describe retrospective status at the normal course duration. The
dataset has no individual dropout dates, so it cannot show how far in advance an
adviser could act. This single-institution historic dataset and one internal
hold-out do not establish prospective DHBW performance, causal effects or
calibrated individual risk. Outputs must not drive punitive decisions.

## Random Forest experiments

Using the existing environment with dependencies from `requirements.txt`:

```bash
PYTHONPATH=src python src/train_random_forest.py
jupytext --to ipynb notebooks/03_person_b_random_forest.py
jupyter nbconvert --to notebook --execute --inplace notebooks/03_person_b_random_forest.ipynb
```

Training performs two small grid searches and may take several minutes. It uses the committed processed data and split. See `docs/HANDOFF_PERSON_B.md` for artifacts and inference.

The evaluation uses the saved pipelines and predictions to compare dropout
outreach thresholds, training-size learning curves and student-level errors.
See the [evaluation notebook](notebooks/04_person_b_visual_experiments.ipynb)
and [evaluation documentation](docs/evaluation.md) for reproduction commands
and interpretation.

## Streamlit demo (Person C)

Run the four-tab research demo locally (Overview, Model Comparison, Errors & Limitations, Student Predictor):

```bash
streamlit run app/streamlit_app.py
```

Verify that all four exported pipelines reproduce every held-out prediction (885 rows each):

```bash
python app/verify_prediction_parity.py
```

See [app/README.md](app/README.md) for the validation-probability script, tests and the 90-second demo script.

Public app URL (requires final signed-out acceptance check):
`https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/`

The URL is recorded for the final demo. Person C must still complete and record
the signed-out live prediction acceptance check before the team claims verified
deployment.
