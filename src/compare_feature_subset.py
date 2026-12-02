"""Compare predefined first-semester Logistic Regression input sets on training folds."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from student_success.data import load_dataset
from student_success.features import get_feature_columns
from student_success.logistic_regression import CV_FOLDS, PROCESSED_DIR, RESULTS_DIR, SEED, build_logistic_regression_pipeline
from student_success.split import load_split_indices


def run_subset_comparison() -> pd.DataFrame:
    """Write per-fold training-only macro-F1 for predeclared nested input sets."""
    students = load_dataset(PROCESSED_DIR / "student_success.csv")
    train_index, _ = load_split_indices(PROCESSED_DIR / "split_indices.npz")
    train = students.iloc[train_index]
    enrollment = get_feature_columns("enrollment_only")
    approved = "Curricular units 1st sem (approved)"
    grade = "Curricular units 1st sem (grade)"
    subsets = {
        "Enrollment only": enrollment,
        "Enrollment + approved units": [*enrollment, approved],
        "Enrollment + grade": [*enrollment, grade],
        "Enrollment + approved units and grade": [*enrollment, approved, grade],
        "Enrollment + all semester-one inputs": get_feature_columns("first_semester"),
    }
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows: list[dict] = []
    for name, columns in subsets.items():
        inputs = train.loc[:, columns]
        scores = cross_val_score(
            build_logistic_regression_pipeline(inputs),
            inputs,
            train["Target"],
            cv=folds,
            scoring="f1_macro",
        )
        for fold, score in enumerate(scores, start=1):
            rows.append(
                {
                    "subset": name,
                    "n_features": len(columns),
                    "fold": fold,
                    "macro_f1": score,
                    "seed": SEED,
                }
            )
    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "logistic_regression_feature_subset_cv.csv", index=False)
    summary = (
        results.groupby(["subset", "n_features"], sort=False)["macro_f1"]
        .agg(mean="mean", std=lambda scores: scores.std(ddof=0))
        .reset_index()
    )
    summary.to_csv(RESULTS_DIR / "logistic_regression_feature_subset_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    print(run_subset_comparison().to_string(index=False, float_format=lambda value: f"{value:.3f}"))
