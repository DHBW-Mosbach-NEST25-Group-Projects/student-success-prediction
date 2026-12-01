"""Compare predefined first-semester input sets on the frozen training folds."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from student_success.features import get_feature_columns
from student_success.logistic_regression import (
    CV_FOLDS,
    PROCESSED_DIR,
    SEED,
    build_logistic_regression_pipeline,
    load_split_indices,
)


def main():
    students = pd.read_csv(PROCESSED_DIR / "student_success.csv")
    train_index, _ = load_split_indices(PROCESSED_DIR / "split_indices.npz")
    train = students.iloc[train_index]
    enrollment = list(get_feature_columns("enrollment_only"))
    subsets = {
        "Enrollment + approved units and grade": enrollment + [
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (grade)",
        ],
        "Enrollment + all semester-one inputs": get_feature_columns("first_semester"),
    }
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    for name, columns in subsets.items():
        inputs = train.loc[:, list(columns)]
        scores = cross_val_score(
            build_logistic_regression_pipeline(inputs),
            inputs,
            train["Target"],
            cv=folds,
            scoring="f1_macro",
        )
        print(f"{name} ({len(columns)}): {scores.mean():.3f} ± {scores.std():.3f}")


if __name__ == "__main__":
    main()
