"""Regenerate class reports and test confusion matrices from saved pipelines only."""

from pathlib import Path

import joblib
import pandas as pd

from student_success.data import get_features_and_target, load_dataset
from student_success.evaluation import evaluate_classifier
from student_success.features import get_feature_columns
from student_success.split import load_split_indices

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS = (
    ("Logistic Regression", "Person A", "logistic_regression"),
    ("Random Forest", "Person B", "random_forest"),
)
SCENARIOS = ("enrollment_only", "first_semester")


def regenerate_reports() -> None:
    """Write corrected reports without fitting, tuning, or replacing model artifacts."""
    frame = load_dataset()
    train_index, test_index = load_split_indices(ROOT / "data" / "processed" / "split_indices.npz")
    for model_name, owner, filename_prefix in MODELS:
        reports: list[pd.DataFrame] = []
        matrices: list[pd.DataFrame] = []
        for scenario in SCENARIOS:
            X, y = get_features_and_target(frame, get_feature_columns(scenario))
            model = joblib.load(ARTIFACTS_DIR / f"{filename_prefix}_{scenario}.joblib")
            for split_name, index in (("train", train_index), ("test", test_index)):
                _, report, matrix = evaluate_classifier(
                    model, X.iloc[index], y.iloc[index], split_name, scenario,
                    owner=owner, model_name=model_name,
                )
                reports.append(report)
                if split_name == "test":
                    matrices.append(matrix)
        stem = filename_prefix
        pd.concat(reports, ignore_index=True).to_csv(
            RESULTS_DIR / f"{stem}_classification_reports.csv", index=False
        )
        pd.concat(matrices, ignore_index=True).to_csv(
            RESULTS_DIR / f"{stem}_confusion_matrices.csv", index=False
        )


if __name__ == "__main__":
    regenerate_reports()
    print("Regenerated reports and confusion matrices from persisted pipelines.")
