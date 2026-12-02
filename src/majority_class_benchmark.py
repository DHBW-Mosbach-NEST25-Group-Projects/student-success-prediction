"""Evaluate the required most-frequent-class benchmark on the frozen split."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier

from student_success.data import get_features_and_target, load_dataset
from student_success.evaluation import METRIC_COLUMNS, evaluate_classifier
from student_success.features import get_feature_columns
from student_success.split import load_split_indices

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
SCENARIOS = ("enrollment_only", "first_semester")
MODEL_NAME = "Majority class (Graduate)"
OWNER = "Person A"


def run_benchmark() -> pd.DataFrame:
    """Fit on frozen training labels and write comparable train/test outputs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_dataset()
    train_index, test_index = load_split_indices(ROOT / "data" / "processed" / "split_indices.npz")
    records: list[dict] = []
    reports: list[pd.DataFrame] = []
    matrices: list[pd.DataFrame] = []

    for scenario in SCENARIOS:
        X, y = get_features_and_target(frame, get_feature_columns(scenario))
        model = DummyClassifier(strategy="most_frequent").fit(X.iloc[train_index], y.iloc[train_index])
        for split_name, index in (("train", train_index), ("test", test_index)):
            record, report, matrix = evaluate_classifier(
                model,
                X.iloc[index],
                y.iloc[index],
                split_name,
                scenario,
                owner=OWNER,
                model_name=MODEL_NAME,
            )
            records.append(record)
            reports.append(report)
            if split_name == "test":
                matrices.append(matrix)

    metrics = pd.DataFrame(records).reindex(columns=METRIC_COLUMNS)
    metrics.to_csv(RESULTS_DIR / "majority_class_metrics.csv", index=False)
    pd.concat(reports, ignore_index=True).to_csv(
        RESULTS_DIR / "majority_class_classification_reports.csv", index=False
    )
    pd.concat(matrices, ignore_index=True).to_csv(
        RESULTS_DIR / "majority_class_confusion_matrices.csv", index=False
    )
    return metrics


if __name__ == "__main__":
    print(run_benchmark().to_string(index=False, float_format=lambda value: f"{value:.3f}"))
