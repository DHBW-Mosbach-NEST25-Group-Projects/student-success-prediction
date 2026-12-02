import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

from student_success.data import get_features_and_target, load_dataset
from student_success.evaluation import METRIC_COLUMNS, evaluate_classifier
from student_success.features import get_feature_columns
from student_success.logistic_regression import build_logistic_regression_pipeline
from student_success.split import load_split_indices

ROOT = Path(__file__).resolve().parents[1]


def test_logistic_pipeline_is_unfitted_and_uses_expected_settings():
    frame = load_dataset()
    train_index, _ = load_split_indices("data/processed/split_indices.npz")
    X_train, _ = get_features_and_target(
        frame.iloc[train_index], get_feature_columns("first_semester")
    )

    pipeline = build_logistic_regression_pipeline(X_train)

    assert list(pipeline.named_steps) == ["preprocessor", "classifier"]
    assert not hasattr(pipeline.named_steps["preprocessor"], "transformers_")
    assert pipeline.named_steps["classifier"].max_iter == 2000
    assert pipeline.named_steps["classifier"].random_state == 42


def test_evaluation_uses_fixed_three_class_report_and_metric_contract():
    frame = load_dataset()
    X, y = get_features_and_target(frame.head(30), get_feature_columns("enrollment_only"))
    model = DummyClassifier(strategy="most_frequent").fit(X, y)

    record, report, matrix = evaluate_classifier(
        model,
        X,
        y,
        "train",
        "enrollment_only",
        owner="Person A",
        model_name="Dummy",
    )

    assert set(METRIC_COLUMNS).issubset(record)
    assert record["n_samples"] == len(y)
    assert set(["Dropout", "Enrolled", "Graduate"]).issubset(set(report["label"]))
    assert "accuracy" not in set(report["label"])
    assert report.loc[report["label"].eq("macro avg"), "support"].iloc[0] == len(y)
    assert matrix["count"].sum() == len(y)
    assert set(matrix["actual"]) == {"Dropout", "Enrolled", "Graduate"}
    assert set(matrix["predicted"]) == {"Dropout", "Enrolled", "Graduate"}


def test_saved_logistic_artifacts_match_metadata_and_held_out_predictions():
    frame = load_dataset()
    _, test_index = load_split_indices(ROOT / "data" / "processed" / "split_indices.npz")
    held_out = pd.read_csv(ROOT / "results" / "held_out_predictions.csv")

    for scenario in ("enrollment_only", "first_semester"):
        columns = get_feature_columns(scenario)
        model = joblib.load(ROOT / "artifacts" / f"logistic_regression_{scenario}.joblib")
        metadata = json.loads(
            (ROOT / "artifacts" / f"logistic_regression_{scenario}_metadata.json").read_text()
        )
        saved = held_out.loc[
            (held_out["scenario"] == scenario)
            & (held_out["model"] == "Logistic Regression")
        ]

        assert metadata["feature_columns"] == columns == list(model.feature_names_in_)
        assert metadata["class_labels"] == list(model.classes_)
        assert metadata["feature_types"] == {column: str(frame[column].dtype) for column in columns}
        assert metadata["sklearn_version"]
        assert metadata["training_environment"] == "not recorded at original fit"
        assert metadata["metadata_refresh_environment"]["sklearn_version"] == metadata["sklearn_version"]
        assert list(saved["row_id"]) == list(test_index)
        assert list(saved["predicted"]) == list(model.predict(frame.iloc[test_index][columns]))
