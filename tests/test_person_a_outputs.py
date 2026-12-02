"""Regression tests for Person A's exported, non-model-selection outputs."""

from pathlib import Path

import pandas as pd
import pytest

from student_success.category_labels import format_category_value, load_category_labels

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_majority_benchmark_uses_expected_frozen_test_result():
    metrics = pd.read_csv(RESULTS / "majority_class_metrics.csv")
    held_out = metrics.loc[metrics["split"].eq("test")]

    assert len(held_out) == 2
    assert set(held_out["scenario"]) == {"enrollment_only", "first_semester"}
    assert set(held_out["model"]) == {"Majority class (Graduate)"}
    assert held_out["accuracy"].eq(442 / 885).all()
    assert held_out["macro_f1"].tolist() == pytest.approx(
        [0.2220547601105249, 0.2220547601105249]
    )
    assert held_out["dropout_recall"].eq(0).all()


def test_report_exports_contain_only_report_rows_not_scalar_accuracy():
    for model in ("logistic_regression", "random_forest", "majority_class"):
        report = pd.read_csv(RESULTS / f"{model}_classification_reports.csv")
        assert "accuracy" not in set(report["label"])
        assert set(report["label"]) == {
            "Dropout", "Enrolled", "Graduate", "macro avg", "weighted avg"
        }
        assert report.loc[report["label"].isin(["macro avg", "weighted avg"]), "support"].isin(
            [885.0, 3539.0]
        ).all()


def test_official_category_labels_are_available_for_ui_display():
    labels = load_category_labels()

    assert labels["Course"]["9119"] == "Informatics Engineering"
    assert format_category_value("Gender", 1) == "1 - male"
    assert format_category_value("Course", 123456) == "123456"
