"""Checks for the Streamlit app (Person C): prediction parity, profiles and a fresh app session."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import streamlit_app  # noqa: E402
import verify_prediction_parity  # noqa: E402


def test_all_held_out_predictions_match_exported_pipelines():
    summary = verify_prediction_parity.check_all()
    assert len(summary) == 4
    assert (summary["rows_checked"] == 885).all()
    assert (summary["mismatches"] == 0).all()
    assert summary["probabilities_sum_to_1"].all()


def test_app_input_path_matches_training_predictions():
    models = streamlit_app.load_models_and_metadata()
    frame = pd.read_csv(streamlit_app.DATA_PATH)
    held_out = pd.read_csv(streamlit_app.HELD_OUT_PATH)
    for (model_name, scenario), bundle in models.items():
        expected = held_out[(held_out["model"] == model_name) & (held_out["scenario"] == scenario)].head(25)
        for row_id, predicted in zip(expected["row_id"], expected["predicted"]):
            values = frame.loc[row_id, bundle["metadata"]["feature_columns"]].to_dict()
            result = streamlit_app._predict(bundle, values)
            assert result["predicted"] == predicted
            assert abs(sum(result["probabilities"].values()) - 1) < 1e-9


def test_example_profiles_come_from_held_out_test_split():
    frame = pd.read_csv(streamlit_app.DATA_PATH)
    held_out = pd.read_csv(streamlit_app.HELD_OUT_PATH)
    features = streamlit_app.load_models_and_metadata()[("Random Forest", "first_semester")]["metadata"]["feature_columns"]
    profiles = streamlit_app._build_example_profiles(frame, held_out, features)
    test_index = set(np.load(ROOT / "data" / "processed" / "split_indices.npz")["test_index"].tolist())
    assert {p["recorded_target"] for p in profiles.values()} == set(streamlit_app.CLASS_ORDER)
    for profile in profiles.values():
        assert profile["row_id"] in test_index
        assert frame.loc[profile["row_id"], "Target"] == profile["recorded_target"]


def test_logical_constraints_hold_for_every_recorded_student():
    frame = pd.read_csv(streamlit_app.DATA_PATH)
    for _, row in frame.iterrows():
        assert streamlit_app._logical_input_errors(row.to_dict()) == []


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def test_fresh_session_predicts_compares_and_runs_what_if():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Overview", "Model Comparison", "Errors & Limitations", "Student Predictor"]

    _button(app, "Predict outcome").click().run()
    assert not app.exception
    assert not app.error
    predicted = [metric.value for metric in app.metric if metric.label == "Predicted outcome"]
    assert len(predicted) == 1 and predicted[0] in streamlit_app.CLASS_ORDER

    evaluations = [widget for widget in app.number_input if widget.label == "Semester 1: evaluations taken"][-1]
    evaluations.set_value(evaluations.value + 1).run()
    assert not app.exception
    assert not app.error
    assert any("\u2192" in markdown.value for markdown in app.markdown)

    grade = [widget for widget in app.number_input if widget.label == "Semester 1: average grade (0\u201320)"][-1]
    approved = [widget for widget in app.number_input if widget.label == "Semester 1: units approved"][-1]
    grade.set_value(12.0)
    approved.set_value(0).run()
    assert [error.value for error in app.error] == ["Average grade must be 0 when no unit is approved."]

    app.radio[0].set_value("Compare prediction cutoffs").run()
    _button(app, "Predict outcome").click().run()
    assert not app.exception
    predicted = [metric.value for metric in app.metric if metric.label == "Predicted outcome"]
    assert len(predicted) == 2
