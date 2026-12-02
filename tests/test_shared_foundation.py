import json
from pathlib import Path

import pytest

from student_success import TARGET_COLUMN
from student_success.data import (
    EXPECTED_CLASS_COUNTS,
    EXPECTED_COLUMN_NAMES,
    dataset_fingerprint,
    load_dataset,
)
from student_success.features import get_feature_columns
from student_success.preprocessing import build_preprocessor
from student_success.split import load_split_indices

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def test_dataset_matches_expected_contract():
    frame = load_dataset()
    assert frame.shape == (4424, 37)
    assert tuple(frame.columns) == EXPECTED_COLUMN_NAMES
    assert set(frame[TARGET_COLUMN]) == {"Dropout", "Enrolled", "Graduate"}
    assert frame[TARGET_COLUMN].value_counts().to_dict() == EXPECTED_CLASS_COUNTS
    assert frame.isna().sum().sum() == 0
    assert frame.duplicated().sum() == 0


def test_scenarios_exclude_target_and_second_semester():
    enrollment = get_feature_columns("enrollment_only")
    first_semester = get_feature_columns("first_semester")
    for columns in (enrollment, first_semester):
        assert TARGET_COLUMN not in columns
        assert not any("Curricular units 2nd sem" in column for column in columns)
    assert not any("Curricular units 1st sem" in column for column in enrollment)
    assert any("Curricular units 1st sem" in column for column in first_semester)


def test_split_is_complete_disjoint_and_stratified():
    frame = load_dataset()
    train_index, test_index = load_split_indices(PROCESSED / "split_indices.npz")
    assert len(train_index) == 3539
    assert len(test_index) == 885
    assert set(train_index).isdisjoint(test_index)
    assert set(train_index).union(test_index) == set(range(len(frame)))
    train_share = frame.iloc[train_index][TARGET_COLUMN].value_counts(normalize=True).sort_index()
    test_share = frame.iloc[test_index][TARGET_COLUMN].value_counts(normalize=True).sort_index()
    assert (train_share - test_share).abs().max() < 0.001


def test_dataset_fingerprint_matches_processed_and_split_metadata():
    frame = load_dataset()
    metadata = json.loads((PROCESSED / "dataset_metadata.json").read_text())
    split_metadata = json.loads((PROCESSED / "split_metadata.json").read_text())
    fingerprint = dataset_fingerprint(frame)

    assert metadata["dataset_fingerprint"] == fingerprint
    assert split_metadata["dataset_fingerprint"] == fingerprint


def test_frozen_split_rejects_reordered_or_modified_dataset(tmp_path):
    frame = load_dataset()
    (tmp_path / "split_metadata.json").write_bytes((PROCESSED / "split_metadata.json").read_bytes())
    (tmp_path / "split_indices.npz").write_bytes((PROCESSED / "split_indices.npz").read_bytes())
    data_path = tmp_path / "student_success.csv"
    split_path = tmp_path / "split_indices.npz"

    frame.to_csv(data_path, index=False)
    assert len(load_split_indices(split_path)) == 2
    modified = frame.copy()
    modified.iloc[0, 0] = 2 if frame.iloc[0, 0] != 2 else 1
    for changed in (frame.iloc[::-1].reset_index(drop=True), modified):
        changed.to_csv(data_path, index=False)
        with pytest.raises(ValueError, match="fingerprint.*reordered or modified"):
            load_dataset(data_path)
        with pytest.raises(ValueError, match="fingerprint.*reordered or modified"):
            load_split_indices(split_path)
        with pytest.raises(ValueError, match="fingerprint.*reordered or modified"):
            load_split_indices(split_path, frame=changed)


def test_preprocessors_are_unfitted_and_accept_both_scenarios():
    frame = load_dataset()
    for scenario in ("enrollment_only", "first_semester"):
        X = frame[get_feature_columns(scenario)]
        for model_kind in ("logistic_regression", "random_forest"):
            preprocessor = build_preprocessor(X, model_kind)
            assert not hasattr(preprocessor, "transformers_")


def test_preprocessor_fits_on_training_rows_only():
    frame = load_dataset()
    train_index, _ = load_split_indices(PROCESSED / "split_indices.npz")
    X_train = frame.loc[train_index, get_feature_columns("first_semester")]

    transformed = build_preprocessor(X_train, "random_forest").fit_transform(X_train)

    assert transformed.shape[0] == len(train_index)


def test_logistic_scaler_uses_training_rows_only():
    frame = load_dataset()
    train_index, _ = load_split_indices(PROCESSED / "split_indices.npz")
    columns = get_feature_columns("first_semester")
    X_train = frame.iloc[train_index][columns]

    fitted = build_preprocessor(X_train, "logistic_regression").fit(X_train)
    numeric_columns = fitted.transformers_[0][2]
    scaler = fitted.named_transformers_["numeric"].named_steps["scaler"]

    assert scaler.mean_.tolist() == X_train[numeric_columns].mean().tolist()


def test_feature_metadata_matches_scenarios():
    metadata = json.loads((PROCESSED / "feature_metadata.json").read_text())
    for scenario in ("enrollment_only", "first_semester"):
        assert metadata[scenario]["feature_columns"] == get_feature_columns(scenario)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_feature_columns("second_semester")
