"""Check exported predictions against the frozen split and evaluation contract."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

from student_success import CLASS_LABELS
from student_success.data import load_dataset, get_features_and_target
from student_success.features import get_feature_columns
from student_success.random_forest import ROOT, build_pipeline
from student_success.split import load_split_indices


@pytest.mark.parametrize('scenario,count', [('enrollment_only', 18), ('first_semester', 24)])
def test_frozen_predictions_and_pipeline(scenario, count):
    frame = load_dataset()
    columns = get_feature_columns(scenario)
    assert len(columns) == count
    X, y = get_features_and_target(frame, columns)
    train, test = load_split_indices(ROOT / 'data/processed/split_indices.npz')
    assert (len(train), len(test)) == (3539, 885)
    assert not set(train).intersection(test)
    assert list(build_pipeline(X.iloc[train]).named_steps) == ['preprocessor', 'classifier']
    model = joblib.load(ROOT / f'artifacts/random_forest_{scenario}.joblib')
    assert list(model.feature_names_in_) == columns
    predictions = pd.read_csv(ROOT / 'results/held_out_predictions.csv')
    selected = predictions[(predictions.scenario == scenario) & (predictions.model == 'Random Forest')]
    np.testing.assert_array_equal(selected.row_id, test)
    np.testing.assert_array_equal(selected.actual, y.iloc[test])
    np.testing.assert_array_equal(selected.predicted, model.predict(X.iloc[test]))
    expected = confusion_matrix(selected.actual, selected.predicted, labels=list(CLASS_LABELS))
    saved = pd.read_csv(ROOT / 'results/random_forest_confusion_matrices.csv')
    saved = saved[saved.scenario == scenario].pivot(index='actual', columns='predicted', values='count').loc[list(CLASS_LABELS), list(CLASS_LABELS)]
    np.testing.assert_array_equal(saved.to_numpy(), expected)
