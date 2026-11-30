"""Training-only Random Forest experiments and frozen hold-out evaluation."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from . import CLASS_LABELS
from .data import load_dataset, get_features_and_target
from .features import get_feature_columns
from .preprocessing import build_preprocessor
from .split import load_split_indices, SEED
from .evaluation import evaluate_classifier, METRIC_COLUMNS
from .logistic_regression import _scoring

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ('enrollment_only', 'first_semester')
GRID = {'classifier__max_depth': [5, 10, None], 'classifier__min_samples_leaf': [1, 5], 'classifier__max_features': ['sqrt', 0.5]}

def build_pipeline(X, classifier=None):
    return Pipeline([('preprocessor', build_preprocessor(X, 'random_forest')), ('classifier', classifier if classifier is not None else RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1))])

def run_training():
    frame = load_dataset()
    train, test = load_split_indices(ROOT / 'data/processed/split_indices.npz')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = ROOT / 'results'
    artifacts = ROOT / 'artifacts'
    searches = {}
    experiments = []
    # Complete all model selection and training-only comparisons before held-out evaluation.
    for scenario in SCENARIOS:
        X, y = get_features_and_target(frame, get_feature_columns(scenario))
        xt, yt = X.iloc[train], y.iloc[train]
        search = GridSearchCV(build_pipeline(xt), GRID, scoring='f1_macro', cv=cv, return_train_score=True, n_jobs=1)
        search.fit(xt, yt)
        searches[scenario] = (X, y, search)
        pd.DataFrame(search.cv_results_).to_csv(results / f'random_forest_search_{scenario}.csv', index=False)
        for name, estimator in [('tree', DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, max_features='sqrt', random_state=SEED)), ('forest', RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, max_features='sqrt', random_state=SEED, n_jobs=1))]:
            scores = cross_validate(build_pipeline(xt, estimator), xt, yt, cv=cv, scoring='f1_macro', return_train_score=True)
            experiments.append({'scenario': scenario, 'model': name, 'mean_train_macro_f1': scores['train_score'].mean(), 'mean_validation_macro_f1': scores['test_score'].mean(), 'std_validation_macro_f1': scores['test_score'].std()})
    pd.DataFrame(experiments).to_csv(results / 'random_forest_matched_cv.csv', index=False)
    records, reports, matrices, predictions = [], [], [], []
    for scenario, (X, y, search) in searches.items():
        model = search.best_estimator_
        selected = cross_validate(build_pipeline(X.iloc[train]).set_params(**search.best_params_), X.iloc[train], y.iloc[train], cv=cv, scoring=_scoring())
        record = {'owner': 'Person B', 'scenario': scenario, 'model': 'Random Forest', 'split': '5-fold CV (training only)', 'n_samples': len(train), 'seed': SEED, 'train_seconds': np.nan, 'cv_std_macro_f1': selected['test_macro_f1'].std()}
        record.update({k: selected['test_'+k].mean() for k in _scoring()})
        records.append(record)
        for split, idx in [('train', train), ('test', test)]:
            rec, report, matrix = evaluate_classifier(model, X.iloc[idx], y.iloc[idx], split, scenario, owner='Person B', model_name='Random Forest')
            records.append(rec); reports.append(report)
            if split == 'test': matrices.append(matrix)
        path = artifacts / f'random_forest_{scenario}.joblib'
        joblib.dump(model, path)
        assert np.array_equal(model.predict(X.iloc[test]), joblib.load(path).predict(X.iloc[test]))
        metadata = {'scenario': scenario, 'feature_columns': get_feature_columns(scenario), 'feature_types': {c: str(X[c].dtype) for c in X}, 'class_labels': list(CLASS_LABELS), 'estimator_classes': list(model.classes_), 'best_params': search.best_params_, 'sklearn_version': sklearn.__version__, 'pandas_version': pd.__version__, 'numpy_version': np.__version__, 'joblib_version': joblib.__version__}
        (artifacts / f'random_forest_{scenario}_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
        for name, fitted in [('Random Forest', model), ('Logistic Regression', joblib.load(artifacts / f'logistic_regression_{scenario}.joblib'))]:
            predictions.append(pd.DataFrame({'row_id': test, 'scenario': scenario, 'model': name, 'actual': y.iloc[test].to_numpy(), 'predicted': fitted.predict(X.iloc[test])}))
    metrics = pd.DataFrame(records).reindex(columns=METRIC_COLUMNS + ['cv_std_macro_f1'])
    metrics.to_csv(results / 'random_forest_metrics.csv', index=False)
    pd.concat([pd.read_csv(results / 'baseline_metrics.csv'), metrics], ignore_index=True).to_csv(results / 'model_comparison.csv', index=False)
    pd.concat(reports).to_csv(results / 'random_forest_classification_reports.csv', index=False)
    pd.concat(matrices).to_csv(results / 'random_forest_confusion_matrices.csv', index=False)
    pd.concat(predictions).to_csv(results / 'held_out_predictions.csv', index=False)
    return metrics
