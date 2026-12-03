"""Create out-of-fold validation probabilities for threshold and calibration views.

Only the frozen training split is used. Each exported pipeline is cloned (same
hyperparameters, unfitted) and evaluated with the project's 5-fold stratified
cross-validation, so the held-out test set is never used for threshold choice.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "student_success.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "split_indices.npz"
OUTPUT_PATH = ROOT / "results" / "validation_oof_probabilities.csv"
SEED = 42
MODELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}
SCENARIOS = ("enrollment_only", "first_semester")


def run() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH)
    train_index = np.load(SPLIT_PATH)["train_index"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    parts = []
    for model_key, model_name in MODELS.items():
        for scenario in SCENARIOS:
            pipeline = joblib.load(ROOT / "artifacts" / f"{model_key}_{scenario}.joblib")
            metadata = json.loads(
                (ROOT / "artifacts" / f"{model_key}_{scenario}_metadata.json").read_text(encoding="utf-8")
            )
            X = frame.loc[train_index, metadata["feature_columns"]]
            y = frame.loc[train_index, "Target"]
            probabilities = cross_val_predict(clone(pipeline), X, y, cv=cv, method="predict_proba")
            part = pd.DataFrame(probabilities, columns=[f"p_{label}" for label in pipeline.classes_]).round(5)
            part.insert(0, "actual", y.to_numpy())
            part.insert(0, "model", model_name)
            part.insert(0, "scenario", scenario)
            part.insert(0, "row_id", train_index)
            parts.append(part)
            print(f"{model_name} / {scenario}: {len(part)} out-of-fold rows")
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH.relative_to(ROOT)}")
    return result


if __name__ == "__main__":
    run()
