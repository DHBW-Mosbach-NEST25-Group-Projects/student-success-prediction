"""Verify that the deployed pipelines reproduce the training-code held-out predictions.

By default every held-out row is checked for all four exported pipelines. Use
--row-id to print a single-row comparison for a live demo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "student_success.csv"
HELD_OUT_PATH = ROOT / "results" / "held_out_predictions.csv"
MODEL_FILE_KEYS = {"Logistic Regression": "logistic_regression", "Random Forest": "random_forest"}
SCENARIOS = ("enrollment_only", "first_semester")


def check_all() -> pd.DataFrame:
    """Return one summary row per pipeline: rows checked, mismatches and probability-sum range."""
    frame = pd.read_csv(DATA_PATH)
    held_out = pd.read_csv(HELD_OUT_PATH)
    summary = []
    for model_name, file_key in MODEL_FILE_KEYS.items():
        for scenario in SCENARIOS:
            pipeline = joblib.load(ROOT / "artifacts" / f"{file_key}_{scenario}.joblib")
            metadata = json.loads(
                (ROOT / "artifacts" / f"{file_key}_{scenario}_metadata.json").read_text(encoding="utf-8")
            )
            expected = held_out[(held_out["model"] == model_name) & (held_out["scenario"] == scenario)]
            if expected.empty:
                raise ValueError(f"No held-out predictions found for {model_name} / {scenario}.")
            inputs = frame.loc[expected["row_id"].to_numpy(), metadata["feature_columns"]]
            predicted = pipeline.predict(inputs)
            probability_sums = pipeline.predict_proba(inputs).sum(axis=1)
            summary.append(
                {
                    "model": model_name,
                    "scenario": scenario,
                    "rows_checked": len(expected),
                    "mismatches": int((predicted != expected["predicted"].to_numpy()).sum()),
                    "probabilities_sum_to_1": bool(np.allclose(probability_sums, 1.0)),
                }
            )
    return pd.DataFrame(summary)


def check_row(row_id: int, model_name: str, scenario: str) -> bool:
    frame = pd.read_csv(DATA_PATH)
    held_out = pd.read_csv(HELD_OUT_PATH)
    file_key = MODEL_FILE_KEYS[model_name]
    pipeline = joblib.load(ROOT / "artifacts" / f"{file_key}_{scenario}.joblib")
    metadata = json.loads((ROOT / "artifacts" / f"{file_key}_{scenario}_metadata.json").read_text(encoding="utf-8"))
    match = held_out[
        (held_out["model"] == model_name) & (held_out["scenario"] == scenario) & (held_out["row_id"] == row_id)
    ]
    if match.empty:
        raise ValueError(f"row_id={row_id} is not in the held-out predictions for {model_name} / {scenario}.")
    predicted = pipeline.predict(frame.loc[[row_id], metadata["feature_columns"]])[0]
    print(f"row_id: {row_id} | model: {model_name} | scenario: {scenario}")
    print(f"actual label: {match.iloc[0]['actual']}")
    print(f"expected from results file: {match.iloc[0]['predicted']}")
    print(f"predicted from serialized pipeline: {predicted}")
    return predicted == match.iloc[0]["predicted"]


def run(row_id: int | None, model_name: str, scenario: str) -> int:
    if row_id is not None:
        passed = check_row(row_id, model_name, scenario)
    else:
        summary = check_all()
        print(summary.to_string(index=False))
        passed = summary["mismatches"].eq(0).all() and summary["probabilities_sum_to_1"].all()
    print("PARITY CHECK PASSED" if passed else "PARITY CHECK FAILED")
    return 0 if passed else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row-id", type=int, default=None, help="Check one held-out row instead of all rows")
    parser.add_argument("--model", choices=list(MODEL_FILE_KEYS), default="Random Forest")
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="first_semester")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(run(row_id=args.row_id, model_name=args.model, scenario=args.scenario))
