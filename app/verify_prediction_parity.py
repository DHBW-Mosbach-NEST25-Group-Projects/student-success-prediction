"""Verify app inference parity against Person B held-out predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "random_forest_first_semester.joblib"
MODEL_METADATA_PATH = ROOT / "artifacts" / "random_forest_first_semester_metadata.json"
DATA_PATH = ROOT / "data" / "processed" / "student_success.csv"
HELD_OUT_PATH = ROOT / "results" / "held_out_predictions.csv"


def run(row_id: int | None = None) -> int:
    model = joblib.load(MODEL_PATH)
    with MODEL_METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    feature_columns = metadata["feature_columns"]

    held_out = pd.read_csv(HELD_OUT_PATH)
    subset = held_out[
        (held_out["scenario"] == "first_semester")
        & (held_out["model"] == "Random Forest")
    ].copy()
    if subset.empty:
        raise ValueError("No held-out predictions found for first_semester Random Forest.")

    if row_id is None:
        row_id = int(subset.iloc[0]["row_id"])

    row_match = subset[subset["row_id"] == row_id]
    if row_match.empty:
        raise ValueError(f"row_id={row_id} is not present in held-out first-semester RF rows.")

    expected_prediction = row_match.iloc[0]["predicted"]
    actual_label = row_match.iloc[0]["actual"]

    frame = pd.read_csv(DATA_PATH)
    inference_row = frame.loc[[row_id], feature_columns]
    predicted = model.predict(inference_row)[0]

    print(f"row_id: {row_id}")
    print(f"actual label: {actual_label}")
    print(f"expected from results file: {expected_prediction}")
    print(f"predicted from serialized pipeline: {predicted}")

    if predicted != expected_prediction:
        print("PARITY CHECK FAILED")
        return 1

    print("PARITY CHECK PASSED")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-id", type=int, default=None, help="Held-out row ID to verify")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(run(row_id=args.row_id))
