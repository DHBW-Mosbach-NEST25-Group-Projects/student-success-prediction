"""Create the validated shared dataset, feature metadata, and frozen split."""

import json
from pathlib import Path

import pandas as pd

from student_success.data import PROJECT_ROOT, dataset_fingerprint, validate_dataset
from student_success.features import SCENARIOS, get_column_types
from student_success.split import save_split_indices

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "uci_697_source" / "data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    frame = pd.read_csv(RAW_PATH, sep=";")
    frame.columns = [column.replace("\ufeff", "").strip() for column in frame.columns]
    validate_dataset(frame)
    fingerprint = dataset_fingerprint(frame)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed_path = PROCESSED_DIR / "student_success.csv"
    split_path = PROCESSED_DIR / "split_indices.npz"
    split_metadata_path = PROCESSED_DIR / "split_metadata.json"
    if processed_path.exists():
        existing = pd.read_csv(processed_path)
        if dataset_fingerprint(existing) != fingerprint:
            raise ValueError(
                "Prepared data differs from the committed dataset. Refusing to overwrite "
                "the frozen split because row positions may no longer align."
            )
    frame.to_csv(PROCESSED_DIR / "student_success.csv", index=False)
    if not split_path.exists():
        save_split_indices(
            frame["Target"], split_path, split_metadata_path, dataset_fingerprint=fingerprint
        )
    else:
        metadata = json.loads(split_metadata_path.read_text(encoding="utf-8"))
        saved_fingerprint = metadata.get("dataset_fingerprint")
        if saved_fingerprint not in (None, fingerprint):
            raise ValueError("Frozen split metadata does not match the processed dataset fingerprint.")
        metadata["dataset_fingerprint"] = fingerprint
        split_metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    feature_metadata = {}
    for scenario, columns in SCENARIOS.items():
        categorical, numeric = get_column_types(scenario)
        feature_metadata[scenario] = {
            "feature_columns": columns,
            "categorical_columns": categorical,
            "numeric_columns": numeric,
        }
    (PROCESSED_DIR / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, indent=2) + "\n", encoding="utf-8"
    )
    (PROCESSED_DIR / "dataset_metadata.json").write_text(
        json.dumps(
            {
                "n_rows": int(len(frame)),
                "n_columns": int(len(frame.columns)),
                "dataset_fingerprint": fingerprint,
                "fingerprint_method": "SHA-256 of UTF-8 CSV with original row and column order",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Validated {frame.shape[0]} rows and {frame.shape[1]} columns.")


if __name__ == "__main__":
    main()
