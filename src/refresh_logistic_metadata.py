"""Add current schema/version metadata to persisted LR pipelines without refitting."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from student_success.data import load_dataset
from student_success.features import get_feature_columns

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"


def refresh_metadata() -> None:
    """Update JSON sidecars without claiming refresh versions are training versions."""
    frame = load_dataset()
    for scenario in ("enrollment_only", "first_semester"):
        columns = get_feature_columns(scenario)
        pipeline = joblib.load(ARTIFACTS_DIR / f"logistic_regression_{scenario}.joblib")
        path = ARTIFACTS_DIR / f"logistic_regression_{scenario}_metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.update(
            {
                "feature_types": {column: str(frame[column].dtype) for column in columns},
                "estimator_classes": list(pipeline.classes_),
                "sklearn_version": sklearn.__version__,
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "joblib_version": joblib.__version__,
                "version_fields_provenance": "metadata refresh environment; original training versions not recorded",
                "training_environment": "not recorded at original fit",
                "metadata_refresh_environment": {
                    "sklearn_version": sklearn.__version__,
                    "pandas_version": pd.__version__,
                    "numpy_version": np.__version__,
                    "joblib_version": joblib.__version__,
                },
            }
        )
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    refresh_metadata()
    print("Updated Logistic Regression metadata sidecars; model binaries were not modified.")
