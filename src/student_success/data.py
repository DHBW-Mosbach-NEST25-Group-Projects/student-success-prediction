"""Dataset loading and validation."""

from pathlib import Path
import hashlib
import json

import pandas as pd

from . import CLASS_LABELS, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "student_success.csv"
EXPECTED_ROWS = 4424
EXPECTED_COLUMNS = 37
EXPECTED_COLUMN_NAMES = (
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
    TARGET_COLUMN,
)
EXPECTED_CLASS_COUNTS = {"Dropout": 1421, "Enrolled": 794, "Graduate": 2209}


def validate_dataset(frame: pd.DataFrame) -> None:
    """Raise ValueError when the shared dataset does not match the UCI contract."""
    if frame.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows and {EXPECTED_COLUMNS} columns; got {frame.shape}."
        )
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    if tuple(frame.columns) != EXPECTED_COLUMN_NAMES:
        raise ValueError("Dataset columns do not match the validated UCI schema and order.")
    labels = set(frame[TARGET_COLUMN].unique())
    if labels != set(CLASS_LABELS):
        raise ValueError(f"Unexpected target labels: {sorted(labels)}")
    if frame.isna().any().any():
        raise ValueError("The validated shared dataset must not contain missing cells.")
    if frame.duplicated().any():
        raise ValueError("The validated shared dataset must not contain duplicate rows.")
    class_counts = frame[TARGET_COLUMN].value_counts().to_dict()
    if class_counts != EXPECTED_CLASS_COUNTS:
        raise ValueError(f"Unexpected target class counts: {class_counts}")


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Return a row-order-sensitive SHA-256 fingerprint of the validated table."""
    validate_dataset(frame)
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_dataset_fingerprint(frame: pd.DataFrame, metadata_path: str | Path) -> None:
    """Reject tables whose contents or row order differ from the frozen split."""
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise ValueError(f"Frozen split metadata is missing: {metadata_path}")
    expected = json.loads(metadata_path.read_text(encoding="utf-8")).get("dataset_fingerprint")
    if not expected:
        raise ValueError(f"Frozen split metadata has no dataset fingerprint: {metadata_path}")
    if dataset_fingerprint(frame) != expected:
        raise ValueError(
            "Dataset fingerprint does not match the frozen split: rows may have been "
            "reordered or modified. Restore the original processed dataset."
        )


def load_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the checked dataset used by every model and scenario."""
    frame = pd.read_csv(path)
    validate_dataset(frame)
    metadata_path = Path(path).parent / "split_metadata.json"
    if Path(path).resolve() == DEFAULT_DATA_PATH.resolve() or metadata_path.exists():
        verify_dataset_fingerprint(frame, metadata_path)
    return frame


def get_features_and_target(frame: pd.DataFrame, feature_columns: list[str]):
    """Return a feature frame in the requested order and the target series."""
    missing = set(feature_columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing requested columns: {sorted(missing)}")
    return frame.loc[:, feature_columns].copy(), frame[TARGET_COLUMN].copy()
