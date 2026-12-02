"""Official UCI categorical labels reusable by user interfaces and documentation."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATEGORY_LABELS_PATH = PROJECT_ROOT / "data" / "processed" / "category_labels.json"


def load_category_labels() -> dict[str, dict[str, str]]:
    """Load the UCI-coded category labels without changing model input values."""
    payload = json.loads(CATEGORY_LABELS_PATH.read_text(encoding="utf-8"))
    return {
        column: mapping
        for column, mapping in payload.items()
        if isinstance(mapping, dict)
    }


def format_category_value(column: str, value: object) -> str:
    """Return a human-readable UCI label while retaining the original numeric code."""
    labels = load_category_labels().get(column, {})
    label = labels.get(str(value))
    return f"{value} - {label}" if label else str(value)
