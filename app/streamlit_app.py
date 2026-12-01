"""One-page Streamlit demo for Student Success prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "random_forest_first_semester.joblib"
MODEL_METADATA_PATH = ROOT / "artifacts" / "random_forest_first_semester_metadata.json"
FEATURE_METADATA_PATH = ROOT / "data" / "processed" / "feature_metadata.json"
DATA_PATH = ROOT / "data" / "processed" / "student_success.csv"
TARGET_COLUMN = "Target"

# Human-readable labels for selected encoded categorical inputs.
# Values remain numeric in the dataframe passed to the model.
CODE_LABELS: dict[str, dict[int, str]] = {
    "Marital status": {
        1: "single",
        2: "married",
        3: "widower",
        4: "divorced",
        5: "facto union",
        6: "legally separated",
    },
    "Daytime/evening attendance": {1: "daytime", 0: "evening"},
    "Displaced": {1: "yes", 0: "no"},
    "Educational special needs": {1: "yes", 0: "no"},
    "Gender": {1: "male", 0: "female"},
    "International": {1: "yes", 0: "no"},
    "Nacionality": {
        1: "Portuguese",
        2: "German",
        6: "Spanish",
        11: "Italian",
        13: "Dutch",
        14: "English",
        17: "Lithuanian",
        21: "Angolan",
        22: "Cape Verdean",
        24: "Guinean",
        25: "Mozambican",
        26: "Santomean",
        32: "Turkish",
        41: "Brazilian",
        62: "Romanian",
        100: "Moldova (Republic of)",
        101: "Mexican",
        103: "Ukrainian",
        105: "Russian",
        108: "Cuban",
        109: "Colombian",
    },
}


def _format_coded_option(feature: str, value: object) -> str:
    """Display coded categorical values as 'code - label' when labels exist."""
    try:
        code = int(value)
    except (TypeError, ValueError):
        return str(value)
    label = CODE_LABELS.get(feature, {}).get(code)
    if label is None:
        return str(code)
    return f"{code} - {label}"


@st.cache_resource
def load_model_and_metadata():
    """Load serialized pipeline and metadata once per app process."""
    model = joblib.load(MODEL_PATH)
    with MODEL_METADATA_PATH.open("r", encoding="utf-8") as handle:
        model_metadata = json.load(handle)
    with FEATURE_METADATA_PATH.open("r", encoding="utf-8") as handle:
        feature_metadata = json.load(handle)
    frame = pd.read_csv(DATA_PATH)
    return model, model_metadata, feature_metadata, frame


def _build_example_profiles(frame: pd.DataFrame, feature_columns: list[str]) -> dict[str, dict[str, object]]:
    """Create one realistic example profile per outcome from the dataset."""
    profiles: dict[str, dict[str, object]] = {}
    for label in ["Dropout", "Enrolled", "Graduate"]:
        matches = frame[frame[TARGET_COLUMN] == label]
        if matches.empty:
            continue
        row_id = int(matches.index[0])
        row_values = matches.iloc[0][feature_columns].to_dict()
        profile_name = f"{label} example (row {row_id})"
        profiles[profile_name] = {"row_id": row_id, "values": row_values}
    return profiles


def _input_widget(
    feature: str,
    default_value: object,
    numeric_columns: set[str],
    frame: pd.DataFrame,
) -> object:
    """Render a sensible widget based on feature semantics."""
    if feature in numeric_columns:
        numeric_series = pd.to_numeric(frame[feature], errors="coerce")
        min_value = float(numeric_series.min())
        max_value = float(numeric_series.max())
        is_float_feature = pd.api.types.is_float_dtype(numeric_series)

        if is_float_feature:
            default_float = float(default_value)
            return st.number_input(
                feature,
                min_value=min_value,
                max_value=max_value,
                value=default_float,
                step=0.1,
                format="%.2f",
            )
        return int(
            st.number_input(
                feature,
                min_value=int(min_value),
                max_value=int(max_value),
                value=int(default_value),
                step=1,
            )
        )

    options = sorted(frame[feature].dropna().unique().tolist())
    default_option = default_value if default_value in options else options[0]
    return st.selectbox(
        feature,
        options=options,
        index=options.index(default_option),
        format_func=lambda value: _format_coded_option(feature, value),
    )


def _coerce_dtypes(input_frame: pd.DataFrame, feature_types: dict[str, str]) -> pd.DataFrame:
    """Apply training-time dtypes from artifact metadata before inference."""
    for column, dtype_name in feature_types.items():
        if column not in input_frame.columns:
            continue
        if dtype_name.startswith("int"):
            input_frame[column] = input_frame[column].astype("int64")
        elif dtype_name.startswith("float"):
            input_frame[column] = input_frame[column].astype("float64")
    return input_frame


def main() -> None:
    st.set_page_config(page_title="Student Success Predictor", layout="wide")
    st.title("Student Success Predictor")
    st.caption(
        "Predicts recorded outcome labels (Dropout, Enrolled, Graduate) "
        "using the merged first-semester Random Forest pipeline."
    )
    st.caption(
        "Some fields are official UCI categorical codes. Where available, the app shows "
        "human-readable labels next to each code."
    )

    try:
        model, model_metadata, feature_metadata, frame = load_model_and_metadata()
    except FileNotFoundError as error:
        st.error(f"Missing required artifact or data file: {error}")
        st.stop()

    feature_columns = model_metadata["feature_columns"]
    feature_types = model_metadata["feature_types"]
    semantic_numeric = set(feature_metadata["first_semester"]["numeric_columns"])

    profiles = _build_example_profiles(frame, feature_columns)
    profile_names = list(profiles.keys())
    if not profile_names:
        st.error("No example profiles were found in the processed dataset.")
        st.stop()
    selected_profile_name = st.selectbox("Choose an example profile", options=profile_names)
    selected_profile = profiles[selected_profile_name]

    st.write("Edit values, then click **Predict outcome**.")

    with st.form("student_profile_form"):
        current_values: dict[str, object] = {}
        left_col, right_col = st.columns(2)

        midpoint = (len(feature_columns) + 1) // 2
        for index, feature in enumerate(feature_columns):
            container = left_col if index < midpoint else right_col
            with container:
                current_values[feature] = _input_widget(
                    feature=feature,
                    default_value=selected_profile["values"][feature],
                    numeric_columns=semantic_numeric,
                    frame=frame,
                )

        submit = st.form_submit_button("Predict outcome")

    if submit:
        input_frame = pd.DataFrame([current_values], columns=feature_columns)
        input_frame = _coerce_dtypes(input_frame, feature_types)

        prediction = model.predict(input_frame)[0]
        st.subheader(f"Predicted outcome: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_frame)[0]
            probability_frame = pd.DataFrame(
                {
                    "Class": model.classes_,
                    "Probability": probabilities,
                }
            ).sort_values("Probability", ascending=False)
            st.dataframe(probability_frame, hide_index=True, use_container_width=True)

        reference_row_id = int(selected_profile["row_id"])
        reference_row = frame.loc[[reference_row_id], feature_columns]
        reference_prediction = model.predict(reference_row)[0]
        st.info(
            "Reference parity check: selected dataset row "
            f"{reference_row_id} predicts **{reference_prediction}** with the same pipeline."
        )

    st.markdown("---")
    st.caption(
        "This app predicts recorded final outcomes, not exact dropout timing. "
        "Use as an educational demo, not an intervention system."
    )


if __name__ == "__main__":
    main()
