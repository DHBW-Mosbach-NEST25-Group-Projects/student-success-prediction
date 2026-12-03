"""Interactive Streamlit research demo for Student Success prediction."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
FEATURE_METADATA_PATH = ROOT / "data" / "processed" / "feature_metadata.json"
CATEGORY_LABELS_PATH = ROOT / "data" / "processed" / "category_labels.json"
DATA_PATH = ROOT / "data" / "processed" / "student_success.csv"
MODEL_COMPARISON_PATH = ROOT / "results" / "model_comparison.csv"
MAJORITY_METRICS_PATH = ROOT / "results" / "majority_class_metrics.csv"
HELD_OUT_PATH = ROOT / "results" / "held_out_predictions.csv"
VALIDATION_PROBABILITIES_PATH = ROOT / "results" / "validation_oof_probabilities.csv"
CONFUSION_MATRIX_PATHS = [
    ROOT / "results" / "logistic_regression_confusion_matrices.csv",
    ROOT / "results" / "random_forest_confusion_matrices.csv",
]
FIGURES_DIR = ROOT / "figures"
TARGET_COLUMN = "Target"
REPO_URL = "https://github.com/DHBW-Mosbach-NEST25-Group-Projects/student-success-prediction"
UCI_URL = "https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success"

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_SCALE = alt.Scale(domain=CLASS_ORDER, range=["#c0392b", "#e69f00", "#2a9d8f"])
MODEL_NAMES = ["Random Forest", "Logistic Regression"]

APPROVED = "Curricular units 1st sem (approved)"
ENROLLED = "Curricular units 1st sem (enrolled)"
EVALUATIONS = "Curricular units 1st sem (evaluations)"
GRADE = "Curricular units 1st sem (grade)"
WHAT_IF_FEATURES = [APPROVED, EVALUATIONS, GRADE]
ANALYSIS_FEATURES = [ENROLLED, APPROVED, EVALUATIONS, GRADE, "Admission grade", "Age at enrollment"]

UI_LABELS = {
    "Nacionality": "Nationality",
    "Admission grade": "Admission grade (0–200)",
    "Previous qualification (grade)": "Previous qualification grade (0–200)",
    "Age at enrollment": "Age at enrollment (years)",
    "Curricular units 1st sem (credited)": "Semester 1: units credited",
    ENROLLED: "Semester 1: units enrolled",
    EVALUATIONS: "Semester 1: evaluations taken",
    APPROVED: "Semester 1: units approved",
    GRADE: "Semester 1: average grade (0–20)",
    "Curricular units 1st sem (without evaluations)": "Semester 1: units without evaluations",
}

HELP_TEXT = {
    "Curricular units 1st sem (credited)": "Curricular units recognised from previous studies.",
    ENROLLED: "Curricular units the student enrolled in during the first semester.",
    EVALUATIONS: "Number of assessments the student took in the first semester.",
    APPROVED: "Curricular units passed in the first semester. Cannot exceed units enrolled or evaluations taken.",
    GRADE: "Average grade of the first semester on the Portuguese 0–20 scale; 0 when no unit was approved.",
    "Curricular units 1st sem (without evaluations)": "Enrolled units for which the student took no assessment.",
    "Admission grade": "Admission score on a 0–200 scale (dataset range 95–190).",
    "Previous qualification (grade)": "Grade of the previous qualification on a 0–200 scale.",
    "Application order": "Preference rank of this course in the application: 0 = first choice, 9 = last choice.",
    "Application mode": "Admission route (official UCI category).",
    "Course": "Degree programme the student enrolled in.",
    "Daytime/evening attendance": "Whether classes are attended during the day or in the evening.",
    "Age at enrollment": "Age in years when the student enrolled.",
    "Marital status": "Marital status at enrollment.",
    "Nacionality": "Nationality as recorded in the dataset.",
    "Gender": "Gender as recorded in the dataset.",
    "International": "Whether the student is recorded as international.",
    "Displaced": "Whether the student is recorded as displaced (living away from home).",
    "Educational special needs": "Whether the student has recorded special educational needs.",
    "Previous qualification": "Highest qualification obtained before enrolling.",
    "Mother's qualification": "Mother's highest qualification (official UCI category).",
    "Father's qualification": "Father's highest qualification (official UCI category).",
    "Mother's occupation": "Mother's occupation (official UCI category).",
    "Father's occupation": "Father's occupation (official UCI category).",
}

SCENARIO_LABELS = {
    "enrollment_only": "Enrollment only (18 inputs)",
    "first_semester": "First semester (24 inputs)",
}

MODEL_FILE_KEYS = {"Logistic Regression": "logistic_regression", "Random Forest": "random_forest"}
MODEL_PATHS = {
    (model_name, scenario): {
        "pipeline": ROOT / "artifacts" / f"{file_key}_{scenario}.joblib",
        "metadata": ROOT / "artifacts" / f"{file_key}_{scenario}_metadata.json",
    }
    for model_name, file_key in MODEL_FILE_KEYS.items()
    for scenario in SCENARIO_LABELS
}

FIELD_GROUPS = {
    "Academic performance": [
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
    ],
    "Enrollment and admission": [
        "Application mode",
        "Application order",
        "Course",
        "Daytime/evening attendance",
        "Admission grade",
    ],
    "Personal details": [
        "Marital status",
        "Nacionality",
        "Gender",
        "Age at enrollment",
        "International",
        "Displaced",
        "Educational special needs",
    ],
    "Previous education": [
        "Previous qualification",
        "Previous qualification (grade)",
    ],
    "Family background": [
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    ],
}


@st.cache_resource
def load_models_and_metadata() -> dict[tuple[str, str], dict[str, object]]:
    """Load all pipelines and metadata once per app process."""
    loaded: dict[tuple[str, str], dict[str, object]] = {}
    for key, paths in MODEL_PATHS.items():
        pipeline = joblib.load(paths["pipeline"])
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        loaded[key] = {"pipeline": pipeline, "metadata": metadata}
    return loaded


@st.cache_data
def load_data_assets() -> dict[str, object]:
    """Load shared tables and mappings used across tabs."""
    feature_metadata = json.loads(FEATURE_METADATA_PATH.read_text(encoding="utf-8"))
    category_labels = json.loads(CATEGORY_LABELS_PATH.read_text(encoding="utf-8"))
    return {
        "feature_metadata": feature_metadata,
        "category_labels": category_labels,
        "frame": pd.read_csv(DATA_PATH),
        "model_comparison": pd.read_csv(MODEL_COMPARISON_PATH),
        "majority": pd.read_csv(MAJORITY_METRICS_PATH),
        "held_out": pd.read_csv(HELD_OUT_PATH),
        "validation": pd.read_csv(VALIDATION_PROBABILITIES_PATH),
        "confusion": pd.concat([pd.read_csv(path) for path in CONFUSION_MATRIX_PATHS], ignore_index=True),
    }


def _format_coded_option(feature: str, value: object, category_labels: dict[str, dict[str, str]]) -> str:
    """Display coded categorical values as 'code - label' when official labels exist."""
    try:
        code = int(value)
    except (TypeError, ValueError):
        return str(value)
    label = category_labels.get(feature, {}).get(str(code))
    if label is None:
        return str(code)
    return f"{code} - {label}"


def _display_feature_name(feature: str) -> str:
    """Return user-facing label while preserving model-facing raw column names."""
    return UI_LABELS.get(feature, feature)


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


def _build_example_profiles(
    frame: pd.DataFrame, held_out: pd.DataFrame, feature_columns: list[str]
) -> dict[str, dict[str, object]]:
    """Pick held-out test students: one verified correct case per class plus one typical Enrolled error."""
    first_semester = held_out[held_out["scenario"] == "first_semester"]
    predicted = first_semester.pivot(index="row_id", columns="model", values="predicted")
    actual = first_semester.drop_duplicates("row_id").set_index("row_id")["actual"].reindex(predicted.index)
    both_correct = predicted.eq(actual, axis=0).all(axis=1)

    picks: list[tuple[int, str, str, str]] = []
    for label in CLASS_ORDER:
        rows = predicted.index[both_correct & (actual == label)]
        if len(rows):
            picks.append((int(rows[0]), label, "", "both first-semester models predict it correctly"))
    hard_rows = predicted.index[(actual == "Enrolled") & predicted.eq("Graduate").all(axis=1)]
    if len(hard_rows):
        picks.append(
            (int(hard_rows[0]), "Enrolled", " (hard case)", "both first-semester models wrongly predict Graduate, the most common Enrolled error")
        )

    profiles: dict[str, dict[str, object]] = {}
    for row_id, label, suffix, note in picks:
        profiles[f"Held-out student #{row_id} – recorded {label}{suffix}"] = {
            "row_id": row_id,
            "recorded_target": label,
            "note": note,
            "values": frame.loc[row_id, feature_columns].to_dict(),
        }
    return profiles


def _profile_summary(profile: dict[str, object]) -> str:
    values = profile["values"]
    return (
        f"{int(values[APPROVED])}/{int(values[ENROLLED])} semester-1 units approved, "
        f"average grade {values[GRADE]:.1f}/20, admission grade {values['Admission grade']:.1f}/200, "
        f"age {int(values['Age at enrollment'])}. Chosen because {profile['note']}."
    )


def _logical_input_errors(values: dict[str, object]) -> list[str]:
    """Constraints that hold for all 4,424 recorded students (checked against the dataset)."""
    if APPROVED not in values:
        return []
    approved, enrolled = values[APPROVED], values[ENROLLED]
    evaluations, grade = values[EVALUATIONS], values[GRADE]
    errors = []
    if approved > enrolled:
        errors.append("Units approved cannot exceed units enrolled.")
    if approved > evaluations:
        errors.append("Units approved cannot exceed evaluations taken.")
    if approved == 0 and grade > 0:
        errors.append("Average grade must be 0 when no unit is approved.")
    if approved > 0 and grade == 0:
        errors.append("Average grade must be above 0 when units are approved.")
    return errors


def _predict(bundle: dict[str, object], values: dict[str, object]) -> dict[str, object]:
    """Run the exported pipeline on one student using the artifact's column order and dtypes."""
    columns = bundle["metadata"]["feature_columns"]
    input_frame = pd.DataFrame([{column: values[column] for column in columns}], columns=columns)
    input_frame = _coerce_dtypes(input_frame, bundle["metadata"]["feature_types"])
    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba(input_frame)[0]
    return {
        "predicted": pipeline.predict(input_frame)[0],
        "probabilities": {label: float(p) for label, p in zip(pipeline.classes_, probabilities)},
    }


def _input_widget(
    feature: str,
    default_value: object,
    numeric_columns: set[str],
    frame: pd.DataFrame,
    category_labels: dict[str, dict[str, str]],
    widget_key: str,
) -> object:
    """Render one input widget with model-safe values and user-friendly labels."""
    label = _display_feature_name(feature)
    if feature in numeric_columns:
        numeric_series = pd.to_numeric(frame[feature], errors="coerce")
        min_value = float(numeric_series.min())
        max_value = float(numeric_series.max())
        is_float_feature = pd.api.types.is_float_dtype(numeric_series)

        if is_float_feature:
            return st.number_input(
                label,
                min_value=min_value,
                max_value=max_value,
                value=float(default_value),
                step=0.1,
                format="%.2f",
                help=HELP_TEXT.get(feature),
                key=widget_key,
            )
        return int(
            st.number_input(
                label,
                min_value=int(min_value),
                max_value=int(max_value),
                value=int(default_value),
                step=1,
                help=HELP_TEXT.get(feature),
                key=widget_key,
            )
        )

    options = sorted(frame[feature].dropna().unique().tolist())
    default_option = default_value if default_value in options else options[0]
    return st.selectbox(
        label,
        options=options,
        index=options.index(default_option),
        format_func=lambda value: _format_coded_option(feature, value, category_labels),
        help=HELP_TEXT.get(feature),
        key=widget_key,
    )


def _test_macro_f1(model_comparison: pd.DataFrame) -> pd.Series:
    test_rows = model_comparison[model_comparison["split"] == "test"]
    return test_rows.set_index(["model", "scenario"])["macro_f1"]


def _render_overview(frame: pd.DataFrame, model_comparison: pd.DataFrame, majority: pd.DataFrame) -> None:
    """Show research question, data, timing, outcomes and the headline finding."""
    st.subheader("Research question")
    st.write(
        "How much better can we predict a student's recorded outcome (Dropout, Enrolled or Graduate) "
        "when first-semester academic results are added to the information available at enrollment?"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{len(frame):,}")
    c2.metric("Held-out test students", "885")
    c3.metric("Outcome classes", "3")
    c4.metric("Model inputs", "18 / 24")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Data source**")
        st.markdown(
            f"[UCI dataset 697 \u2013 Predict Students' Dropout and Academic Success]({UCI_URL}) "
            "(Realinho, Vieira Martins, Machado and Baptista, 2021; CC BY 4.0). "
            "Records of undergraduate students from one higher-education institution in Portugal."
        )
        st.markdown("**Prediction timing (two cutoffs)**")
        st.markdown(
            "| Cutoff | Inputs | What the model knows |\n"
            "|---|---|---|\n"
            "| Enrollment only | 18 | Application, admission, personal and family background |\n"
            "| After semester 1 | 24 | The 18 enrollment inputs plus six semester-1 results |\n\n"
            "Second-semester results are excluded because they lie in the future. Financial-status and "
            "macroeconomic columns are excluded because their timing is not documented."
        )
        st.markdown("**Recorded outcomes**")
        st.markdown(
            "- **Dropout** \u2013 left the programme without completing it.\n"
            "- **Enrolled** \u2013 still enrolled at the end of the normal course duration. "
            "This is *not* a failure; the student simply had not finished yet.\n"
            "- **Graduate** \u2013 completed the degree."
        )
    with right:
        counts = frame[TARGET_COLUMN].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
        distribution = pd.DataFrame({"Outcome": CLASS_ORDER, "Students": counts.to_numpy()})
        distribution["Share"] = distribution["Students"] / distribution["Students"].sum()
        base = alt.Chart(distribution, title="Class distribution (all 4,424 students)").encode(
            x=alt.X("Outcome:N", sort=CLASS_ORDER, title=None),
            y=alt.Y("Students:Q"),
        )
        bars = base.mark_bar().encode(
            color=alt.Color("Outcome:N", scale=CLASS_SCALE, legend=None),
            tooltip=["Outcome", "Students", alt.Tooltip("Share:Q", format=".1%")],
        )
        labels = base.mark_text(dy=-8).encode(text=alt.Text("Share:Q", format=".1%"))
        st.altair_chart((bars + labels).properties(height=300), use_container_width=True)

    macro_f1 = _test_macro_f1(model_comparison)
    gains = [macro_f1[(name, "first_semester")] - macro_f1[(name, "enrollment_only")] for name in MODEL_NAMES]
    gaps = [abs(macro_f1[("Random Forest", s)] - macro_f1[("Logistic Regression", s)]) for s in SCENARIO_LABELS]
    majority_f1 = majority.loc[majority["split"] == "test", "macro_f1"].iloc[0]
    st.info(
        f"**Headline finding:** adding first-semester results raised held-out macro-F1 by "
        f"{min(gains):.3f}\u2013{max(gains):.3f} for both algorithms, while switching algorithm changed macro-F1 "
        f"by at most {max(gaps):.3f}. *When* we predict matters far more than *which* algorithm we use. "
        f"All four models clearly beat the majority-class benchmark (macro-F1 {majority_f1:.3f})."
    )
    st.caption(
        "Macro-F1 is the equal-weight average of the F1 scores for Dropout, Enrolled and Graduate. "
        "Accuracy alone would reward predicting the large Graduate class and hide errors on the smaller Enrolled class."
    )
    st.markdown(f"Code, data pipeline and documentation: [GitHub repository]({REPO_URL})")

    with st.expander("Why semester 1 helps (EDA figure)"):
        st.image(str(FIGURES_DIR / "eda" / "04_first_semester_performance.png"), use_container_width=True)


def _render_model_comparison(model_comparison: pd.DataFrame, majority: pd.DataFrame) -> None:
    """Show held-out performance across all four configurations plus the majority benchmark."""
    st.subheader("Held-out comparison (same 885 test students)")
    st.caption(
        "All configurations use the same frozen stratified 80/20 split (seed 42). Hyperparameters were chosen "
        "with 5-fold cross-validation on the training split only; the test split was used once for these numbers."
    )
    input_labels = {"enrollment_only": "Enrollment (18)", "first_semester": "Enrollment + semester 1 (24)"}
    cv_macro_f1 = model_comparison[model_comparison["split"].str.startswith("5-fold")].set_index(
        ["model", "scenario"]
    )["macro_f1"]

    rows = []
    for _, row in model_comparison[model_comparison["split"] == "test"].iterrows():
        rows.append(
            {
                "Model": row["model"],
                "Inputs": input_labels[row["scenario"]],
                "Accuracy": row["accuracy"] * 100,
                "Macro-F1": row["macro_f1"],
                "CV macro-F1 (train)": cv_macro_f1.get((row["model"], row["scenario"])),
                "Dropout precision": row["dropout_precision"] * 100,
                "Dropout recall": row["dropout_recall"] * 100,
            }
        )
    majority_row = majority[majority["split"] == "test"].iloc[0]
    rows.append(
        {
            "Model": "Majority class (benchmark)",
            "Inputs": "None \u2013 always predicts Graduate",
            "Accuracy": majority_row["accuracy"] * 100,
            "Macro-F1": majority_row["macro_f1"],
            "CV macro-F1 (train)": None,
            "Dropout precision": majority_row["dropout_precision"] * 100,
            "Dropout recall": majority_row["dropout_recall"] * 100,
        }
    )
    table = pd.DataFrame(rows)
    percent = {"format": "%.1f%%", "min_value": 0, "max_value": 100}
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", **percent),
            "Macro-F1": st.column_config.ProgressColumn("Macro-F1", format="%.3f", min_value=0, max_value=1),
            "CV macro-F1 (train)": st.column_config.NumberColumn("CV macro-F1 (train)", format="%.3f"),
            "Dropout precision": st.column_config.ProgressColumn("Dropout precision", **percent),
            "Dropout recall": st.column_config.ProgressColumn("Dropout recall", **percent),
        },
    )

    chart_data = table[table["Model"].isin(MODEL_NAMES)]
    bars = (
        alt.Chart(chart_data, title="Held-out macro-F1 (dashed line = majority benchmark)")
        .mark_bar()
        .encode(
            x=alt.X("Inputs:N", title=None, sort=list(input_labels.values())),
            xOffset=alt.XOffset("Model:N"),
            y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
            tooltip=["Model", "Inputs", alt.Tooltip("Macro-F1:Q", format=".3f")],
        )
    )
    benchmark = (
        alt.Chart(pd.DataFrame({"Macro-F1": [majority_row["macro_f1"]]}))
        .mark_rule(strokeDash=[6, 4], color="gray")
        .encode(y="Macro-F1:Q")
    )
    st.altair_chart((bars + benchmark).properties(height=320), use_container_width=True)

    st.markdown(
        "**Interpretation.** Moving from enrollment-only to first-semester inputs improves macro-F1 by about 0.15 "
        "for both algorithms. Logistic Regression and Random Forest differ by less than 0.01 at each cutoff, so the "
        "information available at prediction time matters much more than the algorithm. Random Forest scores 1.0 "
        "on its own training data but not higher than Logistic Regression on held-out data, so training scores "
        "overstate its performance. Error details are in the **Errors & Limitations** tab."
    )


def _confusion_matrix(confusion: pd.DataFrame, model_name: str, scenario: str) -> pd.DataFrame:
    selected = confusion[
        (confusion["model"] == model_name) & (confusion["scenario"] == scenario) & (confusion["split"] == "test")
    ]
    matrix = selected.pivot(index="actual", columns="predicted", values="count")
    return matrix.reindex(index=CLASS_ORDER, columns=CLASS_ORDER).fillna(0).astype(int)


def _render_errors_and_limitations(assets: dict[str, object]) -> None:
    """Confusion matrix, error analysis, threshold/calibration views and responsible-use notes."""
    frame: pd.DataFrame = assets["frame"]
    held_out: pd.DataFrame = assets["held_out"]

    st.subheader("Where the models succeed and where they fail")
    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", MODEL_NAMES, key="errors_model")
    scenario = c2.selectbox(
        "Inputs", list(SCENARIO_LABELS), index=1, format_func=SCENARIO_LABELS.get, key="errors_scenario"
    )

    matrix = _confusion_matrix(assets["confusion"], model_name, scenario)
    support = matrix.sum(axis=1)
    correct = pd.Series({label: matrix.loc[label, label] for label in CLASS_ORDER})
    recall = correct / support
    precision = (correct / matrix.sum(axis=0)).fillna(0)
    f1 = (2 * precision * recall / (precision + recall)).fillna(0)

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix (counts)** \u2013 rows: actual, columns: predicted")
        st.dataframe(matrix.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)
    with right:
        st.markdown("**Row percentages** \u2013 share of each actual class")
        row_share = matrix.div(support, axis=0)
        st.dataframe(
            row_share.style.format("{:.1%}").background_gradient(cmap="Blues", axis=None),
            use_container_width=True,
        )

    per_class = pd.DataFrame(
        {"Precision": precision, "Recall": recall, "F1": f1, "Students": support}
    ).rename_axis("Outcome")
    st.dataframe(
        per_class.style.format({"Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.3f}"}),
        use_container_width=True,
    )

    st.markdown(
        f"- Graduate recall is **{recall['Graduate']:.1%}** ({correct['Graduate']}/{support['Graduate']}); "
        f"Dropout recall is **{recall['Dropout']:.1%}** ({correct['Dropout']}/{support['Dropout']}); "
        f"Enrolled recall is only **{recall['Enrolled']:.1%}** ({correct['Enrolled']}/{support['Enrolled']}).\n"
        f"- The model misses **{support['Dropout'] - correct['Dropout']}** actual Dropout students "
        f"({matrix.loc['Dropout', 'Graduate']} predicted Graduate, {matrix.loc['Dropout', 'Enrolled']} predicted Enrolled).\n"
        f"- Of the {support['Enrolled']} Enrolled students, **{matrix.loc['Enrolled', 'Graduate']}** are predicted "
        f"Graduate and **{matrix.loc['Enrolled', 'Dropout']}** Dropout. These are real limitations, reported rather than hidden."
    )

    st.markdown("#### Why is Enrolled hard? Correct vs. misclassified Enrolled students")
    predictions = held_out[(held_out["model"] == model_name) & (held_out["scenario"] == scenario)]
    merged = predictions.join(frame[ANALYSIS_FEATURES], on="row_id")
    enrolled = merged[merged["actual"] == "Enrolled"]
    groups = {
        f"Enrolled \u2192 predicted {label}" + (" (correct)" if label == "Enrolled" else ""): enrolled[
            enrolled["predicted"] == label
        ]
        for label in CLASS_ORDER
    }
    groups["Reference: all actual Dropout"] = merged[merged["actual"] == "Dropout"]
    groups["Reference: all actual Graduate"] = merged[merged["actual"] == "Graduate"]
    summary = pd.DataFrame({name: group[ANALYSIS_FEATURES].median() for name, group in groups.items()}).T
    summary.insert(0, "Students", [len(group) for group in groups.values()])
    summary = summary.rename(columns=_display_feature_name)
    st.dataframe(summary.style.format("{:.1f}").format({"Students": "{:d}"}), use_container_width=True)
    st.caption(
        "Medians on the held-out set. Misclassified Enrolled students tend to resemble the class they were assigned "
        "to (for example, with first-semester inputs, Enrolled students predicted Graduate approved as many units as "
        "typical graduates). The classes overlap on these inputs, so the model cannot fully separate them. "
        "This is descriptive only and does not explain why a student ended up Enrolled."
    )

    st.markdown("#### Do the two algorithms make the same mistakes?")
    paired = held_out[held_out["scenario"] == scenario].pivot(index="row_id", columns="model", values="predicted")
    paired_actual = (
        held_out[held_out["scenario"] == scenario].drop_duplicates("row_id").set_index("row_id")["actual"]
    ).reindex(paired.index)
    lr_correct = paired["Logistic Regression"].eq(paired_actual)
    rf_correct = paired["Random Forest"].eq(paired_actual)
    agreement = pd.DataFrame(
        {
            "Outcome of the pair": ["Both correct", "Only Logistic Regression correct", "Only Random Forest correct", "Both wrong"],
            "Students": [
                int((lr_correct & rf_correct).sum()),
                int((lr_correct & ~rf_correct).sum()),
                int((~lr_correct & rf_correct).sum()),
                int((~lr_correct & ~rf_correct).sum()),
            ],
        }
    )
    st.dataframe(agreement, hide_index=True, use_container_width=True)
    st.caption(
        f"{SCENARIO_LABELS[scenario]}: Logistic Regression alone is correct for {agreement['Students'][1]} students and "
        f"Random Forest alone for {agreement['Students'][2]}. Most errors are shared, which again suggests the limit "
        "comes from the available information rather than the algorithm."
    )

    validation: pd.DataFrame = assets["validation"]
    selected_validation = validation[(validation["model"] == model_name) & (validation["scenario"] == scenario)]
    is_dropout = (selected_validation["actual"] == "Dropout").astype(int)
    dropout_score = selected_validation["p_Dropout"]

    with st.expander("Dropout-vs-rest threshold exploration (validation data)"):
        st.caption(
            "Out-of-fold probabilities from 5-fold cross-validation on the training split "
            "(app/build_validation_probabilities.py). The held-out test set is not used here. "
            "The deployed predictor keeps the default rule (highest probability wins)."
        )
        curve_precision, curve_recall, thresholds = precision_recall_curve(is_dropout, dropout_score)
        curve = pd.DataFrame(
            {"Recall": curve_recall[:-1], "Precision": curve_precision[:-1], "Threshold": thresholds}
        )
        threshold = st.slider("Flag as Dropout risk if P(Dropout) \u2265", 0.05, 0.95, 0.50, 0.05, key="errors_threshold")
        flagged = dropout_score >= threshold
        true_positives = int((flagged & (is_dropout == 1)).sum())
        threshold_precision = true_positives / flagged.sum() if flagged.sum() else 0.0
        threshold_recall = true_positives / is_dropout.sum()
        default_flag = selected_validation[["p_Dropout", "p_Enrolled", "p_Graduate"]].idxmax(axis=1) == "p_Dropout"
        default_tp = int((default_flag & (is_dropout == 1)).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision at threshold", f"{threshold_precision:.1%}")
        m2.metric("Recall at threshold", f"{threshold_recall:.1%}")
        m3.metric("Students flagged", f"{int(flagged.sum())} / {len(flagged)}")
        m4.metric(
            "Default rule (P / R)",
            f"{default_tp / max(int(default_flag.sum()), 1):.0%} / {default_tp / is_dropout.sum():.0%}",
        )
        point = pd.DataFrame({"Recall": [threshold_recall], "Precision": [threshold_precision]})
        line = alt.Chart(curve).mark_line().encode(
            x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Precision:Q", scale=alt.Scale(domain=[0, 1])),
            order="Threshold:Q",
            tooltip=[alt.Tooltip("Threshold:Q", format=".2f"), alt.Tooltip("Precision:Q", format=".2f"), alt.Tooltip("Recall:Q", format=".2f")],
        )
        marker = alt.Chart(point).mark_point(size=120, filled=True, color="#c0392b").encode(x="Recall:Q", y="Precision:Q")
        st.altair_chart((line + marker).properties(height=300, title="Precision-recall curve for Dropout"), use_container_width=True)
        st.caption("Lowering the threshold finds more dropouts (higher recall) at the cost of more false alarms (lower precision).")

    with st.expander("Calibration of the Dropout probability (validation data)"):
        observed, predicted_mean = calibration_curve(is_dropout, dropout_score, n_bins=10)
        calibration = pd.DataFrame({"Mean predicted P(Dropout)": predicted_mean, "Observed Dropout share": observed})
        diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[6, 4], color="gray").encode(x="x:Q", y="y:Q")
        reliability = alt.Chart(calibration).mark_line(point=True).encode(
            x=alt.X("Mean predicted P(Dropout):Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Observed Dropout share:Q", scale=alt.Scale(domain=[0, 1])),
        )
        st.altair_chart((diagonal + reliability).properties(height=300), use_container_width=True)
        st.caption(
            "Points on the dashed diagonal would mean perfectly calibrated probabilities. Points below it mean the "
            "model overestimates the Dropout risk; points above mean it underestimates it. The predictor's "
            "probabilities are not recalibrated, so treat them as model scores, not exact chances."
        )

    with st.expander("Which inputs does the model rely on? (Logistic Regression coefficients)"):
        st.image(
            str(FIGURES_DIR / "logistic_regression" / f"coefficient_summary_{scenario}.png"),
            use_container_width=True,
        )
        st.caption(
            "Ten largest Logistic Regression coefficients per class (Person A). They describe associations the model "
            "learned from this dataset, not causes, and they do not explain the Random Forest's internal decisions."
        )

    st.subheader("Responsible interpretation and limitations")
    st.markdown(
        "- **Outcome timing:** recorded outcomes do not tell us when a student dropped out, or whether an "
        "intervention could have happened early enough.\n"
        "- **One institution:** the data come from a single Portuguese institution. Whether the results generalise "
        "to DHBW or other universities has not been tested.\n"
        "- **Possible bias:** demographic and family-background inputs (e.g. gender, nationality, parents' "
        "occupation) may reflect social or historical bias, and predictions can inherit it.\n"
        "- **Uncalibrated probabilities:** displayed percentages are model estimates, not guaranteed chances.\n"
        "- **No causation:** coefficients, error patterns and what-if results show model behaviour, not causes.\n"
        "- **Weak Enrolled class:** Enrolled recall stays low in every configuration, and a large share of actual "
        "dropouts is still missed.\n"
        "- **Educational demonstration only:** predictions must not be the sole basis for any decision about a student."
    )


def _probability_chart(probabilities: dict[str, float]) -> None:
    """Horizontal percentage bars in fixed class order and colours."""
    data = pd.DataFrame({"Outcome": CLASS_ORDER, "Probability": [probabilities[label] for label in CLASS_ORDER]})
    base = alt.Chart(data).encode(
        y=alt.Y("Outcome:N", sort=CLASS_ORDER, title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1.1]), axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1]), title=None),
    )
    bars = base.mark_bar().encode(
        color=alt.Color("Outcome:N", scale=CLASS_SCALE, legend=None),
        tooltip=["Outcome", alt.Tooltip("Probability:Q", format=".1%")],
    )
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("Probability:Q", format=".0%"))
    st.altair_chart((bars + labels).properties(height=130), use_container_width=True)


def _render_prediction_result(result: dict[str, object], selected_model: str, profile: dict[str, object]) -> None:
    predictions: dict[str, dict[str, object]] = result["predictions"]
    st.markdown("### Prediction")
    st.caption(
        f"Model: **{selected_model}** \u00b7 Recorded outcome for this student: **{profile['recorded_target']}** "
        "(shown for comparison only; the model never sees it)."
    )
    columns = st.columns(len(predictions))
    for column, (scenario, prediction) in zip(columns, predictions.items()):
        with column:
            st.markdown(f"**{SCENARIO_LABELS[scenario]}**")
            st.metric("Predicted outcome", prediction["predicted"])
            _probability_chart(prediction["probabilities"])
            st.caption(f"Probabilities sum to {sum(prediction['probabilities'].values()):.0%}.")

    if len(predictions) == 2:
        before = predictions["enrollment_only"]["probabilities"]["Dropout"]
        after = predictions["first_semester"]["probabilities"]["Dropout"]
        st.info(
            f"Adding the semester-1 results changes the estimated Dropout probability from {before:.0%} to "
            f"{after:.0%} ({(after - before) * 100:+.0f} percentage points)."
        )
    edited = [_display_feature_name(f) for f, v in result["values"].items() if v != profile["values"][f]]
    if edited:
        st.caption("Edited compared with the recorded student: " + ", ".join(edited))
    st.caption("Probabilities are uncalibrated model estimates of the recorded outcome, not guaranteed chances.")


def _render_what_if(
    result: dict[str, object],
    selected_model: str,
    models: dict[tuple[str, str], dict[str, object]],
    frame: pd.DataFrame,
    numeric_columns: set[str],
    category_labels: dict[str, dict[str, str]],
) -> None:
    """Edit semester-1 results and compare model estimates before and after."""
    st.markdown("### What-if analysis")
    if "first_semester" not in result["predictions"]:
        st.info("What-if analysis changes semester-1 results, so switch the inputs to **First semester (24 inputs)**.")
        return
    st.caption("Change semester-1 results below. The baseline is the prediction above.")

    baseline_values = result["values"]
    revision = st.session_state.get("what_if_revision", 0)
    modified = dict(baseline_values)
    columns = st.columns(len(WHAT_IF_FEATURES) + 1)
    for column, feature in zip(columns, WHAT_IF_FEATURES):
        with column:
            modified[feature] = _input_widget(
                feature=feature,
                default_value=baseline_values[feature],
                numeric_columns=numeric_columns,
                frame=frame,
                category_labels=category_labels,
                widget_key=f"what_if_{result['id']}_{revision}_{feature}",
            )
    with columns[-1]:
        st.write("")
        st.write("")
        if st.button("Reset what-if", use_container_width=True):
            st.session_state["what_if_revision"] = revision + 1
            st.rerun()

    changed = [feature for feature in WHAT_IF_FEATURES if modified[feature] != baseline_values[feature]]
    if not changed:
        st.caption("No changes yet.")
        return
    errors = _logical_input_errors(modified)
    if errors:
        for message in errors:
            st.error(message)
        return

    before = result["predictions"]["first_semester"]
    after = _predict(models[(selected_model, "first_semester")], modified)
    st.markdown(f"Predicted outcome: **{before['predicted']}** \u2192 **{after['predicted']}**")
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(
            pd.DataFrame(
                {
                    "Input": [_display_feature_name(f) for f in changed],
                    "Before": [baseline_values[f] for f in changed],
                    "After": [modified[f] for f in changed],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    with right:
        comparison = pd.DataFrame(
            {
                "Outcome": CLASS_ORDER,
                "Before": [before["probabilities"][label] * 100 for label in CLASS_ORDER],
                "After": [after["probabilities"][label] * 100 for label in CLASS_ORDER],
            }
        )
        comparison["Change (pp)"] = comparison["After"] - comparison["Before"]
        percent = {"format": "%.0f%%", "min_value": 0, "max_value": 100}
        st.dataframe(
            comparison,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Before": st.column_config.ProgressColumn("Before", **percent),
                "After": st.column_config.ProgressColumn("After", **percent),
                "Change (pp)": st.column_config.NumberColumn("Change (pp)", format="%+.1f"),
            },
        )
    st.caption(
        "A changed prediction shows how the model responds to these inputs. It is not a causal effect: it does not "
        "mean that this real student would have had a different outcome."
    )


def _render_diagnostics(
    result: dict[str, object],
    selected_model: str,
    models: dict[tuple[str, str], dict[str, object]],
    frame: pd.DataFrame,
    held_out: pd.DataFrame,
    profile: dict[str, object],
) -> None:
    with st.expander("Diagnostics (prediction consistency)", expanded=False):
        rows = []
        for scenario in result["predictions"]:
            bundle = models[(selected_model, scenario)]
            reference_row = frame.loc[[profile["row_id"]], bundle["metadata"]["feature_columns"]]
            app_prediction = bundle["pipeline"].predict(reference_row)[0]
            recorded = held_out.loc[
                (held_out["model"] == selected_model)
                & (held_out["scenario"] == scenario)
                & (held_out["row_id"] == profile["row_id"]),
                "predicted",
            ]
            expected = recorded.iloc[0] if len(recorded) else "not in held-out set"
            rows.append(
                {
                    "Inputs": SCENARIO_LABELS[scenario],
                    "Training code (held_out_predictions.csv)": expected,
                    "Deployed pipeline (unedited row)": app_prediction,
                    "Match": app_prediction == expected,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(
            f"Reference row ID {profile['row_id']}. Full check over all held-out students and all four models: "
            "`python app/verify_prediction_parity.py`."
        )


def _render_predictor(assets: dict[str, object], models: dict[tuple[str, str], dict[str, object]]) -> None:
    """Render profile selection, grouped inputs, prediction, cutoff comparison and what-if analysis."""
    frame: pd.DataFrame = assets["frame"]
    feature_metadata: dict[str, dict[str, list[str]]] = assets["feature_metadata"]
    category_labels: dict[str, dict[str, str]] = assets["category_labels"]
    all_features = models[("Random Forest", "first_semester")]["metadata"]["feature_columns"]
    numeric_columns = set(feature_metadata["first_semester"]["numeric_columns"])

    st.subheader("Student predictor")
    view = st.radio(
        "View",
        ["Single prediction", "Compare prediction cutoffs"],
        horizontal=True,
        help="Compare shows the enrollment-only and first-semester predictions for the same student side by side.",
    )
    compare = view == "Compare prediction cutoffs"
    c1, c2, c3 = st.columns([2, 2, 1])
    selected_model = c1.selectbox("Model", MODEL_NAMES)
    if compare:
        selected_scenario = "first_semester"
        c2.selectbox("Inputs", ["Both cutoffs side by side"], disabled=True)
    else:
        selected_scenario = c2.selectbox(
            "Inputs (prediction cutoff)", list(SCENARIO_LABELS), index=1, format_func=SCENARIO_LABELS.get
        )
    with c3:
        st.write("")
        st.write("")
        if st.button("Reset inputs", use_container_width=True):
            st.session_state["form_revision"] = st.session_state.get("form_revision", 0) + 1

    profiles = _build_example_profiles(frame, assets["held_out"], all_features)
    profile = profiles[st.selectbox("Example student (from the held-out test set)", list(profiles))]
    st.caption(_profile_summary(profile))

    revision = st.session_state.get("form_revision", 0)
    context = (view, selected_model, selected_scenario, profile["row_id"], revision)
    if st.session_state.get("predictor_context") != context:
        st.session_state["predictor_context"] = context
        st.session_state.pop("predictor_result", None)

    visible_features = models[(selected_model, selected_scenario)]["metadata"]["feature_columns"]
    current_values: dict[str, object] = {}
    with st.form("student_profile_form"):
        for group_name, group_features in FIELD_GROUPS.items():
            fields = [feature for feature in group_features if feature in visible_features]
            if not fields:
                continue
            expanded = group_name in {"Academic performance", "Enrollment and admission"}
            with st.expander(group_name, expanded=expanded):
                field_columns = st.columns(2)
                for index, feature in enumerate(fields):
                    with field_columns[index % 2]:
                        current_values[feature] = _input_widget(
                            feature=feature,
                            default_value=profile["values"][feature],
                            numeric_columns=numeric_columns,
                            frame=frame,
                            category_labels=category_labels,
                            widget_key=f"input_{profile['row_id']}_{revision}_{feature}",
                        )
        if compare:
            st.caption("Semester-1 inputs are used only by the first-semester model.")
        submitted = st.form_submit_button("Predict outcome", type="primary", use_container_width=True)

    if submitted:
        errors = _logical_input_errors(current_values)
        if errors:
            st.session_state.pop("predictor_result", None)
            for message in errors:
                st.error(message)
        else:
            scenarios = list(SCENARIO_LABELS) if compare else [selected_scenario]
            prediction_id = st.session_state.get("prediction_count", 0) + 1
            st.session_state["prediction_count"] = prediction_id
            st.session_state["predictor_result"] = {
                "id": prediction_id,
                "values": dict(current_values),
                "predictions": {s: _predict(models[(selected_model, s)], current_values) for s in scenarios},
            }

    result = st.session_state.get("predictor_result")
    if result is None:
        st.info("Edit the inputs if you like, then press **Predict outcome**.")
        return

    _render_prediction_result(result, selected_model, profile)
    _render_what_if(result, selected_model, models, frame, numeric_columns, category_labels)
    _render_diagnostics(result, selected_model, models, frame, assets["held_out"], profile)


def main() -> None:
    st.set_page_config(page_title="Student Success Predictor", layout="wide")
    st.title("Student Success Prediction")
    st.caption(
        "Interactive research demo for the UCI student-outcome dataset. "
        "Predictions are model estimates, not causal conclusions."
    )

    try:
        models = load_models_and_metadata()
        assets = load_data_assets()
    except FileNotFoundError as error:
        st.error(f"Missing required artifact or data file: {error}")
        st.stop()

    tab_overview, tab_comparison, tab_errors, tab_predictor = st.tabs(
        ["Overview", "Model Comparison", "Errors & Limitations", "Student Predictor"]
    )

    with tab_overview:
        _render_overview(assets["frame"], assets["model_comparison"], assets["majority"])

    with tab_comparison:
        _render_model_comparison(assets["model_comparison"], assets["majority"])

    with tab_errors:
        _render_errors_and_limitations(assets)

    with tab_predictor:
        _render_predictor(assets, models)

    st.markdown("---")
    st.caption(
        "Educational demonstration only. Recorded outcomes do not establish dropout timing or causation; "
        "predictions must not be the sole basis for decisions about students. "
        f"Source code: {REPO_URL}"
    )


if __name__ == "__main__":
    main()
