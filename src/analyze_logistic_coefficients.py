"""Export descriptive multinomial Logistic Regression coefficients from saved pipelines."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures" / "logistic_regression"
SCENARIOS = ("enrollment_only", "first_semester")


def _raw_feature_name(transformed_name: str) -> str:
    """Map sklearn's transformed feature name to its original raw field."""
    name = transformed_name.removeprefix("numeric__").removeprefix("categorical__")
    if "_" not in name:
        return name
    return name.rsplit("_", 1)[0]


def export_coefficients(top_n: int = 10) -> pd.DataFrame:
    """Write all coefficients and one compact plot per scenario without refitting."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[pd.DataFrame] = []
    for scenario in SCENARIOS:
        pipeline = joblib.load(ARTIFACTS_DIR / f"logistic_regression_{scenario}.joblib")
        feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        classifier = pipeline.named_steps["classifier"]
        for class_label, coefficients in zip(classifier.classes_, classifier.coef_):
            rows.append(
                pd.DataFrame(
                    {
                        "scenario": scenario,
                        "class_label": class_label,
                        "transformed_feature": feature_names,
                        "raw_feature": [_raw_feature_name(name) for name in feature_names],
                        "coefficient": coefficients,
                        "absolute_coefficient": abs(coefficients),
                    }
                )
            )

    table = pd.concat(rows, ignore_index=True)
    table.to_csv(RESULTS_DIR / "logistic_regression_coefficients.csv", index=False)

    for scenario in SCENARIOS:
        subset = table.loc[table["scenario"].eq(scenario)]
        classes = list(subset["class_label"].drop_duplicates())
        fig, axes = plt.subplots(1, len(classes), figsize=(14, 5), sharey=False)
        for axis, class_label in zip(axes, classes):
            top = (
                subset.loc[subset["class_label"].eq(class_label)]
                .nlargest(top_n, "absolute_coefficient")
                .sort_values("coefficient")
            )
            colors = ["#b44d4d" if value < 0 else "#36795c" for value in top["coefficient"]]
            axis.barh(top["transformed_feature"], top["coefficient"], color=colors)
            axis.axvline(0, color="black", linewidth=0.8)
            axis.set_title(class_label)
            axis.set_xlabel("Multinomial class-score coefficient")
        fig.suptitle(
            f"Largest Logistic Regression coefficients: {scenario.replace('_', ' ')}\n"
            "Numeric inputs are standardized; categorical coefficients are relative score terms, not causal effects."
        )
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"coefficient_summary_{scenario}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    return table


if __name__ == "__main__":
    coefficients = export_coefficients()
    print(f"Wrote {len(coefficients):,} coefficient rows and two figures.")
