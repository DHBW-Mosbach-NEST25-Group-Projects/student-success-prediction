"""Render Enrolled recall for the slides from the exported weighting results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

if __package__:
    from .plot_style import PLOT_STYLE, save_slide_svg
else:
    from plot_style import PLOT_STYLE, save_slide_svg

PRESENTATION = Path(__file__).resolve().parent
MODELS = ["Logistic Regression", "Random Forest"]


@plt.rc_context(PLOT_STYLE)
def main():
    summary = pd.read_csv(PRESENTATION.parent / "results/class_weighting_summary.csv")
    recall = summary.loc[
        summary["scenario"].eq("first_semester")
        & summary["split"].eq("training_cv_validation")
        & summary["label"].eq("Enrolled")
        & summary["metric"].eq("recall")
    ].set_index("model").loc[MODELS]

    fig, ax = plt.subplots(figsize=(6.3, 3.1), layout="constrained")
    rows = [0, 1]
    for column, label, offset, color in [
        ("unweighted_mean", "Unweighted", -0.17, "#53636c"),
        ("balanced_mean", "Balanced", 0.17, "#266b9c"),
    ]:
        positions = [row + offset for row in rows]
        bars = ax.barh(positions, recall[column], height=0.28, color=color, label=label)
        ax.bar_label(bars, fmt="{:.1%}", padding=5, fontsize=14, fontweight="bold")

    ax.set_yticks(rows, ["Logistic\nRegression", "Random\nForest"], fontsize=14)
    ax.set(xlim=(0, 0.64), ylim=(1.42, -0.42), xticks=[0, 0.2, 0.4, 0.6])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="both", length=0, pad=6, labelsize=13)
    ax.xaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=13)
    save_slide_svg(fig, PRESENTATION / "assets/class-weighting-recall.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
