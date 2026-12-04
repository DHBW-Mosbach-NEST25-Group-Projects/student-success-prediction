"""Render the principal held-out accuracy comparison for projection."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

if __package__:
    from .plot_style import ENROLLMENT, FIRST_SEMESTER, PLOT_STYLE, save_slide_svg
else:
    from plot_style import ENROLLMENT, FIRST_SEMESTER, PLOT_STYLE, save_slide_svg

PRESENTATION = Path(__file__).resolve().parent


@plt.rc_context({**PLOT_STYLE, "font.size": 16})
def main():
    results = pd.read_csv(PRESENTATION.parent / "results/model_comparison.csv")
    models = ["Logistic Regression", "Random Forest"]
    scores = results.loc[results["split"].eq("test")].pivot(
        index="model", columns="scenario", values="accuracy"
    ).loc[models, ["enrollment_only", "first_semester"]]

    fig, ax = plt.subplots(figsize=(10.5, 3.75), layout="constrained")
    rows = range(len(models))
    ax.hlines(rows, scores["enrollment_only"], scores["first_semester"],
              color="#87989a", linewidth=2.5)
    for (column, label, color) in [
        ("enrollment_only", "Enrollment", ENROLLMENT),
        ("first_semester", "First semester", FIRST_SEMESTER),
    ]:
        ax.scatter(scores[column], rows, s=110, color=color, label=label, zorder=3)
        for row, value in enumerate(scores[column]):
            ax.annotate(f"{value:.1%}", (value, row), xytext=(0, 10),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=19, weight="bold", color=color)
    for row, (enrollment, semester) in enumerate(scores.itertuples(index=False, name=None)):
        ax.annotate(f"+{100 * (semester - enrollment):.1f} pp",
                    ((enrollment + semester) / 2, row), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", weight="bold")

    ax.set(xlim=(0.5, 0.8), ylim=(1.42, -0.5),
           xticks=[0.5, 0.6, 0.7, 0.8], yticks=rows, yticklabels=models)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#e2e8e7")
    ax.spines[:].set_visible(False)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    save_slide_svg(fig, PRESENTATION / "assets/held-out-accuracy.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
