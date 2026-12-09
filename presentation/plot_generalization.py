"""Render the learning curves for the presentation from saved fold scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .plot_style import ENROLLMENT, FIRST_SEMESTER, PLOT_STYLE, save_slide_svg

PRESENTATION = Path(__file__).resolve().parent
RESULTS = PRESENTATION.parent / "results"


def tidy_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8e7")
    ax.set_axisbelow(True)


@plt.rc_context({"font.size": 15})
def plot_learning():
    scores = pd.read_csv(RESULTS / "learning_curve_accuracy.csv")
    means = scores.groupby(["model", "scenario", "fit_students"])[
        ["training_accuracy", "validation_accuracy"]
    ].mean()

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.12), sharey=True, layout="constrained")
    for ax, model in zip(axes, ["Logistic Regression", "Random Forest"]):
        tidy_axes(ax)
        for scenario, color, size in [
            ("enrollment_only", ENROLLMENT, 2800),
            ("first_semester", FIRST_SEMESTER, 350),
        ]:
            series = means.loc[model, scenario]
            ax.plot(series.index, series["training_accuracy"], "--", color=color,
                    linewidth=1.55, alpha=0.57)
            ax.plot(series.index, series["validation_accuracy"], "o-", color=color,
                    linewidth=2.2, markersize=4)

            endpoint = series.loc[size, "validation_accuracy"]
            ax.scatter(size, endpoint, s=125, facecolors="none", edgecolors=color,
                       linewidths=2, zorder=3)
            ax.annotate(f"{endpoint:.1%}", (size, endpoint), xytext=(0, -10),
                        textcoords="offset points", ha="center", va="top",
                        color=color, weight="bold", fontsize=16)

        ax.set(title=model,
               xlim=(70, 3080), ylim=(0.5, 1.035),
               xticks=[350, 700, 1400, 2100, 2800],
               xticklabels=["350", "700", "1,400", "2,100", "2,800"])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    axes[0].set_ylabel("Mean accuracy")
    axes[1].text(0.5, 0.87, "Training curves overlap",
                 transform=axes[1].transAxes, ha="center", color="#4d6265", fontsize=14)
    fig.supxlabel("Training students per fold", fontsize=15)
    fig.legend(handles=[
        Line2D([], [], color=ENROLLMENT, linewidth=2, label="Enrollment"),
        Line2D([], [], color=FIRST_SEMESTER, linewidth=2, label="First semester"),
        Line2D([], [], color="#4d6265", linestyle="--", label="Training"),
        Line2D([], [], color="#4d6265", marker="o", markersize=4, label="Validation"),
    ], loc="outside upper center", frameon=False, ncols=4)
    return fig


def write_assets(assets):
    with plt.rc_context(PLOT_STYLE):
        figure = plot_learning()
        save_slide_svg(figure, assets / "learning-curves.svg")
        plt.close(figure)
