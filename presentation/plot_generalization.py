"""Render simplified slide figures from the existing depth and learning CSVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

PRESENTATION = Path(__file__).resolve().parent
RESULTS = PRESENTATION.parent / "results"
ENROLLMENT = "#6a45a0"
FIRST_SEMESTER = "#007267"


def tidy_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8e7")
    ax.set_axisbelow(True)


def plot_depth():
    search = pd.read_csv(RESULTS / "random_forest_search_first_semester.csv")
    scores = search.loc[
        search["param_classifier__max_features"].eq("0.5")
        & search["param_classifier__min_samples_leaf"].eq(1)
    ].set_index("param_classifier__max_depth")
    scores = scores.loc[[5, 10, float("nan")]].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.4, 3.65), layout="constrained")
    tidy_axes(ax)
    for column, label, style, marker, offset in [
        ("mean_train_score", "Training", "--", "o", 9),
        ("mean_test_score", "Validation", "-", "s", -15),
    ]:
        ax.plot(scores.index, scores[column], style, marker=marker,
                color=FIRST_SEMESTER, linewidth=2, label=label)
        for depth, score in scores[column].items():
            ax.annotate(f"{score:.3f}", (depth, score), xytext=(0, offset),
                        textcoords="offset points", ha="center", color=FIRST_SEMESTER)
    gain = scores.loc[2, "mean_test_score"] - scores.loc[1, "mean_test_score"]
    ax.annotate(f"+{gain:.3f} validation", (1.5, 0.62), xytext=(0, 10),
                textcoords="offset points", ha="center", weight="bold", color=FIRST_SEMESTER)
    ax.set(xlabel="Maximum tree depth", ylabel="Mean macro-F1", xlim=(-0.13, 2.13),
           ylim=(0.51, 1.075), xticks=[0, 1, 2], xticklabels=["5", "10", "Unlimited"],
           yticks=[0.6, 0.7, 0.8, 0.9, 1.0])
    ax.legend(loc="upper left", frameon=False, ncols=2)
    return fig


def plot_learning():
    scores = pd.read_csv(RESULTS / "learning_curve_accuracy.csv")
    means = scores.groupby(["model", "scenario", "fit_students"])[
        ["training_accuracy", "validation_accuracy"]
    ].mean()

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.8), sharey=True, layout="constrained")
    for ax, model in zip(axes, ["Logistic Regression", "Random Forest"]):
        tidy_axes(ax)
        for scenario, color, size, offset in [
            ("enrollment_only", ENROLLMENT, 2800, -18),
            ("first_semester", FIRST_SEMESTER, 350, -16),
        ]:
            series = means.loc[model, scenario]
            ax.plot(series.index, series["training_accuracy"], "--", color=color,
                    linewidth=1.5, alpha=0.76)
            ax.plot(series.index, series["validation_accuracy"], "o-", color=color,
                    linewidth=2, markersize=4)

            endpoint = series.loc[size, "validation_accuracy"]
            ax.scatter(size, endpoint, s=95, facecolors="none", edgecolors=color,
                       linewidths=1.5, zorder=3)
            ax.annotate(f"{endpoint:.1%}", (size, endpoint), xytext=(0, offset),
                        textcoords="offset points", ha="center", color=color, weight="bold")

        ax.set(title=model, xlabel="Training students per fold",
               xlim=(130, 3020), ylim=(0.505, 1.037),
               xticks=[350, 700, 1400, 2100, 2800],
               xticklabels=["350", "700", "1,400", "2,100", "2,800"])
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    axes[0].set_ylabel("Mean accuracy across five folds")
    axes[1].text(0.5, 0.81, "Both training curves overlap at 100%",
                 transform=axes[1].transAxes, ha="center", color="#4d6265", fontsize=10)
    fig.legend(handles=[
        Line2D([], [], color=ENROLLMENT, linewidth=2, label="Enrollment"),
        Line2D([], [], color=FIRST_SEMESTER, linewidth=2, label="First semester"),
        Line2D([], [], color="#4d6265", linestyle="--", label="Training"),
        Line2D([], [], color="#4d6265", marker="o", markersize=4, label="Validation"),
    ], loc="outside lower center", frameon=False, ncols=4)
    return fig


def main():
    with plt.rc_context({"font.size": 12, "svg.fonttype": "none", "svg.hashsalt": "generalization-slides"}):
        for plot, filename in [
            (plot_depth, "depth-comparison.svg"),
            (plot_learning, "learning-curves.svg"),
        ]:
            figure = plot()
            figure.savefig(PRESENTATION / "assets" / filename, metadata={"Date": None})
            plt.close(figure)


if __name__ == "__main__":
    main()
