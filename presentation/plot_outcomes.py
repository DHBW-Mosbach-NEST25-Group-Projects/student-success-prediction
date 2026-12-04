"""Render the training box plot and held-out forest confusion matrix."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.student_success import CLASS_LABELS, TARGET_COLUMN
from src.student_success.data import DEFAULT_DATA_PATH, load_dataset
from src.student_success.split import load_split_indices

if __package__:
    from .plot_style import PLOT_STYLE, save_slide_svg
else:
    from plot_style import PLOT_STYLE, save_slide_svg

PRESENTATION = Path(__file__).resolve().parent
OUTCOME_COLORS = {"Dropout": "#b65055", "Enrolled": "#b76838", "Graduate": "#3e8664"}
UNITS_PASSED = "Curricular units 1st sem (approved)"


def plot_approved_units():
    students = load_dataset()
    train_index, _ = load_split_indices(
        DEFAULT_DATA_PATH.with_name("split_indices.npz"), students
    )
    train = students.iloc[train_index]
    units = [train.loc[train[TARGET_COLUMN].eq(label), UNITS_PASSED] for label in CLASS_LABELS]

    fig, ax = plt.subplots(figsize=(5.6, 3.65), layout="constrained")
    boxes = ax.boxplot(
        units, tick_labels=CLASS_LABELS, patch_artist=True, showfliers=False,
        whis=1.5, widths=0.55, medianprops={"color": "#202c2e", "linewidth": 2},
    )
    for box, label in zip(boxes["boxes"], CLASS_LABELS):
        box.set_facecolor(OUTCOME_COLORS[label])
        box.set_alpha(0.75)
    ax.set(xlabel="Recorded outcome", ylabel="First-semester units passed")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#e2e8e7")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_forest_confusion():
    results = pd.read_csv(PRESENTATION.parent / "results/random_forest_confusion_matrices.csv")
    test = results.loc[
        results["scenario"].eq("first_semester")
        & results["model"].eq("Random Forest")
        & results["split"].eq("test")
    ]
    counts = test.pivot(index="actual", columns="predicted", values="count").loc[
        list(CLASS_LABELS), list(CLASS_LABELS)
    ]
    counts = counts.to_numpy()
    shares = counts / counts.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.7, 3.9), layout="constrained")
    mesh = ax.pcolormesh(
        shares, cmap=plt.get_cmap("Blues", 20), norm=Normalize(0, 1),
        edgecolors="white", linewidth=1.3, rasterized=False,
    )
    for (row, column), share in np.ndenumerate(shares):
        ax.text(column + 0.5, row + 0.5, f"{counts[row, column]}\n({share:.0%})",
                ha="center", va="center", color="white" if share >= 0.6 else "#182f3a")

    centers = np.arange(len(CLASS_LABELS)) + 0.5
    ax.set(xticks=centers, xticklabels=CLASS_LABELS, xlabel="Predicted outcome",
           yticks=centers, yticklabels=CLASS_LABELS, ylabel="Actual outcome")
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.035, aspect=22,
                            ticks=[0, 0.5, 1], format=PercentFormatter(1))
    # Matplotlib can rasterize colorbar solids independently of the matrix.
    colorbar.solids.set_rasterized(False)
    colorbar.outline.set_visible(False)
    return fig


def main():
    for plot, name in [
        (plot_approved_units, "approved-units"),
        (plot_forest_confusion, "forest-confusion"),
    ]:
        with plt.rc_context({**PLOT_STYLE, "font.size": 13}):
            fig = plot()
            save_slide_svg(fig, PRESENTATION / "assets" / f"{name}.svg")
            plt.close(fig)


if __name__ == "__main__":
    main()
