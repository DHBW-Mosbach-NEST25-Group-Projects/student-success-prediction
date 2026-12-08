"""Render the held-out Random Forest confusion matrices and macro-F1 scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.student_success import CLASS_LABELS

from .plot_style import FIRST_SEMESTER, PLOT_STYLE, save_slide_svg

RESULTS = Path(__file__).resolve().parent.parent / "results"
SCENARIOS = ["enrollment_only", "first_semester"]
TIMES = ["Enrollment", "First semester"]
INK = "#23373b"
PALE = "#edf4f2"


def confusion_matrices():
    data = pd.read_csv(RESULTS / "random_forest_confusion_matrices.csv")
    data = data.loc[data["split"].eq("test") & data["model"].eq("Random Forest")]
    results = pd.read_csv(RESULTS / "model_comparison.csv")
    scores = results.loc[results["split"].eq("test") & results["model"].eq("Random Forest")]
    macro_f1 = scores.set_index("scenario")["macro_f1"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.78), layout="constrained",
                             gridspec_kw={"wspace": 0.12})
    cmap = LinearSegmentedColormap.from_list("row share", [PALE, FIRST_SEMESTER])
    for ax, scenario, label in zip(axes, SCENARIOS, TIMES):
        counts = data.loc[data["scenario"].eq(scenario)].pivot(
            index="actual", columns="predicted", values="count"
        ).loc[list(CLASS_LABELS), list(CLASS_LABELS)]
        shares = counts.div(counts.sum(axis=1), axis=0).to_numpy()
        ax.imshow(shares, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for (row, column), share in np.ndenumerate(shares):
            if row == column:
                ax.add_patch(plt.Rectangle((column - 0.475, row - 0.475), 0.95, 0.95,
                                           fill=False, lw=1.6, edgecolor="#fafafa"))
            ax.text(column, row, f"{share:.0%}", ha="center", va="center",
                    color="white" if share >= 0.6 else INK, fontsize=18,
                    weight="bold" if row == column else "normal")
        ax.set(title=f"{label} · Macro-F1 {macro_f1[scenario]:.3f}", xlabel="Predicted outcome")
        ax.set_xticks(range(3), CLASS_LABELS)
        ax.set_yticks(range(3), CLASS_LABELS if ax is axes[0] else [""] * 3)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Actual outcome")
    return fig


@plt.rc_context({**PLOT_STYLE, "font.size": 14})
def write_assets(assets):
    fig = confusion_matrices()
    save_slide_svg(fig, assets / "forest-confusion-comparison.svg")
    plt.close(fig)
