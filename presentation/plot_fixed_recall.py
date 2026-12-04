"""Render the presentation's fixed-recall comparison from saved OOF scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
from sklearn.metrics import roc_curve

if __package__:
    from .plot_style import PLOT_STYLE, save_slide_svg
else:
    from plot_style import PLOT_STYLE, save_slide_svg

PRESENTATION = Path(__file__).resolve().parent
RECALL_TARGET = 0.80


@plt.rc_context(PLOT_STYLE)
def main():
    scores = pd.read_csv(PRESENTATION.parent / "results/validation_oof_probabilities.csv")
    forest = scores.loc[scores["model"].eq("Random Forest")]

    fig, ax = plt.subplots(figsize=(10.5, 3.65), layout="constrained")
    scenarios = [("enrollment_only", "Enrollment"), ("first_semester", "First semester")]
    row_labels = []
    for row, (scenario, label) in enumerate(scenarios):
        subset = forest.loc[forest["scenario"].eq(scenario)]
        dropout = subset["actual"].eq("Dropout")
        _, recalls, cutoffs = roc_curve(dropout, subset["p_Dropout"], drop_intermediate=False)
        cutoff = cutoffs[np.flatnonzero(recalls >= RECALL_TARGET)[0]]
        row_labels.append(f"{label}\nThreshold {cutoff:.2f}")
        flagged = subset["p_Dropout"].ge(cutoff)
        tp = (flagged & dropout).sum()
        fp = (flagged & ~dropout).sum()

        for count, left, color, legend in [
            (tp, 0, "#a33f49", "Eventual dropouts flagged"),
            (fp, tp, "#53636c", "Other students flagged"),
        ]:
            ax.barh(row, count, left=left, height=0.52, color=color,
                    label=legend if row == 0 else None)
            ax.text(left + count / 2, row, f"{count:,}", color="white",
                    ha="center", va="center", fontsize=19, fontweight="bold")
        ax.text(2440, row, f"{tp / (tp + fp):.1%}", ha="center", va="center", fontsize=17)
        ax.text(3000, row, f"{tp / dropout.sum():.1%}", ha="center", va="center", fontsize=17)

    for x, label in [(2440, "Precision"), (3000, "Recall")]:
        ax.text(x, -0.68, label, ha="center", va="center", fontsize=16, fontweight="bold")
    ax.set(xlim=(0, 3250), ylim=(1.4, -0.92), xticks=[0, 1000, 2000])
    ax.set_yticks(range(len(scenarios)), row_labels, fontsize=16)
    ax.tick_params(axis="x", labelsize=14, length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False, fontsize=15)
    save_slide_svg(fig, PRESENTATION / "assets/fixed-recall-outreach.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
