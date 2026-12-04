"""Render the presentation's fixed-recall comparison from saved OOF scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
from sklearn.metrics import roc_curve

PRESENTATION = Path(__file__).resolve().parent
RECALL_TARGET = 0.80


def main():
    scores = pd.read_csv(PRESENTATION.parent / "results/validation_oof_probabilities.csv")
    forest = scores.loc[scores["model"].eq("Random Forest")]

    fig, ax = plt.subplots(figsize=(10.5, 2.85), layout="constrained")
    fig.set_layout_engine("constrained", h_pad=0.035)
    scenarios = [("enrollment_only", "Enrollment"), ("first_semester", "First semester")]
    for row, (scenario, _) in enumerate(scenarios):
        subset = forest.loc[forest["scenario"].eq(scenario)]
        dropout = subset["actual"].eq("Dropout")
        _, recalls, cutoffs = roc_curve(dropout, subset["p_Dropout"], drop_intermediate=False)
        cutoff = cutoffs[np.flatnonzero(recalls >= RECALL_TARGET)[0]]
        flagged = subset["p_Dropout"].ge(cutoff)
        tp = (flagged & dropout).sum()
        fp = (flagged & ~dropout).sum()

        for count, left, color, legend in [
            (tp, 0, "#b65055", "Eventual dropouts flagged"),
            (fp, tp, "#53636c", "Other students flagged"),
        ]:
            ax.barh(row, count, left=left, height=0.58, color=color,
                    label=legend if row == 0 else None)
            ax.text(left + count / 2, row, f"{count:,}", color="white",
                    ha="center", va="center", fontsize=13, fontweight="bold")
        ax.text(2310, row, f"{tp / (tp + fp):.1%}", ha="center", va="center", fontsize=13)
        ax.text(2720, row, f"{tp / dropout.sum():.1%}", ha="center", va="center", fontsize=13)

    for x, label in [(2310, "Precision"), (2720, "Recall")]:
        ax.text(x, -0.57, label, ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set(xlim=(0, 2910), ylim=(1.5, -0.91), xticks=[0, 500, 1000, 1500, 2000])
    ax.set_yticks(range(len(scenarios)), [label for _, label in scenarios], fontsize=13)
    ax.tick_params(axis="x", labelsize=11, length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False, fontsize=11, title="Students flagged")
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "fixed-recall-outreach"}):
        fig.savefig(PRESENTATION / "assets/fixed-recall-outreach.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
