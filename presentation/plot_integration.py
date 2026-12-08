"""Annotate the two candidate figures that need integration-specific SVGs."""

import matplotlib.pyplot as plt
import pandas as pd

from .plot_candidates import (
    PRESENTATION,
    PROGRESS_GROUPS,
    SCENARIOS,
    TIMES,
    confusion_matrices,
    dropout_by_age_and_progress,
    read,
    student_progress,
)
from .plot_style import PLOT_STYLE, save_slide_svg

ASSETS = PRESENTATION / "assets" / "integration"


def confusion_with_macro_f1():
    fig = confusion_matrices()
    results = read("model_comparison")
    scores = results.loc[results["split"].eq("test") & results["model"].eq("Random Forest")]
    macro_f1 = scores.set_index("scenario")["macro_f1"]
    for ax, scenario, label in zip(fig.axes, SCENARIOS, TIMES):
        ax.set_title(f"{label} · Macro-F1 {macro_f1[scenario]:.3f}")
    return fig


def age_progress_with_counts():
    train = student_progress()
    fig = dropout_by_age_and_progress(train)
    ax = fig.axes[0]
    age = train["Age at enrollment"]
    groups = [
        pd.Series(True, index=train.index),
        train["progress"].eq(PROGRESS_GROUPS[0]),
        train["progress"].isin(PROGRESS_GROUPS[1:3]),
        train["progress"].eq(PROGRESS_GROUPS[3]),
    ]
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    ax.set_yticks(ax.get_yticks(), [
        f"{label}\nn = {(group & age.le(20)).sum():,} / {(group & age.gt(20)).sum():,}"
        for label, group in zip(labels, groups)
    ])
    return fig


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**PLOT_STYLE, "font.size": 14}):
        for name, plot in [
            ("forest-confusion-comparison", confusion_with_macro_f1),
            ("age-and-progress", age_progress_with_counts),
        ]:
            fig = plot()
            save_slide_svg(fig, ASSETS / f"{name}.svg")
            plt.close(fig)


if __name__ == "__main__":
    main()
