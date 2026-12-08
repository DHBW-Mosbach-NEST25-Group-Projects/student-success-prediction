"""Render the training-set views of outcomes, academic progress and age."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.student_success import CLASS_LABELS, TARGET_COLUMN
from src.student_success.data import DEFAULT_DATA_PATH, load_dataset
from src.student_success.split import load_split_indices

from .plot_style import ENROLLMENT, FIRST_SEMESTER, PLOT_STYLE, save_slide_svg

OUTCOME_COLORS = {"Dropout": "#b65055", "Enrolled": "#b76838", "Graduate": "#3e8664"}
UNITS_PASSED = "Curricular units 1st sem (approved)"
GRID = "#dce5e4"
PROGRESS_GROUPS = [
    "Passed none", "Passed less than half", "Passed at least half, but not all",
    "Passed all", "No units registered",
]


def load_training_students():
    students = load_dataset()
    train_index, _ = load_split_indices(
        DEFAULT_DATA_PATH.with_name("split_indices.npz"), students
    )
    return students.iloc[train_index]


def plot_approved_units(train):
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


def student_progress(train):
    train = train.copy()
    registered = train["Curricular units 1st sem (enrolled)"]
    passed = train[UNITS_PASSED]
    train["progress"] = np.select(
        [registered.eq(0), passed.eq(0), passed.mul(2).lt(registered), passed.lt(registered)],
        [PROGRESS_GROUPS[4], *PROGRESS_GROUPS[:3]],
        default=PROGRESS_GROUPS[3],
    )
    return train


def horizontal_axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID)


def outcomes_by_progress(train):
    counts = pd.crosstab(train["progress"], train[TARGET_COLUMN]).loc[
        PROGRESS_GROUPS, list(CLASS_LABELS)
    ]
    totals = counts.sum(axis=1)
    shares = counts.div(totals, axis=0)
    fig, ax = plt.subplots(figsize=(10.5, 3.75), layout="constrained")
    rows = np.arange(len(shares))
    left = np.zeros(len(shares))
    for outcome in CLASS_LABELS:
        values = shares[outcome]
        bars = ax.barh(rows, values, height=0.58, left=left, color=OUTCOME_COLORS[outcome],
                       label=outcome)
        ax.bar_label(
            bars, labels=[f"{value:.0%}" if value >= .08 else "" for value in values],
            label_type="center", color="white", fontsize=15, weight="bold",
        )
        left += values.to_numpy()
    ax.set_yticks(rows, [f"{group}  ·  n={total:,}" for group, total in totals.items()])
    ax.set(xlim=(0, 1), ylim=(len(rows) - .5, -.5),
           xlabel="Share of students in each group", xticks=np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    horizontal_axis(ax)
    fig.legend(loc="outside upper center", ncols=3, frameon=False)
    return fig


def paired_points(ax, scores, series, fmt, gap):
    """Show endpoints on a shared scale; separate close labels vertically."""
    rows = np.arange(len(scores))
    ax.hlines(rows, scores.min(axis=1), scores.max(axis=1), color="#a8b7b7", lw=3)
    for index, (column, label, color, marker) in enumerate(series):
        ax.scatter(scores[column], rows, c=color, marker=marker, s=90, zorder=3, label=label)
        for row, value in enumerate(scores[column]):
            close = scores.iloc[row].max() - scores.iloc[row].min() < gap
            offset = -20 if close and index == 0 else 10
            ax.annotate(fmt.format(value), (value, row), xytext=(0, offset),
                        textcoords="offset points", ha="center", color=color, weight="bold")
    ax.set_yticks(rows, scores.index)
    ax.set_ylim(len(rows) - 0.47, -0.5)
    horizontal_axis(ax)


def dropout_by_age_and_progress(train):
    age_groups = ["20 or younger", "21 or older"]
    # Age 20 is the median enrollment age in the frozen training set.
    age_group = np.where(train["Age at enrollment"].le(20), *age_groups)
    dropout = train[TARGET_COLUMN].eq("Dropout")
    progress_groups = [PROGRESS_GROUPS[0], "Passed some", PROGRESS_GROUPS[3]]
    progress = train["progress"].replace(dict.fromkeys(PROGRESS_GROUPS[1:3], "Passed some"))
    by_age = dropout.groupby(age_group)
    by_progress = dropout.groupby([progress, age_group])
    overall_label = ["At enrollment · All students"]
    rates = pd.concat([
        by_age.mean().to_frame().T.set_axis(overall_label),
        by_progress.mean().unstack().loc[progress_groups],
    ])
    counts = pd.concat([
        by_age.size().to_frame().T.set_axis(overall_label),
        by_progress.size().unstack().loc[progress_groups],
    ])[age_groups]
    fig, ax = plt.subplots(figsize=(10.5, 3.75), layout="constrained")
    paired_points(ax, rates, [
        (age_groups[0], age_groups[0], ENROLLMENT, "o"),
        (age_groups[1], age_groups[1], FIRST_SEMESTER, "s"),
    ], "{:.0%}", .08)
    ax.set_yticks(ax.get_yticks(), [
        f"{label}\nn = {younger:,} / {older:,}"
        for label, younger, older in counts.itertuples(name=None)
    ])
    ax.axhline(.5, color=GRID, lw=1.5)
    ax.set(xlim=(0, 1), xlabel="Share who eventually dropped out",
           xticks=np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(title="Age at enrollment", loc="outside upper center", ncols=2, frameon=False)
    return fig


def write_assets(assets):
    train = load_training_students()
    with plt.rc_context({**PLOT_STYLE, "font.size": 13}):
        fig = plot_approved_units(train)
        save_slide_svg(fig, assets / "approved-units.svg")
        plt.close(fig)

    progress = student_progress(train)
    with plt.rc_context({**PLOT_STYLE, "font.size": 14}):
        for plot, filename in [
            (outcomes_by_progress, "outcomes-by-progress.svg"),
            (dropout_by_age_and_progress, "dropout-by-age-and-progress.svg"),
        ]:
            fig = plot(progress)
            save_slide_svg(fig, assets / filename)
            plt.close(fig)
