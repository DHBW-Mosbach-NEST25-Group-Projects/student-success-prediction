"""Build the alternative deck's slide graphics without fitting any models."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.student_success import TARGET_COLUMN
from src.student_success.data import DEFAULT_DATA_PATH, load_dataset
from src.student_success.split import load_split_indices

from .plot_outcomes import OUTCOME_COLORS, UNITS_PASSED
from .plot_style import ENROLLMENT, FIRST_SEMESTER, PLOT_STYLE, save_slide_svg

PRESENTATION = Path(__file__).resolve().parent
RESULTS = PRESENTATION.parent / "results"
ASSETS = PRESENTATION / "assets" / "candidates"
MODELS = ["Logistic Regression", "Random Forest"]
OUTCOMES = ["Dropout", "Enrolled", "Graduate"]
SCENARIOS = ["enrollment_only", "first_semester"]
TIMES = ["Enrollment", "First semester"]
INK = "#23373b"
MUTED = "#53636c"
LOSS = "#9c424c"
GRID = "#dce5e4"
PALE = "#edf4f2"
PROGRESS_GROUPS = [
    "Passed none", "Passed less than half", "Passed at least half, but not all",
    "Passed all", "No units registered",
]


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def frame(height=3.55):
    return plt.subplots(figsize=(10.5, height), layout="constrained")


def horizontal_axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID)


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


def learning_endpoints():
    means = read("learning_curve_accuracy").groupby(
        ["model", "scenario", "fit_students"]
    )["validation_accuracy"].mean().unstack(["scenario", "fit_students"])
    means = means.loc[MODELS, [(SCENARIOS[0], 2800), (SCENARIOS[1], 350)]]
    means.columns = SCENARIOS
    fig, ax = frame()
    paired_points(ax, means, [
        (SCENARIOS[0], "Enrollment · 2,800 students", ENROLLMENT, "o"),
        (SCENARIOS[1], "First semester · 350 students", FIRST_SEMESTER, "s"),
    ], "{:.1%}", 0.04)
    ax.set(xlim=(0.50, 0.75), xlabel="Mean validation accuracy",
           xticks=np.arange(0.50, 0.76, 0.05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def confusion_matrices():
    data = read("random_forest_confusion_matrices").query("split == 'test'")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.78), layout="constrained",
                             gridspec_kw={"wspace": 0.12})
    cmap = LinearSegmentedColormap.from_list("row share", [PALE, FIRST_SEMESTER])
    for ax, scenario, label in zip(axes, SCENARIOS, TIMES):
        counts = data.loc[data["scenario"].eq(scenario)].pivot(
            index="actual", columns="predicted", values="count"
        ).loc[OUTCOMES, OUTCOMES]
        shares = counts.div(counts.sum(axis=1), axis=0).to_numpy()
        ax.imshow(shares, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for (row, column), share in np.ndenumerate(shares):
            if row == column:
                ax.add_patch(plt.Rectangle((column - 0.475, row - 0.475), 0.95, 0.95,
                                           fill=False, lw=1.6, edgecolor="#fafafa"))
            ax.text(column, row, f"{share:.0%}", ha="center", va="center",
                    color="white" if share >= 0.6 else INK, fontsize=18,
                    weight="bold" if row == column else "normal")
        ax.set(title=label, xlabel="Predicted outcome")
        ax.set_xticks(range(3), OUTCOMES)
        ax.set_yticks(range(3), OUTCOMES if ax is axes[0] else [""] * 3)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Actual outcome")
    return fig


def correctness_transitions():
    data = read("student_correctness_transitions").groupby("model")[["gained", "lost"]].sum()
    data = data.loc[MODELS]
    fig, ax = frame()
    rows = np.arange(len(data))
    for column, sign, color, label in [
        ("lost", -1, LOSS, "Right → Wrong"), ("gained", 1, FIRST_SEMESTER, "Wrong → Right")
    ]:
        bars = ax.barh(rows, sign * data[column], height=0.46, color=color, label=label)
        ax.bar_label(bars, labels=data[column], padding=8, weight="bold", color=color, fontsize=18)
    ax.set_yticks(rows, data.index)
    ax.set(xlim=(-215, 215), ylim=(1.5, -0.5), xticks=[-200, -100, 0, 100, 200],
           xlabel="Held-out students whose prediction changed correctness")
    ax.xaxis.set_major_formatter(lambda value, _: f"{abs(value):.0f}")
    horizontal_axis(ax)
    ax.axvline(0, color=INK, linewidth=1)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def tree_vs_forest():
    restricted = read("random_forest_matched_cv").query("scenario == 'first_semester'")
    restricted = restricted.set_index("model")["mean_validation_macro_f1"].rename(
        {"tree": "Decision Tree", "forest": "Random Forest"}
    )
    flexible = read("tree_vs_forest_flexible_cv").groupby(
        ["max_depth", "model"]
    )["validation_macro_f1"].mean().unstack()
    scores = pd.DataFrame([
        restricted, flexible.loc["10"], flexible.loc["unlimited"]
    ], index=["Depth 10 · leaf ≥ 5\nSquare-root feature sampling", "Depth 10 · leaf ≥ 1\nHalf the features per split",
              "Unlimited · leaf ≥ 1\nHalf the features per split"])
    fig, ax = frame(3.75)
    paired_points(ax, scores, [
        ("Decision Tree", "Decision Tree", MUTED, "o"),
        ("Random Forest", "Random Forest", FIRST_SEMESTER, "s"),
    ], "{:.3f}", 0.025)
    ax.set(xlim=(0.47, 0.67), xticks=[0.48, 0.52, 0.56, 0.60, 0.64],
           xlabel="Mean validation macro-F1")
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def stabilization():
    scores = read("ensemble_stabilization").groupby(["metric", "trees_aggregated"])["score"]
    means = scores.mean()
    limits = scores.quantile([0.1, 0.9]).unstack()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.75), layout="constrained")
    for ax, metric, color, title, marks in [
        (axes[0], "macro_f1", FIRST_SEMESTER, "Validation macro-F1", [1, 20, 100]),
        (axes[1], "disagreement_with_100_trees", ENROLLMENT, "Disagreement with 100 trees", [20, 50]),
    ]:
        curve = means.loc[metric]
        band = limits.loc[metric]
        ax.fill_between(curve.index, band[0.1], band[0.9], color=color, alpha=0.16)
        ax.plot(curve.index, curve, color=color, linewidth=2.3)
        for trees in marks:
            value = curve.loc[trees]
            label = f"{value:.3f}" if ax is axes[0] else f"{value:.1%}"
            ax.scatter(trees, value, s=45, color=color, zorder=3)
            offset = (14, 7) if trees == 1 else (-10, -20) if ax is axes[0] else (5, 11)
            ax.annotate(label, (trees, value), xytext=offset, textcoords="offset points",
                        ha="center", color=color, weight="bold")
        ax.set(title=title, xlim=(-2, 103), xticks=[1, 20, 50, 100])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set(ylim=(0.48, 0.66), yticks=[0.50, 0.55, 0.60, 0.65])
    axes[1].set(ylim=(-0.012, 0.355), yticks=[0, 0.1, 0.2, 0.3])
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.supxlabel("Trees averaged", fontsize=15)
    return fig


def adapt_decision_regions():
    """Restyle the saved contour paths and validation dots from notebook 04."""
    source = PRESENTATION.parent / "figures/random_forest/visual_experiments/decision_regions.svg"
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.parse(source).getroot()
    tag = f"{{{ns}}}"
    for parent in root.iter():
        for child in list(parent):
            if child.get("id") in {"legend_1", "patch_1"}:
                parent.remove(child)
    for node in root.iter(f"{tag}text"):
        if node.text.startswith("Supplementary two-feature models"):
            node.text = ""
        style = re.sub(r"font: (12|14\.4)px [^;]+", r"font: \1px DejaVu Sans", node.get("style"))
        node.set("style", style.replace("12px", "15px").replace("14.4px", "18px") + f"; fill: {INK}")
        if node.text == "Approved first-semester units":
            node.text = "Units passed"
    root.set("height", "311.2pt")
    root.set("viewBox", "0 20 950.4 311.2")
    ET.ElementTree(root).write(ASSETS / "b4.svg", encoding="utf-8", xml_declaration=True)


def reliance():
    groups = read("permutation_importance_summary").query("target_type == 'group'").set_index(
        ["scenario", "target"]
    )
    selected = groups.loc[[
        (SCENARIOS[0], "Enrollment inputs"),
        (SCENARIOS[1], "Enrollment inputs"),
        (SCENARIOS[1], "All first-semester inputs"),
    ], "mean_importance"]
    fig, ax = frame()
    bars = ax.barh([0, 1.15, 1.77], selected, height=0.42,
                   color=[ENROLLMENT, ENROLLMENT, FIRST_SEMESTER])
    ax.bar_label(bars, fmt="{:.3f}", padding=8, fontsize=17, weight="bold")
    ax.set_yticks([0, 1.15, 1.77], [
        "At enrollment · Enrollment inputs",
        "After semester one · Enrollment inputs", "After semester one · Semester inputs",
    ])
    ax.set(xlim=(0, 0.31), ylim=(2.18, -0.42), xlabel="Mean macro-F1 loss after shuffling",
           xticks=[0, .05, .10, .15, .20, .25, .30])
    horizontal_axis(ax)
    return fig


def joint_importance():
    scores = read("permutation_importance_summary").query(
        "scenario == 'first_semester'"
    ).set_index("target")["mean_importance"]
    approved = scores.loc["Curricular units 1st sem (approved)"]
    grade = scores.loc["Curricular units 1st sem (grade)"]
    joint = scores.loc["Approved units and grade"]

    fig, ax = frame()
    ax.barh(0, approved, height=0.43, color=MUTED)
    ax.barh(0, grade, left=approved, height=0.43, color="#647e87")
    bars = ax.barh(1, joint, height=0.43, color=FIRST_SEMESTER)
    ax.bar_label(bars, fmt="{:.3f}", padding=8, fontsize=17, weight="bold")
    ax.text(approved / 2, 0, f"Units passed  {approved:.4f}", ha="center", va="center",
            color="white", fontsize=15, weight="bold")
    ax.annotate(f"+ Grade {grade:.4f}", (approved + grade / 2, -0.20),
                xytext=(0, 17), textcoords="offset points", ha="center", fontsize=14,
                arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.text(approved + grade + 0.004, 0, f"{approved + grade:.4f}", va="center",
            fontsize=17, weight="bold")
    ax.set_yticks([0, 1], ["Shuffled separately\n(sum of losses)", "Shuffled together"])
    ax.set(xlim=(0, 0.30), ylim=(1.45, -0.72), xlabel="Mean macro-F1 loss after shuffling",
           xticks=np.arange(0, 0.31, .05))
    horizontal_axis(ax)
    return fig


def enrolled_profiles():
    groups = ["Actual Dropout", "Enrolled → Dropout", "Enrolled → Enrolled",
              "Enrolled → Graduate", "Actual Graduate"]
    profiles = read("enrolled_error_profiles").query("model == 'Random Forest'").set_index("group")
    counts = read("enrolled_error_profile_ecdf").query("model == 'Random Forest' and subset == 'all'")
    shares = counts.assign(units=counts["value"].clip(upper=10).astype(int)).pivot_table(
        index="group", columns="units", values="count", aggfunc="sum", fill_value=0,
    ).reindex(index=groups, columns=range(11), fill_value=0)
    assert shares.sum(axis=1).equals(profiles.loc[groups, "students"])
    shares = shares.div(shares.sum(axis=1), axis=0)
    fig, ax = frame(3.75)
    cmap = LinearSegmentedColormap.from_list("student share", [PALE, FIRST_SEMESTER])
    ax.imshow(shares, vmin=0, vmax=shares.to_numpy().max(), cmap=cmap, aspect="auto")
    for (row, units), share in np.ndenumerate(shares.to_numpy()):
        ax.text(units, row, f"{share:.0%}" if share >= .045 else "",
                ha="center", va="center", fontsize=13, color="white" if share >= .22 else INK)
    for row, median in enumerate(profiles.loc[groups, "median_approved_units"]):
        ax.add_patch(plt.Rectangle((median - 0.46, row - 0.46), 0.92, 0.92,
                                   fill=False, lw=2, edgecolor=INK))
    ax.axhline(.5, color="white", linewidth=3)
    ax.axhline(3.5, color="white", linewidth=3)
    ax.set_yticks(range(5), [f"{name}  ({profiles.loc[name, 'students']:,})" for name in groups])
    ax.set_xticks(range(11), [*range(10), "10+"])
    ax.set_xlabel("First-semester units passed · outlined cell shows group median")
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    return fig


def weighting_recall():
    data = read("class_weighting_summary").query("label == 'Enrolled' and metric == 'recall'")
    values = data.set_index(["scenario", "model"])["mean_paired_delta"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.45), layout="constrained", sharey=True)
    for ax, scenario, title in zip(axes, SCENARIOS, TIMES):
        bars = ax.barh([0, 1], values.loc[scenario, MODELS], height=.36,
                       color=[FIRST_SEMESTER, MUTED])
        ax.bar_label(bars, labels=[f"{v * 100:+.1f} pp" for v in bars.datavalues],
                     padding=7, weight="bold")
        ax.set(title=title, xlim=(0, .40), ylim=(1.5, -.5), xticks=[0, .10, .20, .30])
        ax.set_yticks([0, 1], MODELS)
        ax.xaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f}")
        horizontal_axis(ax)
    fig.supxlabel("Change in Enrolled recall with balanced weights (percentage points)", fontsize=14)
    return fig


def weighting_tradeoffs():
    data = read("class_weighting_summary").query(
        "scenario == 'first_semester' and model == 'Logistic Regression'"
    ).set_index(["label", "metric"])
    scores = data.loc[[
        ("Enrolled", "recall"), ("Enrolled", "precision"), ("overall", "accuracy"),
        ("overall", "macro_f1"), ("Enrolled", "roc_auc_ovr"),
    ], ["unweighted_mean", "balanced_mean"]]
    scores.index = ["Enrolled recall", "Enrolled precision", "Accuracy", "Macro-F1", "Enrolled ROC-AUC"]
    scores *= 100
    fig, ax = frame(3.75)
    paired_points(ax, scores, [
        ("unweighted_mean", "Unweighted", MUTED, "o"),
        ("balanced_mean", "Balanced", FIRST_SEMESTER, "s"),
    ], "{:.1f}", 4.5)
    ax.set(xlim=(18, 83), xticks=[20, 30, 40, 50, 60, 70, 80], xlabel="Mean validation score (0–100 scale)")
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def outreach(objective):
    data = read("dropout_operating_points").query("model == 'Random Forest'").set_index(
        ["objective", "scenario"]
    ).loc[objective, SCENARIOS, :]
    fig, ax = frame()
    rows = [0, 1]
    for key, label, color, left in [
        ("tp", "Eventual dropouts flagged", FIRST_SEMESTER, [0, 0]),
        ("fp", "Other students flagged", MUTED, data["tp"]),
    ]:
        bars = ax.barh(rows, data[key], left=left, height=.45, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:,.0f}" for v in bars.datavalues],
                     label_type="center", color="white", fontsize=17, weight="bold")
    xmax = 2400 if objective == "At least 80% recall" else 1000
    ax.set(xlim=(0, xmax), ylim=(1.47, -.47), xlabel="Students flagged",
           xticks=[0, 500, 1000, 1500, 2000] if xmax == 2400 else [0, 250, 500, 750, 1000])
    ax.set_yticks(rows, [f"{name}\n{recall:.1%} Dropout recall"
                        for name, recall in zip(TIMES, data["recall"])])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    horizontal_axis(ax)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def student_progress():
    students = load_dataset()
    train_index, _ = load_split_indices(
        DEFAULT_DATA_PATH.with_name("split_indices.npz"), students
    )
    train = students.iloc[train_index].copy()
    registered = train["Curricular units 1st sem (enrolled)"]
    passed = train[UNITS_PASSED]
    train["progress"] = np.select(
        [registered.eq(0), passed.eq(0), passed.mul(2).lt(registered), passed.lt(registered)],
        [PROGRESS_GROUPS[4], *PROGRESS_GROUPS[:3]],
        default=PROGRESS_GROUPS[3],
    )
    return train


def outcomes_by_progress(train):
    counts = pd.crosstab(train["progress"], train[TARGET_COLUMN]).loc[PROGRESS_GROUPS, OUTCOMES]
    totals = counts.sum(axis=1)
    shares = counts.div(totals, axis=0)
    fig, ax = frame(3.75)
    rows = np.arange(len(shares))
    left = np.zeros(len(shares))
    for outcome in OUTCOMES:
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


def outcome_pair_separation():
    data = read("validation_oof_probabilities")
    pairs = [("Dropout", "Graduate"), ("Dropout", "Enrolled"), ("Enrolled", "Graduate")]
    series = [
        (SCENARIOS[0], "Enrollment", ENROLLMENT, "o"),
        (SCENARIOS[1], "First semester", FIRST_SEMESTER, "s"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.75), layout="constrained")
    for ax, model in zip(axes, MODELS):
        scores = pd.DataFrame(index=[f"{first} vs {second}" for first, second in pairs])
        for scenario in SCENARIOS:
            predictions = data.loc[data["model"].eq(model) & data["scenario"].eq(scenario)]
            ranking = []
            for first, second in pairs:
                pair = predictions.loc[predictions["actual"].isin([first, second])]
                first_score = pair[f"p_{first}"]
                total_score = first_score + pair[f"p_{second}"]
                relative_score = first_score.div(total_score.where(total_score.ne(0))).fillna(.5)
                ranking.append(roc_auc_score(pair["actual"].eq(first), relative_score))
            scores[scenario] = ranking
        paired_points(ax, scores, series, "{:.0%}", .07)
        ax.set(title=model, xlim=(.5, 1), xticks=[.5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_yticklabels([])
    fig.supxlabel("Chance of correctly ranking two students, one from each outcome", fontsize=14)
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="outside upper center",
               ncols=2, frameon=False)
    return fig


def dropout_by_age_and_progress(train):
    age_groups = ["20 or younger", "21 or older"]
    age_group = np.where(train["Age at enrollment"].le(20), *age_groups)
    dropout = train[TARGET_COLUMN].eq("Dropout")
    progress_groups = [PROGRESS_GROUPS[0], "Passed some", PROGRESS_GROUPS[3]]
    progress = train["progress"].replace(dict.fromkeys(PROGRESS_GROUPS[1:3], "Passed some"))
    rate_by_progress = dropout.groupby([progress, age_group]).mean().unstack()
    overall = dropout.groupby(age_group).mean().to_frame().T
    overall.index = ["At enrollment · All students"]
    rates = pd.concat([overall, rate_by_progress.loc[progress_groups]])
    fig, ax = frame(3.75)
    paired_points(ax, rates, [
        (age_groups[0], age_groups[0], ENROLLMENT, "o"),
        (age_groups[1], age_groups[1], FIRST_SEMESTER, "s"),
    ], "{:.0%}", .08)
    ax.axhline(.5, color=GRID, lw=1.5)
    ax.set(xlim=(0, 1), xlabel="Share who eventually dropped out",
           xticks=np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(title="Age at enrollment", loc="outside upper center", ncols=2, frameon=False)
    return fig


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    train = student_progress()
    with plt.rc_context({**PLOT_STYLE, "font.size": 14}):
        for name, plot in [
            ("a2", learning_endpoints), ("a3", confusion_matrices),
            ("a4", correctness_transitions), ("b2", tree_vs_forest),
            ("b3", stabilization), ("c1", reliance), ("c3", joint_importance),
            ("d1", enrolled_profiles), ("d2", weighting_recall), ("d3", weighting_tradeoffs),
            ("d5", lambda: outreach("At least 80% recall")),
            ("d5-alt", lambda: outreach("At most 25% flagged")),
            ("e1", lambda: outcomes_by_progress(train)), ("e2", outcome_pair_separation),
            ("e3", lambda: dropout_by_age_and_progress(train)),
        ]:
            fig = plot()
            save_slide_svg(fig, ASSETS / f"{name}.svg")
            plt.close(fig)
    adapt_decision_regions()


if __name__ == "__main__":
    main()
