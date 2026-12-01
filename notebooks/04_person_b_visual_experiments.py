# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How trees and forests make student outcome predictions
#
# These experiments supplement the principal Person B analysis. All new fits
# and validation use the first fold of the original seeded five-fold stratified
# split inside the frozen training set. One fold makes the mechanisms visible
# at low computational cost. It does not measure variation across folds.
# The student transition analysis describes existing holdout predictions.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

root = Path.cwd()
if not (root / "results").is_dir():
    root = root.parent
sys.path.insert(0, str(root / "src"))

from student_success import CLASS_LABELS
from student_success.data import get_features_and_target, load_dataset
from student_success.features import get_feature_columns
from student_success.logistic_regression import build_logistic_regression_pipeline
from student_success.random_forest import build_pipeline
from student_success.split import SEED, load_split_indices

results = root / "results"
figure_dir = root / "figures" / "random_forest" / "visual_experiments"
figure_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none",
})


def export_figure(fig, name):
    fig.savefig(figure_dir / f"{name}.png", dpi=180, facecolor="white")
    svg = figure_dir / f"{name}.svg"
    with plt.rc_context({"svg.hashsalt": name}):
        fig.savefig(svg, facecolor="white", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


train_rows, holdout_rows = load_split_indices(root / "data/processed/split_indices.npz")
columns = get_feature_columns("first_semester")
X, y = get_features_and_target(load_dataset(), columns)
X_train, y_train = X.iloc[train_rows], y.iloc[train_rows]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fit_rows, validation_rows = next(cv.split(X_train, y_train))
X_fit, y_fit = X_train.iloc[fit_rows], y_train.iloc[fit_rows]
X_val, y_val = X_train.iloc[validation_rows], y_train.iloc[validation_rows]
assert not X_fit.index.intersection(X_val.index).size
assert not X_fit.index.union(X_val.index).intersection(holdout_rows).size
print(f"{len(X_fit):,} fit students and {len(X_val):,} validation students.")

# %% [markdown]
# ## A. How does model family change the shape of a decision region?
#
# Admission grade measures preparation at entry. Approved first-semester units
# measure subsequent progress. The two variables represent different moments
# and retain interpretable units. The tree and forest share a depth limit of
# five and consider both features per split to make their boundaries legible.
# Logistic Regression uses the shared scaled pipeline. The view shows up to
# the 99th percentile of training unit counts (rounded up), where most students
# lie. All fold rows still enter the fits. Dots show validation students in
# view. Jitter separates overlapping unit counts and is used only for display.

# %%
pair = ["Admission grade", "Curricular units 1st sem (approved)"]
region_models = {
    "Logistic Regression": build_logistic_regression_pipeline(X_fit[pair]),
    "Decision Tree": build_pipeline(
        X_fit[pair], DecisionTreeClassifier(max_depth=5, random_state=SEED)
    ),
    "Random Forest": build_pipeline(
        X_fit[pair], RandomForestClassifier(
            n_estimators=100, max_depth=5, max_features=None, random_state=SEED
        ),
    ),
}
observations = X_val[pair].dropna()
unit_limit = int(np.ceil(X_fit[pair[1]].quantile(0.99)))
complete_observations = len(observations)
observations = observations.loc[observations[pair[1]].le(unit_limit)]
bounds = X_fit[pair].agg(["min", "max"])
bounds.loc["min"] = np.minimum(bounds.loc["min"], observations.min())
bounds.loc["max"] = np.maximum(bounds.loc["max"], observations.max())
grade = np.linspace(bounds.iloc[0, 0] - 1, bounds.iloc[1, 0] + 1, 450)
units = np.linspace(-0.5, unit_limit + 0.5, 270)
grade_grid, unit_grid = np.meshgrid(grade, units)
grid = pd.DataFrame({pair[0]: grade_grid.ravel(), pair[1]: unit_grid.ravel()})
labels = list(CLASS_LABELS)
label_index = {label: index for index, label in enumerate(labels)}
colors = dict(zip(labels, ["#a63d22", "#6a45a0", "#007267"]))
jitter = np.random.default_rng(SEED).uniform(-0.2, 0.2, len(observations))

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), sharex=True, sharey=True, layout="constrained")
for ax, (name, pipeline) in zip(axes, region_models.items()):
    pipeline.fit(X_fit[pair], y_fit)
    region = pd.Series(pipeline.predict(grid)).map(label_index).to_numpy().reshape(grade_grid.shape)
    ax.pcolormesh(grade, units, region, cmap=ListedColormap(list(colors.values())),
                  vmin=-0.5, vmax=len(labels) - 0.5, alpha=0.20, shading="nearest")
    ax.scatter(observations[pair[0]], observations[pair[1]] + jitter,
               c=y_val.loc[observations.index].map(colors), s=10, alpha=0.55, linewidths=0)
    ax.set(title=name, xlim=(grade[0], grade[-1]), ylim=(units[0], units[-1]))
axes[0].set_ylabel("Approved first-semester units")
fig.supxlabel("Admission grade")
fig.suptitle("Supplementary two-feature models · background prediction, dots observed outcome")
axes[0].legend(
    handles=[Line2D([], [], marker="o", linestyle="", color=color, label=label)
             for label, color in colors.items()],
    loc="upper left", framealpha=0.95,
)
plt.show()
print(f"Displayed {len(observations)} of {complete_observations} complete validation observations.")

# %% [markdown]
# A multinomial linear model compares linear class scores, producing straight
# boundaries where two winning scores tie. A tree recursively thresholds one
# variable at a time, producing rectangular partitions. The forest averages
# class probabilities across its trees before selecting a class. That can
# combine smaller rectangles into more elaborate regions. Here approved units
# dominate the three maps. The purple Enrolled region is narrow where present,
# and its dots overlap the other outcomes. This makes the comparison useful
# for explaining boundaries and overlap in the viva. The forest's added
# flexibility is visually subtle in this pair. Sparse regions reflect
# extrapolation, and the sampled grid approximates the boundaries.

# %% [markdown]
# ## B. How sensitive is a prediction to which trees vote?
#
# Fit a 100-tree first-semester forest using the principal selected depth,
# leaf size and candidate-feature count. Randomly reorder its trees 100 times
# and average probabilities along each prefix. Each order samples trees without
# replacement from the same fitted forest. Validation macro-F1 measures
# predictive performance. Disagreement with the full forest measures how
# closely a prefix reproduces its classifications.

# %%
forest_search = pd.read_csv(results / "random_forest_search_first_semester.csv")
selected = forest_search.loc[forest_search["rank_test_score"].idxmin()]
assert pd.isna(selected["param_classifier__max_depth"])
assert float(selected["param_classifier__max_features"]) == 0.5
leaf_size = int(selected["param_classifier__min_samples_leaf"])
n_trees = 100
forest = build_pipeline(X_fit, RandomForestClassifier(
    n_estimators=n_trees, min_samples_leaf=leaf_size, max_features=0.5,
    random_state=SEED,
)).fit(X_fit, y_fit)

transformed_val = forest["preprocessor"].transform(X_val)
classifier = forest["classifier"]
classes = classifier.classes_
assert set(classes) == set(labels)
# Individual sklearn forest trees use encoded class positions.
tree_probabilities = []
for tree in classifier.estimators_:
    encoded_classes = tree.classes_.astype(int)
    np.testing.assert_array_equal(encoded_classes, tree.classes_)
    assert np.all((0 <= encoded_classes) & (encoded_classes < len(classes)))
    probabilities = np.zeros((len(X_val), len(classes)))
    probabilities[:, encoded_classes] = tree.predict_proba(transformed_val)
    tree_probabilities.append(probabilities)
tree_probabilities = np.stack(tree_probabilities)
full_predictions = forest.predict(X_val)
np.testing.assert_allclose(tree_probabilities.mean(axis=0), forest.predict_proba(X_val))
np.testing.assert_array_equal(classes[tree_probabilities.mean(axis=0).argmax(axis=1)], full_predictions)

sizes = np.arange(1, n_trees + 1)
rng = np.random.default_rng(SEED)
validation_class = y_val.to_numpy()[:, None] == classes
full_codes = forest.predict_proba(X_val).argmax(axis=1)
f1_by_order, disagreement_by_order = [], []
for _ in range(100):
    order = rng.permutation(n_trees)
    # Dividing by the number of trees cannot change the argmax.
    codes = tree_probabilities[order].cumsum(axis=0).argmax(axis=2)
    np.testing.assert_array_equal(codes[-1], full_codes)
    predicted_class = codes[:, :, None] == np.arange(len(classes))
    true_positives = (predicted_class & validation_class).sum(axis=1)
    # Per-class F1 = 2 TP / (number predicted + number actually in class).
    denominator = predicted_class.sum(axis=1) + validation_class.sum(axis=0)
    scores = (2 * true_positives / denominator).mean(axis=1)
    for index in (0, 19, -1):
        np.testing.assert_allclose(scores[index], f1_score(y_val, classes[codes[index]], average="macro"))
    f1_by_order.append(scores)
    disagreement_by_order.append((codes != full_codes).mean(axis=1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
for ax, values, title, color, marks in zip(
    axes, [f1_by_order, disagreement_by_order],
    ["Validation macro-F1", "Disagreement with the 100-tree forest"],
    ["#007267", "#6a45a0"], [(20,), (20, 50)],
):
    mean = np.mean(values, axis=0)
    low, high = np.quantile(values, [0.1, 0.9], axis=0)
    ax.fill_between(sizes, low, high, color=color, alpha=0.20,
                    label="10th–90th percentile across tree orders")
    ax.plot(sizes, mean, color=color, linewidth=2, label="Mean")
    for size in marks:
        value = mean[size - 1]
        ax.scatter(size, value, color=color, s=28, zorder=3)
        ax.annotate(f"{value:.3f}" if ax is axes[0] else f"{value:.1%}",
                    (size, value), xytext=(0, -24 if ax is axes[0] else 11),
                    textcoords="offset points", ha="center", color=color, fontweight="bold")
    ax.set(title=title, xlabel="Trees aggregated", xlim=(1, n_trees))
    ax.set_xticks([1, 20, 50, 75, 100])
axes[0].legend(loc="lower right", fontsize=10)
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].set_ylim(bottom=0)
fig.suptitle("Macro-F1 levels off while predictions keep stabilizing", fontsize=17)
export_figure(fig, "ensemble_stabilization")
plt.show()

checkpoints = [1, 5, 20, 50, 100]
ensemble_summary = pd.DataFrame({
    "Mean macro-F1": np.mean(f1_by_order, axis=0),
    "Macro-F1 10th–90th percentile width": np.ptp(np.quantile(f1_by_order, [0.1, 0.9], axis=0), axis=0),
    "Mean disagreement": np.mean(disagreement_by_order, axis=0),
}, index=pd.Index(sizes, name="Trees aggregated"))
display(ensemble_summary.loc[checkpoints].round(3))

# %% [markdown]
# Prefix predictions converge to the full forest by construction. The rate
# shows how quickly tree composition matters less in this forest. Errors and
# decisions shared across many trees need not disappear with averaging.
#
# Mean macro-F1 rises from 0.534 for one tree to 0.598 at 20 trees, then stays
# around 0.60. Meanwhile mean disagreement falls from 28.6% to 8.2% at 20
# trees and to 4.0% at 50. Predictions keep settling after average predictive
# performance levels off. The shaded bands describe prefixes on a fixed fold
# with a fixed forest. They cannot quantify variance across training datasets
# or identify an optimal forest size.

# %% [markdown]
# ## C. When do student paths first use an academic feature?
#
# Compare square-root and half-feature sampling at maximum depth five and
# with no depth limit. The configurations match principal grid entries.
# Everything else is held fixed, including bootstrap and tree seeds, minimum
# leaf size and the validation students. Count a hit when one of the six
# first-semester academic variables is selected at a visited split. The root
# is decision 1, and a path that terminates without a hit stays in the denominator.

# %%
academic_columns = set(columns) - set(get_feature_columns("enrollment_only"))
preprocessor = forest["preprocessor"]
feature_names = preprocessor.get_feature_names_out()
academic_indices = np.flatnonzero(np.isin(feature_names, [
    f"numeric__{column}" for column in academic_columns
]))
assert len(academic_indices) == len(academic_columns) == 6


def first_academic_decisions(classifier, transformed_students, academic_indices):
    """Return the first selected academic decision for each student and tree."""
    hits_by_tree = []
    for tree in classifier.estimators_:
        structure = tree.tree_
        # compute_node_depths numbers the root 1, so a split's depth is its decision number.
        depths = structure.compute_node_depths()
        academic_nodes = np.isin(structure.feature, academic_indices)
        path = tree.decision_path(transformed_students).tocoo()
        hits = academic_nodes[path.col]
        first = np.full(transformed_students.shape[0], np.inf)
        np.minimum.at(first, path.row[hits], depths[path.col[hits]])
        hits_by_tree.append(first)
    return np.stack(hits_by_tree)


path_results = {}
path_summary = []
candidate_counts = {}
for depth in (5, None):
    for sampling in ("sqrt", 0.5):
        if depth is None and sampling == 0.5:
            fitted = forest
        else:
            fitted = build_pipeline(X_fit, RandomForestClassifier(
                n_estimators=n_trees, max_depth=depth, min_samples_leaf=leaf_size,
                max_features=sampling, random_state=SEED,
            )).fit(X_fit, y_fit)
        np.testing.assert_array_equal(fitted["preprocessor"].get_feature_names_out(), feature_names)
        model = fitted["classifier"]
        candidate_counts[sampling] = model.estimators_[0].max_features_
        for tree, reference_tree in zip(model.estimators_, classifier.estimators_):
            assert tree.random_state == reference_tree.random_state
        first = first_academic_decisions(
            model, fitted["preprocessor"].transform(X_val), academic_indices
        )
        assert first.shape == (n_trees, len(X_val))
        max_depth = max(tree.tree_.max_depth for tree in model.estimators_)
        assert np.all(first[np.isfinite(first)] <= max_depth)
        root_share = np.mean([tree.tree_.feature[0] in academic_indices for tree in model.estimators_])
        np.testing.assert_allclose((first == 1).mean(), root_share)
        path_results[depth, sampling] = (first, max_depth)
        path_summary.append({
            "Depth limit": depth or "Unlimited",
            "Candidate features": f"{candidate_counts[sampling]} ({sampling})",
            "Academic root": root_share,
            "By decision 5": (first <= 5).mean(),
            "By terminal leaf": np.isfinite(first).mean(),
            "Fold macro-F1": f1_score(y_val, fitted.predict(X_val), average="macro"),
        })

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True, layout="constrained")
last_decision = max(max_depth for _, max_depth in path_results.values())
decisions = np.arange(last_decision + 1)
display_limit = min(last_decision, 20)
restricted_end = 5
restricted_share = (path_results[5, "sqrt"][0] <= restricted_end).mean()
terminal_share = np.isfinite(path_results[None, "sqrt"][0]).mean()
wide_share = (path_results[5, 0.5][0] <= restricted_end).mean()
np.testing.assert_equal(wide_share, (path_results[None, 0.5][0] <= restricted_end).mean())
for ax, depth in zip(axes, (5, None)):
    for sampling, label, color, style in [
        ("sqrt", "Square root", "#a63d22", "--"),
        (0.5, "Half", "#007267", "-"),
    ]:
        first, _ = path_results[depth, sampling]
        cumulative = np.array([(first <= decision).mean() for decision in decisions])
        assert np.all(np.diff(cumulative) >= 0)
        np.testing.assert_allclose(cumulative[-1], np.isfinite(first).mean())
        shown = decisions <= (depth or display_limit)
        ax.step(decisions[shown], cumulative[shown], where="post", color=color, linestyle=style,
                linewidth=2, label=f"{label} ({candidate_counts[sampling]})")
    ax.axvline(restricted_end, color="0.65", linestyle=":", linewidth=1)
    ax.set(title="Depth limited to 5" if depth else "Unlimited depth",
           xlabel="Decisions traversed", xlim=(0, display_limit), ylim=(0, 1.07),
           xticks=[0, 5, 10, 15, 20])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set_ylabel("Paths that encountered an academic split")
axes[0].annotate(f"{wide_share:.0%} by decision 5\nwith 109 candidates in both forests",
                 (5, wide_share), xytext=(6, .99), textcoords="data",
                 va="top", color="#007267",
                 arrowprops={"arrowstyle": "-", "color": "#007267"})
axes[0].scatter(5, restricted_share, color="#a63d22", zorder=3)
axes[0].annotate(f"{restricted_share:.1%} at depth limit",
                 (5, restricted_share), xytext=(8, 0), textcoords="offset points",
                 va="center", color="#a63d22", fontweight="bold")
axes[0].text(0.56, 0.36, "No decisions after depth 5", transform=axes[0].transAxes,
             ha="center", color="0.35", fontsize=11)
axes[1].text(0.43, 0.60, f"{terminal_share:.1%} by terminal leaf\n(includes paths beyond 20 decisions)",
             transform=axes[1].transAxes, color="#a63d22", fontsize=11)
axes[1].legend(title="Candidates per split", loc="lower right", fontsize=10)
fig.suptitle("Deeper trees compensate for limited feature sampling\n"
             "Share of student–tree paths that use at least one first-semester academic feature",
             fontsize=15, linespacing=1.5)
export_figure(fig, "academic_feature_paths")
plt.show()
print(f"{len(feature_names)} transformed inputs, including {len(academic_indices)} first-semester variables.")
display(pd.DataFrame(path_summary).round(3))

# %% [markdown]
# Each curve uses 70,800 student–tree paths throughout. The figure focuses on
# the first 20 decisions and the table includes all paths through their leaves.
# With 14 candidates, 23% of roots selected academic features, compared with
# 80% with 109 candidates. With 14 candidates, removing the depth limit raised
# terminal coverage from 72.3% to 97.3%. With 109 candidates, every path used
# an academic split by decision five. On this fold the macro-F1 gain from
# widening the candidate pool was 0.092 at depth five and 0.014 without a limit.
#
# These observations support the proposed mechanism of later exposure with
# greater depth. A higher candidate count gives academic features more chances
# to participate, and a longer path gives them more chances to be selected.
# The tree structures reveal selected splits. They cannot recover all candidates
# considered, measure feature importance, or identify the cause of the macro-F1
# interaction.

# %% [markdown]
# ## D. Which students gain or lose a correct prediction?
#
# Align the saved enrollment and first-semester predictions by held-out row
# identifier and check that actual labels agree. For each model, count all
# four transitions in correctness. No additional models are fitted.

# %%
predictions = pd.read_csv(results / "held_out_predictions.csv")
scenarios = ["enrollment_only", "first_semester"]
models = ["Logistic Regression", "Random Forest"]
transitions = {}
comparisons = pd.read_csv(results / "model_comparison.csv")
for name in models:
    rows = predictions.loc[predictions["model"].eq(name)]
    predicted = rows.pivot(index="row_id", columns="scenario", values="predicted")[scenarios]
    actual = rows.pivot(index="row_id", columns="scenario", values="actual")[scenarios]
    np.testing.assert_array_equal(predicted.index, np.sort(holdout_rows))
    assert predicted.notna().all().all() and actual.notna().all().all()
    np.testing.assert_array_equal(actual.iloc[:, 0], actual.iloc[:, 1])
    correct = predicted.eq(actual)
    before, after = (correct[scenario].to_numpy() for scenario in scenarios)
    transitions[name] = np.array([
        [(before & after).sum(), (before & ~after).sum()],
        [(~before & after).sum(), (~before & ~after).sum()],
    ])
    counts = transitions[name]
    assert counts.sum() == len(holdout_rows)
    np.testing.assert_equal(counts[1, 0] - counts[0, 1], after.sum() - before.sum())
    saved = comparisons.loc[comparisons["model"].eq(name) & comparisons["split"].eq("test")]
    saved = saved.set_index("scenario").loc[scenarios]
    np.testing.assert_allclose(correct.mean(), saved["accuracy"])
    np.testing.assert_allclose(
        [f1_score(actual[scenario], predicted[scenario], average="macro") for scenario in scenarios],
        saved["macro_f1"],
    )

fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True, layout="constrained")
for ax, (name, counts) in zip(axes, transitions.items()):
    for (row, column), count in np.ndenumerate(counts):
        color = {(0, 1): "#f8ddd3", (1, 0): "#cdebe5"}.get((row, column), "#f0f1f3")
        ax.add_patch(plt.Rectangle((column, row), 1, 1, facecolor=color,
                                   edgecolor="white", linewidth=2))
        label = [["Stayed correct", "Lost"], ["Gained", "Stayed incorrect"]][row][column]
        ax.text(column + 0.5, row + 0.48, f"{count}\n{label}",
                ha="center", va="center", fontsize=14)
    ax.set(title=name, xlim=(0, 2), ylim=(2, 0), aspect="equal")
    ax.set_xticks([0.5, 1.5], ["Correct", "Incorrect"])
    ax.set_yticks([0.5, 1.5], ["Correct", "Incorrect"])
    ax.tick_params(length=0)
    ax.set_xlabel("First semester")
    ax.spines[["left", "bottom"]].set_visible(False)
axes[0].set_ylabel("Enrollment")
fig.suptitle(f"How prediction correctness changed for {len(holdout_rows)} held-out students")
export_figure(fig, "student_correctness_transitions")
plt.show()

# %% [markdown]
# Logistic Regression gained 168 correct classifications and lost 45. Random
# Forest gained 182 and lost 55. Adding features can move individual students
# across the decision boundary in either direction. The difference between gains and losses
# measures a change in the count of correct classifications. Macro-F1 weights
# each class equally and depends on its precision and recall, so the transition
# counts do not decompose the change in macro-F1.

# %% [markdown]
# ## Principal results for the presentation
#
# These figures read the saved holdout comparison and five-fold training-only
# search results. The annotations use the unrounded scores.

# %%
heldout_scores = comparisons.loc[comparisons["split"].eq("test")].pivot(
    index="model", columns="scenario", values="macro_f1"
).loc[models, scenarios]
information_gain = heldout_scores.diff(axis=1).iloc[:, 1]
lr_lead = heldout_scores.loc["Logistic Regression"] - heldout_scores.loc["Random Forest"]
display(heldout_scores.assign(information_gain=information_gain).round(4))
print("Logistic Regression lead by scenario:", lr_lead.round(4).to_dict())

fig, ax = plt.subplots(figsize=(9.5, 4.1), layout="constrained")
positions = np.arange(len(models))
for scenario, label, offset, color in zip(
    scenarios, ["Enrollment", "Enrollment + semester one"], [-0.16, 0.16], ["#6a45a0", "#007267"]
):
    bars = ax.barh(positions + offset, heldout_scores[scenario], height=0.28,
                   color=color, label=label)
    ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=11)
for position, gain in zip(positions, information_gain):
    ax.text(0.69, position, f"+{gain:.3f}", va="center", ha="center",
            color="#007267", fontweight="bold")
ax.text(0.69, -0.46, "Change in macro-F1", va="center", ha="center", fontsize=11)
ax.set(xlabel="Held-out macro-F1", xlim=(0, 0.77), ylim=(1.48, -0.61),
       yticks=positions, yticklabels=models, xticks=np.arange(0, 0.7, 0.1))
ax.legend(loc="upper left", ncols=2, frameon=False, fontsize=11)
ax.set_title("Additional information matters more than model choice", fontsize=17, pad=12)
export_figure(fig, "held_out_model_comparison")
plt.show()

complexity = forest_search.loc[
    forest_search["param_classifier__min_samples_leaf"].eq(1)
    & forest_search["param_classifier__max_features"].eq("0.5")
].set_index("param_classifier__max_depth").loc[
    [5, 10, np.nan], ["mean_train_score", "mean_test_score"]
]
train_f1 = complexity["mean_train_score"].to_numpy()
validation_f1 = complexity["mean_test_score"].to_numpy()
extra_validation = validation_f1[-1] - validation_f1[-2]
display(complexity.round(4))

fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
depth_positions = np.arange(len(complexity))
ax.fill_between(depth_positions, validation_f1, train_f1, color="#eae6f2",
                label="Generalization gap")
ax.plot(depth_positions, train_f1, "o-", color="#6a45a0", linewidth=2, label="Training")
ax.plot(depth_positions, validation_f1, "s--", color="#007267", linewidth=2, label="Validation")
ax.annotate(f"{train_f1[-1]:.3f} training", (2, train_f1[-1]), xytext=(-10, -22),
            textcoords="offset points", ha="right", va="top", color="#6a45a0")
ax.annotate(f"+{extra_validation:.3f} validation vs. depth 10", (2, validation_f1[-1]), xytext=(-12, 12),
            textcoords="offset points", ha="right", color="#007267")
ax.set(ylabel="Mean macro-F1 across 5 training-set folds", xlabel="Maximum tree depth",
       xlim=(-0.08, 2.08), ylim=(0.5, 1.04), xticks=depth_positions,
       xticklabels=["5", "10", "Unlimited"])
ax.legend(loc="upper left", frameon=False, fontsize=11)
fig.suptitle("Unlimited depth fits training perfectly with little validation gain\n"
             "First semester · Minimum leaf size 1 · Half the features per split",
             fontsize=15, linespacing=1.5)
export_figure(fig, "complexity_and_generalization")
plt.show()

# %% [markdown]
# Logistic Regression scores slightly higher in both held-out scenarios.
# The paired gaps are descriptive. The comparison does not estimate uncertainty
# or establish a general ranking of model families.
#
# The depth plot shows stronger training fit with a larger generalization gap.
# Mean validation macro-F1 still increases slightly from 10 to unlimited.
#
# ## Presentation shortlist
#
# **Lead with the held-out comparison.** Follow with academic feature paths
# to explain a project-specific forest behavior.
#
# **Use ensemble stabilization if time allows.** The disagreement panel shows stability
# continuing to improve after macro-F1 levels off. Explain why the two curves
# answer different questions and why disagreement must reach zero at 100 trees.
#
# **Keep the depth plot and student matrix as backups.** The matrix
# show how aggregate gains coexist with individual losses in a compact view.
# The two-feature regions are viva material. Retain the interpretable feature
# pair rather than searching for a more dramatic separation.
