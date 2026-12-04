# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How student outcome predictions generalize and where they fail
#
# The tree mechanism illustrations use the first fold of the original seeded
# five-fold stratified split. The learning curves and dropout-score comparison
# use all five folds inside the frozen training split. Class reports and paired
# transitions describe the holdout. The exploratory Enrolled profiles use
# out-of-fold predictions on the training split.

# %%
import sys
from itertools import product
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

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
from student_success.visualization import export_figure

results = root / "results"
figure_dir = root / "figures" / "random_forest" / "visual_experiments"
figure_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none",
})


frame = load_dataset()
train_rows, holdout_rows = load_split_indices(root / "data/processed/split_indices.npz", frame)
columns = get_feature_columns("first_semester")
X, y = get_features_and_target(frame, columns)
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
    # Contour each class mask so interpolation cannot introduce a third class.
    for label, color in colors.items():
        ax.contourf(grade, units, region == label_index[label],
                    levels=[0.5, 1.5], colors=[color], alpha=0.20)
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
export_figure(fig, figure_dir, "decision_regions")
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

ensemble_runs = pd.concat([
    pd.DataFrame(values, columns=sizes).rename_axis("tree_order_index").stack()
    .rename("score").rename_axis(index=["tree_order_index", "trees_aggregated"])
    .reset_index().assign(metric=metric)
    for metric, values in [
        ("macro_f1", f1_by_order), ("disagreement_with_100_trees", disagreement_by_order),
    ]
], ignore_index=True)
ensemble_runs["tree_order"] = ensemble_runs.pop("tree_order_index") + 1
ensemble_runs = ensemble_runs.assign(
    model="Random Forest", scenario="first_semester", split="training_cv_validation",
    fold=1, seed=SEED, n_estimators=n_trees, min_samples_leaf=leaf_size,
    max_depth="unlimited", max_features=0.5,
)
ensemble_runs.to_csv(results / "ensemble_stabilization.csv", index=False)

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
export_figure(fig, figure_dir, "ensemble_stabilization")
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
path_curves = []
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
            "max_depth": depth or "unlimited", "max_features": sampling,
            "candidate_features": candidate_counts[sampling], "student_tree_paths": first.size,
            "academic_root_share": root_share, "academic_share_by_decision_5": (first <= 5).mean(),
            "academic_share_by_terminal_leaf": np.isfinite(first).mean(),
            "macro_f1": f1_score(y_val, fitted.predict(X_val), average="macro"),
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
        first, max_depth = path_results[depth, sampling]
        cumulative = np.array([(first <= decision).mean() for decision in decisions])
        assert np.all(np.diff(cumulative) >= 0)
        np.testing.assert_allclose(cumulative[-1], np.isfinite(first).mean())
        path_curves.append(pd.DataFrame({
            "max_depth": depth or "unlimited", "max_features": sampling,
            "decision": decisions, "cumulative_path_share": cumulative,
        }).loc[decisions <= max_depth])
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
export_figure(fig, figure_dir, "academic_feature_paths")
plt.show()
print(f"{len(feature_names)} transformed inputs, including {len(academic_indices)} first-semester variables.")
path_context = {
    "model": "Random Forest", "scenario": "first_semester", "split": "training_cv_validation",
    "fold": 1, "n_estimators": n_trees, "min_samples_leaf": leaf_size, "seed": SEED,
}
path_table = pd.DataFrame(path_summary).assign(**path_context)
path_table.to_csv(results / "academic_feature_paths_summary.csv", index=False)
pd.concat(path_curves, ignore_index=True).assign(**path_context).to_csv(
    results / "academic_feature_paths_curve.csv", index=False,
)
display(path_table.drop(columns=list(path_context)).round(3))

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
scenario_styles = {
    "enrollment_only": ("Enrollment", "#6a45a0"),
    "first_semester": ("First semester", "#007267"),
}
transitions = {}
transitions_by_class = []
first_semester_correct = {}
comparisons = pd.read_csv(results / "model_comparison.csv")
for name in models:
    rows = predictions.loc[predictions["model"].eq(name)]
    predicted = rows.pivot(index="row_id", columns="scenario", values="predicted")[scenarios]
    actual = rows.pivot(index="row_id", columns="scenario", values="actual")[scenarios]
    np.testing.assert_array_equal(predicted.index, np.sort(holdout_rows))
    assert predicted.notna().all().all() and actual.notna().all().all()
    for scenario in scenarios:
        np.testing.assert_array_equal(actual[scenario], y.loc[predicted.index])
    correct = predicted.eq(actual)
    first_semester_correct[name] = correct["first_semester"]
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
    transitions_by_class.append(pd.DataFrame({
        "students": 1, "gained": ~before & after, "lost": before & ~after,
        "stayed_correct": before & after, "stayed_incorrect": ~before & ~after,
    }, index=pd.Index(actual.iloc[:, 0], name="actual")).groupby(level="actual").sum()
        .assign(model=name))

class_transitions = pd.concat(transitions_by_class).reset_index().assign(
    split="test", before_scenario="enrollment_only", after_scenario="first_semester",
)
class_transitions["net"] = class_transitions["gained"] - class_transitions["lost"]
class_transitions.to_csv(results / "student_correctness_transitions.csv", index=False)
display(class_transitions.set_index(["model", "actual"])[["students", "gained", "lost", "net"]])

paired_correct = pd.DataFrame(first_semester_correct)
model_agreement = pd.DataFrame({
    "both_correct": paired_correct.all(axis=1),
    "logistic_regression_only_correct": paired_correct[models[0]] & ~paired_correct[models[1]],
    "random_forest_only_correct": paired_correct[models[1]] & ~paired_correct[models[0]],
    "both_incorrect": ~paired_correct.any(axis=1),
}).groupby(y.loc[paired_correct.index].rename("actual")).sum()
model_agreement.assign(scenario="first_semester", split="test").to_csv(
    results / "first_semester_model_correctness_agreement.csv",
)
display(model_agreement)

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
export_figure(fig, figure_dir, "student_correctness_transitions")
plt.show()

# %% [markdown]
# Logistic Regression gained 168 correct classifications and lost 45. Random
# Forest gained 182 and lost 55. Adding features can move individual students
# across the decision boundary in either direction. The difference between gains and losses
# measures a change in the count of correct classifications. Macro-F1 weights
# each class equally and depends on its precision and recall, so the transition
# counts do not decompose the change in macro-F1.

# %% [markdown]
# ## E. Which classes are hard to predict, and what do their errors look like?
#
# Read the existing class reports to compare precision (how often the predicted
# class is right) and recall (how often students in that actual class are found).
# The confusion matrices in the demo show which classes absorb the errors.

# %%
reports = pd.concat([
    pd.read_csv(results / f"{name.lower().replace(' ', '_')}_classification_reports.csv")
    for name in models
])
test_reports = reports.loc[reports["split"].eq("test") & reports["label"].isin(labels)]
display(test_reports.pivot(index=["model", "scenario"], columns="label",
                           values=["precision", "recall"]).round(3))

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
for (name, scenario), ax in zip(product(models, scenarios), axes.flat):
    scores = test_reports.loc[
        test_reports["model"].eq(name) & test_reports["scenario"].eq(scenario)
    ].set_index("label").loc[labels]
    for metric, offset, color in [("precision", -0.15, "#6a45a0"), ("recall", 0.15, "#007267")]:
        ax.barh(np.arange(len(labels)) + offset, scores[metric], height=0.27, color=color,
                label=metric.capitalize())
    ax.set(title=f"{name} · {scenario_styles[scenario][0]}", xlim=(0, 1),
           yticks=np.arange(len(labels)), yticklabels=labels, ylim=(2.5, -0.5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.grid(True, color="0.9")
    ax.set_axisbelow(True)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
fig.suptitle("Enrolled has the lowest held-out recall in all four configurations")
export_figure(fig, figure_dir, "held_out_class_performance")
plt.show()

# %% [markdown]
# Compare distributions among actual Enrolled students in the training split
# by first-semester out-of-fold predicted class. Use the highest saved class
# score, breaking ties in pipeline class order as in the demo. The dashed
# curves provide actual Dropout and Graduate reference groups.
# The grade panel conditions on at least one approved unit so grade zero for
# students with zero approvals does not drive the comparison. The approvals panel
# includes every student in each group, including those with zero approvals.

# %%
approved = "Curricular units 1st sem (approved)"
grade = "Curricular units 1st sem (grade)"
assert frame[grade].eq(0).equals(frame[approved].eq(0))
validation = pd.read_csv(results / "validation_oof_probabilities.csv")
for name in models:
    for scenario in scenarios:
        rows = validation.loc[validation["model"].eq(name) & validation["scenario"].eq(scenario)]
        np.testing.assert_array_equal(np.sort(rows["row_id"]), np.sort(train_rows))
        np.testing.assert_array_equal(rows["actual"], y.loc[rows["row_id"]])
first_semester = validation.loc[validation["scenario"].eq("first_semester")].join(
    frame[[approved, grade]], on="row_id",
)
first_semester["predicted"] = first_semester[[f"p_{label}" for label in labels]].idxmax(axis=1).str.removeprefix("p_")
fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), sharex="col", sharey=True, layout="constrained")
profiles = []
profile_curves = []
for (ax_units, ax_grade), name in zip(axes, models):
    rows = first_semester.loc[first_semester["model"].eq(name)]
    enrolled = rows.loc[rows["actual"].eq("Enrolled")]
    groups = [
        (f"Actual {label}", rows.loc[rows["actual"].eq(label)], "0.35", style)
        for label, style in [("Dropout", "--"), ("Graduate", ":")]
    ] + [
        (f"Enrolled → {label}", enrolled.loc[enrolled["predicted"].eq(label)], colors[label], "-")
        for label in labels
    ]
    for group, students, color, style in groups:
        with_approvals = students.loc[students[approved].gt(0), grade]
        ax_units.ecdf(students[approved], color=color, linestyle=style, label=group)
        ax_grade.ecdf(with_approvals, color=color, linestyle=style)
        profiles.append({
            "model": name, "group": group, "students": len(students),
            "zero_approvals": students[approved].eq(0).sum(),
            "median_approved_units": students[approved].median(),
            "median_grade_with_approvals": with_approvals.median(),
        })
        for values in (students[approved], with_approvals):
            counts = values.value_counts().sort_index()
            profile_curves.append(pd.DataFrame({
                "value": counts.index, "count": counts.to_numpy(),
                "cumulative_share": (counts.cumsum() / len(values)).to_numpy(),
                "feature": values.name, "subset": "positive_approvals" if values.name == grade else "all",
                "model": name, "group": group,
            }))
    ax_units.set_ylabel(f"{name}\nCumulative share")
    ax_units.yaxis.set_major_formatter(PercentFormatter(1))
axes[0, 0].set_title("Approved first-semester units")
axes[0, 1].set_title("Grade among students with approvals")
axes[1, 0].set_xlabel("Units")
axes[1, 1].set_xlabel("Grade")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
           ncols=3, frameon=False, fontsize=10)
fig.suptitle("First-semester progress overlaps across recorded outcomes · Training OOF")
export_figure(fig, figure_dir, "enrolled_error_distributions")
plt.show()
profile_context = {"scenario": "first_semester", "split": "training_oof"}
profile_table = pd.DataFrame(profiles).assign(**profile_context)
profile_table.to_csv(results / "enrolled_error_profiles.csv", index=False)
pd.concat(profile_curves, ignore_index=True).assign(**profile_context).to_csv(
    results / "enrolled_error_profile_ecdf.csv", index=False,
)
display(profile_table.set_index(["model", "group"]).drop(columns=list(profile_context)).round(2))

# %% [markdown]
# First-semester Enrolled recall remains below 24% on the holdout. In the
# separate OOF analysis, the approval counts shift across prediction groups,
# while grades overlap even among students with approvals. These groups describe
# errors made by models that use both inputs. They cannot establish why a
# student was misclassified.
#
# ## F. How do training fit, validation and holdout performance compare?
#
# These figures read the saved holdout comparison and five-fold training-only
# search results. The annotations use the unrounded scores.

# %%
display(comparisons.pivot(index=["model", "scenario"], columns="split",
                          values=["accuracy", "macro_f1"]).round(3))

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
export_figure(fig, figure_dir, "held_out_model_comparison")
plt.show()

heldout_accuracy = comparisons.loc[comparisons["split"].eq("test")].pivot(
    index="model", columns="scenario", values="accuracy"
).loc[models, scenarios]
accuracy_gain = heldout_accuracy.diff(axis=1).iloc[:, 1]

fig, ax = plt.subplots(figsize=(9.5, 3.9), layout="constrained")
for offset, (scenario, (label, color)) in zip([-0.16, 0.16], scenario_styles.items()):
    values = heldout_accuracy[scenario]
    bars = ax.barh(positions + offset, values, height=0.28, color=color, label=label)
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=5, fontsize=11)
for position, gain in zip(positions, accuracy_gain):
    ax.text(0.91, position, f"+{100 * gain:.1f} pp", ha="center", va="center",
            color="#007267", fontweight="bold")
ax.set(xlabel="Share of 885 held-out students classified correctly",
       xlim=(0, 1), ylim=(1.42, -0.42), yticks=positions, yticklabels=models,
       xticks=np.linspace(0, 1, 6))
ax.xaxis.set_major_formatter(PercentFormatter(1))
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
ax.set_title("First-semester inputs raise accuracy by about 14 percentage points", pad=12)
export_figure(fig, figure_dir, "held_out_accuracy_comparison")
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
export_figure(fig, figure_dir, "complexity_and_generalization")
plt.show()

# %% [markdown]
# Accuracy rises by 13.9 and 14.4 percentage points with first-semester inputs.
# Logistic Regression leads by only 1.5 and 1.0 points at the two moments on this
# holdout, despite the forests fitting every training label correctly. Macro-F1
# gives each class equal weight and shows a similar improvement with the new
# features. One holdout provides a descriptive comparison of these configurations.
#
# The depth plot shows stronger training fit with a larger generalization gap,
# a sign of overfitting. Mean validation macro-F1 still increases slightly from
# depth 10 to unlimited. A smaller gap alone gives no evidence that limiting
# depth improves predictions on unseen students.
#
# ## G. How does accuracy change as the amount of training data grows?
#
# The committed CSV records refits of the four saved pipelines using the same
# five validation folds and the same nested, approximately class-stratified fit
# subsets within each fold. Validation students stayed fixed as the fit subset
# grew. Each clone fitted its own preprocessing on its current subset.
# Enable refitting below only to rebuild the underlying fold scores.

# %%
refit_learning_curves = False
learning_csv = results / "learning_curve_accuracy.csv"
training_sizes = [350, 700, 1400, 2100, 2800]


def learning_fold(fold, fit_positions, val_positions, pipelines):
    records = []
    fit_ids = train_rows[fit_positions]
    val_ids = train_rows[val_positions]
    for size in reversed(training_sizes):
        fit_ids, _ = train_test_split(
            fit_ids, train_size=size, stratify=y.loc[fit_ids], random_state=SEED + fold,
        )
        assert not np.intersect1d(fit_ids, val_ids).size
        for (name, scenario), saved_pipeline in pipelines.items():
            features = saved_pipeline.feature_names_in_
            pipeline = clone(saved_pipeline).fit(frame.loc[fit_ids, features], y.loc[fit_ids])
            records.append({
                "model": name, "scenario": scenario, "fold": fold, "fit_students": size,
                "training_accuracy": pipeline.score(frame.loc[fit_ids, features], y.loc[fit_ids]),
                "validation_accuracy": pipeline.score(frame.loc[val_ids, features], y.loc[val_ids]),
            })
    return records


if refit_learning_curves:
    pipelines = {
        (name, scenario): joblib.load(
            root / "artifacts" / f"{name.lower().replace(' ', '_')}_{scenario}.joblib"
        )
        for name, scenario in product(models, scenarios)
    }
    with threadpool_limits(limits=1), joblib.Parallel(n_jobs=4, prefer="threads") as parallel:
        fold_records = parallel(
            joblib.delayed(learning_fold)(fold, fit_positions, val_positions, pipelines)
            for fold, (fit_positions, val_positions) in enumerate(cv.split(X_train, y_train), start=1)
        )
    learning_scores = pd.DataFrame(record for records in fold_records for record in records)
    learning_scores = learning_scores.sort_values(["model", "scenario", "fit_students", "fold"])
    learning_scores.to_csv(learning_csv, index=False, float_format="%.8f")

learning_scores = pd.read_csv(learning_csv)
learning_summary = learning_scores.groupby(["model", "scenario", "fit_students"]).agg(
    training_mean=("training_accuracy", "mean"),
    validation_mean=("validation_accuracy", "mean"),
    validation_sd=("validation_accuracy", "std"),
)
display(learning_summary.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True, layout="constrained")
for ax, name in zip(axes, models):
    for scenario, (label, color) in scenario_styles.items():
        scores = learning_summary.loc[name, scenario]
        mean = scores["validation_mean"]
        sd = scores["validation_sd"]
        ax.fill_between(scores.index, mean - sd, mean + sd, color=color, alpha=0.14)
        ax.plot(scores.index, scores["training_mean"], "o--", color=color, alpha=0.65,
                markersize=4, label=f"{label} training")
        ax.plot(scores.index, mean, "s-", color=color, linewidth=2.2, markersize=5,
                label=f"{label} validation")
    ax.set(title=name, xlabel="Training students per fold", xticks=training_sizes,
           xticklabels=[f"{size:,}" for size in training_sizes], ylim=(0.49, 1.025))
axes[0].set_ylabel("Mean accuracy across five folds")
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].text(0.5, 0.88, "Both training curves overlap near 100%",
             transform=axes[1].transAxes, ha="center", color="0.35", fontsize=10)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
           title="Shading shows ±1 validation standard deviation across folds", frameon=False)
fig.suptitle("Training on 350 students with first-semester inputs beats 2,800 at enrollment")
export_figure(fig, figure_dir, "learning_curves")
plt.show()

# %% [markdown]
# With 350 fit students and first-semester inputs, both models validate above
# 67%, ahead of both enrollment-only models with 2,800 fit students. Adding
# more training students narrows the Logistic Regression gap considerably.
# The forest still fits nearly perfectly while its validation accuracy rises
# modestly. The first-semester validation scores are nearly flat over the final
# 700 students. This compares the two feature sets over the tested sizes with
# fixed pipelines. The shaded bands describe the spread of the five validation
# scores. They are neither confidence intervals nor estimates of estimator variance.
#
# ## H. How many eventual dropouts can a support team flag?
#
# The multiclass rule picks the highest class score. A binary support rule
# flags any student whose Dropout score meets a cutoff, even if another class
# has a higher score. A true positive is a flagged eventual dropout and a false
# negative is a missed dropout. A false positive is a flagged Enrolled or
# Graduate student and a true negative is an unflagged member of those classes.
# Precision divides true positives by all flags. Recall divides them by all
# actual dropouts. The false-positive rate is the share of non-dropouts flagged.
# Specificity is the share of non-dropouts left unflagged.
#
# Use the same rounded out-of-fold scores as the demo and its inclusive
# cutoff rule. The 80% recall target uses the highest cutoff that reaches it.
# The 25% capacity target uses the lowest cutoff that stays within the maximum
# whole-student budget. Each rule moves tied scores together. These two targets
# illustrate different support priorities. Their apparent performance is
# measured on the same OOF rows that set the cutoffs.

# %%
recall_goal = 0.80
capacity = len(train_rows) // 4
operating_points = []
auc_scores = []
threshold_curves = []
fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
for name, scenario in product(models, scenarios):
    scores = validation.loc[validation["model"].eq(name) & validation["scenario"].eq(scenario)]
    is_dropout = scores["actual"].eq("Dropout")
    dropout_score = scores["p_Dropout"]
    positives = int(is_dropout.sum())
    negatives = len(is_dropout) - positives
    precision, recall, pr_cutoffs = precision_recall_curve(is_dropout, dropout_score)
    fpr, tpr, cutoffs = roc_curve(is_dropout, dropout_score, drop_intermediate=False)
    flagged_counts = np.rint(tpr * positives + fpr * negatives).astype(int)
    auc = roc_auc_score(is_dropout, dropout_score)
    score_context = {
        "model": name, "scenario": scenario, "split": "training_oof", "positive_class": "Dropout",
        "students": len(scores), "actual_positives": positives,
    }
    auc_scores.append({**score_context, "roc_auc": auc})
    threshold_curves.extend([
        pd.DataFrame({
            "curve": "precision_recall", "threshold": np.r_[pr_cutoffs, np.nan],
            "recall": recall, "precision": precision,
        }).assign(**score_context),
        pd.DataFrame({
            "curve": "roc", "threshold": cutoffs, "recall": tpr, "false_positive_rate": fpr,
        }).assign(**score_context),
    ])

    label, color = scenario_styles[scenario]
    style = "-" if name == "Logistic Regression" else "--"
    short_name = "LR" if name == "Logistic Regression" else "RF"
    ax_pr.step(recall, precision, where="post", color=color, linestyle=style,
               label=f"{short_name} · {label}")
    ax_roc.plot(fpr, tpr, color=color, linestyle=style, label=f"{short_name} · {label} ({auc:.3f})")
    for objective, index, marker in [
        ("At least 80% recall", np.flatnonzero(tpr >= recall_goal)[0], "o"),
        ("At most 25% flagged", np.flatnonzero(flagged_counts <= capacity)[-1], "s"),
    ]:
        cutoff = cutoffs[index]
        flagged = dropout_score.ge(cutoff)
        tp = int((flagged & is_dropout).sum())
        fp = int((flagged & ~is_dropout).sum())
        np.testing.assert_equal(tp + fp, flagged_counts[index])
        flag_precision = tp / (tp + fp) if tp + fp else np.nan
        result = {
            "Model": name, "Inputs": scenario, "Objective": objective, "Cutoff": cutoff,
            "Flagged": tp + fp, "TP": tp, "FP": fp, "FN": positives - tp, "TN": negatives - fp,
            "Precision": flag_precision, "Recall": tp / positives,
            "FPR": fp / negatives, "Specificity": (negatives - fp) / negatives,
        }
        operating_points.append(result)
        ax_pr.plot(result["Recall"], flag_precision, marker, color=color, markeredgecolor="white", ms=8)
        ax_roc.plot(result["FPR"], result["Recall"], marker, color=color, markeredgecolor="white", ms=8)

ax_pr.axhline(positives / len(train_rows), color="0.5", linestyle=":", label="Dropout prevalence")
ax_roc.plot([0, 1], [0, 1], color="0.5", linestyle=":", label="Chance ranking")
ax_pr.set(title="Precision–recall", xlabel="Dropout recall", ylabel="Dropout precision")
ax_roc.set(title="ROC", xlabel="False-positive rate", ylabel="Dropout recall")
for ax, location in [(ax_pr, "lower left"), (ax_roc, "lower right")]:
    ax.set(xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc=location, frameon=False, fontsize=9)
fig.suptitle("Dropout ranking with enrollment and first-semester inputs")
fig.legend(handles=[
    Line2D([], [], marker="o", linestyle="", color="0.35", label="At least 80% recall"),
    Line2D([], [], marker="s", linestyle="", color="0.35", label="At most 25% flagged"),
], loc="outside lower center", ncols=2, frameon=False)
export_figure(fig, figure_dir, "dropout_threshold_tradeoffs")
plt.show()

print(f"{positives:,} actual dropouts among {len(train_rows):,} students. Capacity: {capacity} contacts.")
auc_table = pd.DataFrame(auc_scores)
auc_table.to_csv(results / "dropout_roc_auc.csv", index=False)
pd.concat(threshold_curves, ignore_index=True).to_csv(results / "dropout_threshold_curves.csv", index=False)
display(auc_table.pivot(index="model", columns="scenario", values="roc_auc").round(3))
operating_table = pd.DataFrame(operating_points)
operating_table.rename(columns={
    "Inputs": "scenario", "Cutoff": "threshold", "FPR": "false_positive_rate",
}).rename(columns=str.lower).assign(
    split="training_oof", positive_class="Dropout", students=len(train_rows),
    target_recall=recall_goal, maximum_flagged=capacity,
).to_csv(results / "dropout_operating_points.csv", index=False)
display(operating_table.set_index(["Model", "Inputs", "Objective"]).round(5))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), sharex=True, sharey=True, layout="constrained")
rows = [0, 0.75, 1.9, 2.65]
timing_labels = ["Enrollment", "First semester"] * len(models)
for ax, (objective, points), title in zip(
    axes, operating_table.groupby("Objective", sort=False),
    ["Fewer contacts at about 80% recall", "More dropouts found within 25% capacity"],
):
    tp_bars = ax.barh(rows, points["TP"], height=0.54, color="#007267", label="Eventual dropouts flagged")
    fp_bars = ax.barh(rows, points["FP"], left=points["TP"], height=0.54,
                      color="#5e4b85", label="Other students flagged")
    for bars in (tp_bars, fp_bars):
        ax.bar_label(bars, label_type="center", fmt="{:,.0f}", color="white", fontsize=10)
    ax.set(title=title, xlabel="Students flagged", xlim=(0, 2300), ylim=(3.05, -0.4),
           xticks=[0, 500, 1000, 1500, 2000], xticklabels=["0", "500", "1,000", "1,500", "2,000"])
    ax.xaxis.grid(True, color="0.9")
    ax.set_axisbelow(True)
axes[0].set_yticks(rows, [f"{name} · {timing}" for name, timing in
                         zip(np.repeat(models, len(scenarios)), timing_labels)], fontsize=10)
axes[1].axvline(capacity, color="0.25", linestyle="--", linewidth=1.2)
axes[1].text(capacity + 65, 1.32, f"{capacity:,} contact limit",
             color="0.25", va="center", fontsize=10)
fig.suptitle("First-semester scores improve both hypothetical outreach scenarios")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
           title=f"Illustrative out-of-fold results for {len(train_rows):,} students. "
                 "Cutoffs were chosen and evaluated on these same scores.",
           frameon=False, fontsize=11)
export_figure(fig, figure_dir, "dropout_support_scenarios")
plt.show()

# %% [markdown]
# ROC-AUC summarizes how well each model ranks eventual dropouts ahead of other
# students. The bar chart shows the workload and yield at two particular
# cutoffs. At similar recall near 80%, first-semester scores flag 55% fewer
# non-dropouts for Logistic Regression and 60% fewer for Random Forest. Under
# the contact ceiling they flag 171 more
# eventual dropouts for Logistic Regression and 209 more for Random Forest.
# The rounded forest scores leave 21 and 15 slots unused because accepting
# the next tied group would exceed the cap. The data cannot tell us whether
# students would still be reachable at semester end or whether outreach
# would change their outcomes.
