# %% [markdown]
# # Random Forest: complexity, ensembles, and information
#
# ## 1. Experimental setup and methodology
#
# Both scenarios use the same frozen split of 3,539 training and 885 held-out students.
# The enrollment scenario uses information available at enrollment. The first-semester
# scenario adds six academic measurements.
#
# The pipeline fills missing categorical values with the most frequent category and
# one-hot encodes them because integer codes need not represent a meaningful order.
# It fills missing numeric values with the median and skips standardization. Trees
# split on feature thresholds, and standardization preserves the ordering of values
# and thus the possible partitions.
#
# The pipeline fits preprocessing separately inside each of five shuffled stratified folds
# (seed 42). The search fixes 100 trees and crosses depth (5, 10, unlimited),
# minimum leaf size (1, 5), and the candidate features per split (square root of the
# transformed feature count or half). Each scenario selects the highest mean
# validation macro-F1, which gives each outcome class equal weight. The selected
# pipeline is refitted on all training rows and scored on the frozen holdout.
# Selection CV scores may be optimistic because they guided selection.
#
# This notebook reads the saved principal results and reruns only the two supplementary
# single-tree CV experiments.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

root = Path.cwd()
if not (root / "results").is_dir():
    root = root.parent
sys.path.insert(0, str(root / "src"))

from student_success.data import get_features_and_target, load_dataset
from student_success.features import get_feature_columns
from student_success.random_forest import build_pipeline
from student_success.split import SEED, load_split_indices
from student_success.visualization import export_figure

results = root / "results"
figure_dir = root / "figures/random_forest/visual_experiments"
scenarios = {"enrollment_only": "Enrollment", "first_semester": "First semester"}
searches = {
    scenario: pd.read_csv(results / f"random_forest_search_{scenario}.csv").rename(
        columns=lambda name: name.removeprefix("param_classifier__")
    )
    for scenario in scenarios
}
for grid in searches.values():
    grid["Depth"] = grid["max_depth"].map({5: "5", 10: "10"}).fillna("Unlimited")

selected = pd.DataFrame([
    grid.loc[grid["rank_test_score"].idxmin(), [
        "Depth", "min_samples_leaf", "max_features", "mean_test_score"
    ]]
    for grid in searches.values()
], index=pd.Index(scenarios.values(), name="Scenario"))
selected.columns = ["Depth", "Minimum leaf size", "Candidate features", "Validation macro-F1"]
display(selected.round(3))

# %% [markdown]
# ## 2. How do depth, minimum leaf size and feature sampling affect generalization?
#
# Deeper trees can make more specific partitions of the training observations.
# With half the features available per split, removing the depth limit after depth 10
# eliminates the remaining training classification errors, yet adds only about 0.004
# mean validation macro-F1. The growing gap shows that training fit improved much
# faster than generalization. That is a sign of overfitting even though absolute
# validation performance did not fall. Unlimited depth wins in just three of five
# folds, so the small mean advantage does not establish meaningful superiority.
# Averaging can reduce variance in theory. This experiment varies depth within
# forests and cannot isolate the effect of averaging.

# %%
depth_order = ["5", "10", "Unlimited"]
search = searches["first_semester"]
leaf_one = search.loc[search["min_samples_leaf"].eq(1)]
half = leaf_one.loc[leaf_one["max_features"].eq("0.5")].set_index("Depth").loc[depth_order]
depth_scores = half[["mean_train_score", "mean_test_score"]].rename(columns={
    "mean_train_score": "Training macro-F1", "mean_test_score": "Validation macro-F1"
})
display(depth_scores.assign(
    Gap=depth_scores["Training macro-F1"] - depth_scores["Validation macro-F1"]
).round(3))
fold_columns = [f"split{fold}_test_score" for fold in range(5)]
wins = (half.loc["Unlimited", fold_columns] > half.loc["10", fold_columns]).sum()
print(f"Unlimited depth wins {wins} of {len(fold_columns)} validation folds against depth 10.")

fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
for label in depth_scores:
    ax.plot(depth_scores.index, depth_scores[label], marker="o", label=label)
ax.set(xlabel="Maximum depth", ylabel="Macro-F1", title="First semester · Minimum leaf size 1")
ax.legend()
plt.show()

# %%
leaf_rows = pd.concat(searches, names=["Scenario"]).reset_index(level="Scenario")
leaf_rows = leaf_rows.loc[leaf_rows["Depth"].eq("Unlimited") & leaf_rows["max_features"].eq("0.5")]
leaf_scores = leaf_rows.set_index(["Scenario", "min_samples_leaf"])[
    ["mean_train_score", "mean_test_score"]
].rename(columns={
    "mean_train_score": "Training macro-F1", "mean_test_score": "Validation macro-F1"
})
display(leaf_scores.assign(
    Gap=leaf_scores["Training macro-F1"] - leaf_scores["Validation macro-F1"]
).round(3))

# %% [markdown]
# Requiring five observations per leaf blocks terminal partitions supported by only
# a few training observations. It narrows the gap in both scenarios mainly by
# reducing training fit. Mean validation macro-F1 also falls, by 0.015 for enrollment
# and 0.005 for first semester. Depth 10 gives up just 0.004 validation macro-F1
# with first-semester inputs, a small return for allowing deeper trees. That gain
# was enough for the project’s specified selection rule. These folds provide
# little evidence that either restriction improves validation in the selected setting.

# %%
feature_scores = leaf_one.pivot(index="Depth", columns="max_features", values="mean_test_score")
feature_scores = feature_scores.loc[depth_order, ["sqrt", "0.5"]]
display(feature_scores.rename(columns={
    "sqrt": "Validation F1 (sqrt)", "0.5": "Validation F1 (half)"
}).assign(**{"Half minus sqrt": feature_scores["0.5"] - feature_scores["sqrt"]}).round(3))

# %% [markdown]
# Sampling fewer candidate features can reduce correlation between trees, but it can
# also weaken each tree. Here, making more features available improves validation
# macro-F1 by roughly 0.09 at depths 5 and 10 and by about 0.03 without a depth limit.
# One-hot encoding expands the input space, while just six transformed columns
# describe first-semester academics. [Person A's EDA](01_person_a_eda.ipynb) shows
# that approved units and grades differ across outcomes. With fewer candidates,
# a shallow tree may miss informative academic splits. A deeper tree has more
# chances to encounter them along a decision path. This is a plausible explanation
# for the interaction. The search did not measure which features were available at
# each split or how often trees used them.

# %% [markdown]
# ## 3. Under what conditions does ensemble learning help?
#
# The original matched experiment used depth 10, minimum leaf size 5 and square-root
# feature sampling. With first-semester inputs, its tree and forest scored 0.518 and
# 0.510 on validation. To see whether more flexible trees change that comparison,
# we use two depths with minimum leaf size 1 and half the candidate features. The
# single trees use the frozen training rows, the original preprocessing and the same
# five folds and scorer as the saved forest grid.

# %%
train_rows, _ = load_split_indices(root / "data" / "processed" / "split_indices.npz")
X, y = get_features_and_target(load_dataset(), get_feature_columns("first_semester"))
X_train, y_train = X.iloc[train_rows], y.iloc[train_rows]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
ensemble_rows = []
for max_depth, label in [(10, "10"), (None, "Unlimited")]:
    tree = DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=1, max_features=0.5, random_state=SEED
    )
    scores = cross_validate(
        build_pipeline(X_train, tree), X_train, y_train,
        cv=cv, scoring="f1_macro", return_train_score=True,
    )
    for fold in range(cv.get_n_splits()):
        for model, train_score, validation_score in [
            ("Decision Tree", scores["train_score"][fold], scores["test_score"][fold]),
            ("Random Forest", half.loc[label, f"split{fold}_train_score"],
             half.loc[label, f"split{fold}_test_score"]),
        ]:
            ensemble_rows.append({
                "model": model, "max_depth": label.lower(), "fold": fold + 1,
                "training_macro_f1": train_score, "validation_macro_f1": validation_score,
            })

ensemble_folds = pd.DataFrame(ensemble_rows).assign(
    scenario="first_semester", split="training_cv_validation",
    min_samples_leaf=1, max_features=0.5, seed=SEED,
)
ensemble_folds.to_csv(results / "tree_vs_forest_flexible_cv.csv", index=False)
ensemble_scores = ensemble_folds.groupby(["max_depth", "model"])[
    ["training_macro_f1", "validation_macro_f1"]
].mean()
display(ensemble_scores.round(3))

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
for ax, phase in zip(axes, ("training", "validation")):
    metric = f"{phase}_macro_f1"
    for model, color in [("Decision Tree", "#6a45a0"), ("Random Forest", "#007267")]:
        values = ensemble_scores.xs(model, level="model")[metric].loc[["10", "unlimited"]]
        ax.plot(["10", "Unlimited"], values, marker="o", color=color, label=model)
    ax.set(title=phase.capitalize(), xlabel="Maximum depth", ylim=(0.50, 1.03))
    ax.yaxis.grid(True, color="0.9")
axes[0].set_ylabel("Mean macro-F1 across five folds")
axes[1].legend(frameon=False)
fig.suptitle("Averaging trees improves validation scores in the flexible comparison")
export_figure(fig, figure_dir, "tree_vs_forest")
plt.show()

# %% [markdown]
# The forest leads by about 0.058 validation macro-F1 at depth 10 and 0.069
# without a depth limit. Removing the limit lifts the single tree's training score
# to 1.000 while validation falls slightly. The unlimited forest fits the training
# folds perfectly too, yet validates better than the unlimited single tree.
#
# Depth and leaf-size limits restrict what each tree can fit. A forest instead combines
# diverse trees, which can reduce sensitivity to the training sample when their errors
# are imperfectly correlated. Scikit-learn averages tree-level class probabilities
# before choosing a class. The forest also fits each tree on a bootstrap sample,
# so these comparisons do not isolate the effect of averaging. Fold scores measure
# performance on different validation subsets and do not directly estimate estimator
# variance. The results describe these matched settings and leave the principal
# selected models unchanged.

# %% [markdown]
# ## 4. How much does additional information contribute compared with model choice?

# %%
comparison = pd.read_csv(results / "model_comparison.csv")
holdout = comparison.loc[comparison["split"].eq("test")].pivot(
    index="model", columns="scenario", values="macro_f1"
)
holdout = holdout.loc[["Logistic Regression", "Random Forest"], list(scenarios)]
holdout.columns = ["Enrollment F1", "First-semester F1"]
holdout["Information gain"] = holdout["First-semester F1"] - holdout["Enrollment F1"]
display(holdout.round(3))

# %% [markdown]
# Switching to first-semester information raises held-out macro-F1 by about
# 0.15 for either model. Switching from Logistic Regression to Random Forest
# changes it by less than 0.01 in either scenario. Both selected forests have
# the same settings, yet the extra features change the available splits and the
# transformed input dimension. Both forests achieve perfect training macro-F1
# after refitting, while Logistic Regression scores slightly higher on the holdout.
# Greater expressiveness can improve training fit without improving generalization.
# The forest's advantage over an unrestricted single tree in training-only CV shows
# how an ensemble can address a weakness of individual trees. The held-out comparison
# shows that this advantage need not carry over to comparisons with other model families.
# One possible explanation for the close results is that many students can already
# be separated using additive effects of the available features. These comparisons
# do not test that explanation or establish a general ranking of model families.
#
# **Where the models disagree.** Dropout precision is the share of predicted Dropout
# students who actually belong to that class. Dropout recall is the share of actual
# Dropout students the model correctly identifies. Logistic Regression scores higher
# on both for the first-semester holdout, despite the models' similar macro-F1.
# Aligning predictions by student also shows which errors differ.

# %%
dropout_metrics = comparison.loc[
    comparison["scenario"].eq("first_semester") & comparison["split"].eq("test")
].set_index("model").loc[holdout.index, ["dropout_precision", "dropout_recall"]]
display(dropout_metrics.rename(columns={
    "dropout_precision": "Dropout precision", "dropout_recall": "Dropout recall"
}).round(3))

predictions = pd.read_csv(results / "held_out_predictions.csv")
first_semester = predictions.loc[predictions["scenario"].eq("first_semester")]
paired = first_semester.pivot(index=["row_id", "actual"], columns="model", values="predicted")
actual = paired.index.get_level_values("actual")
correct = paired.eq(actual, axis=0)
labels = ["Dropout", "Enrolled"]
by_label = correct.groupby(level="actual").sum().loc[labels]
by_label.insert(0, "Students", correct.groupby(level="actual").size().loc[labels])
display(by_label.rename_axis("Actual outcome").rename_axis(None, axis=1))
for model in holdout.index:
    other = correct.columns.drop(model)[0]
    print(f"Only {model} is correct for {(correct[model] & ~correct[other]).sum()} students.")

# %% [markdown]
# ## 5. Conclusion
#
# First-semester information made a much larger difference on the held-out students
# than switching model families. The training-only experiments show where flexibility
# helped and where it mainly improved training fit. More candidate features helped
# shallow forests most, and forests gained more over a single tree in the flexible
# settings than in the original restrictive comparison. The similar held-out scores
# still conceal differences in which students each model identifies correctly.
