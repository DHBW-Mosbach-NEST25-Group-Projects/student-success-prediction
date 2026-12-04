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
# # What do the models rely on, and can weighting help identify Enrolled students?
#
# Both experiments use the original five shuffled stratified folds within the
# frozen training split. Each fit clones a principal pipeline and fits its
# preprocessing and classifier on the fold's training students. Validation
# students serve only for measurement. This notebook reads committed CSVs and
# figures. Run `python src/compare_feature_reliance_and_weighting.py` from the
# project root to regenerate them.

# %%
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

root = Path.cwd()
if not (root / "results").is_dir():
    root = root.parent
results = root / "results"
figures = root / "figures" / "training_experiments"

# %% [markdown]
# ## Which raw inputs does each Random Forest rely on?
#
# Score the validation fold before and after shuffling a raw input ten times.
# The decrease in macro-F1 measures reliance on its contribution to the fitted
# model's predictions. A raw categorical feature is shuffled before encoding,
# so all its encoded indicators remain consistent. Grouped shuffles use the
# same row order for every member, preserving their relationships within the
# block. First average the repetitions within a fold, then summarize the five
# fold means. Compare shared enrollment inputs on the same validation students
# across prediction moments.

# %%
importance = pd.read_csv(results / "permutation_importance_summary.csv")
top = (
    importance.loc[importance["target_type"].eq("feature")]
    .sort_values("mean_importance", ascending=False)
    .groupby("scenario", sort=False).head(6)
)
display(top[["scenario", "target", "mean_importance", "sd_across_fold_means"]].round(3))
groups = importance.loc[importance["target_type"].eq("group")]
display(groups[["scenario", "target", "mean_importance", "sd_across_fold_means"]].round(3))
display(Image(filename=str(figures / "permutation_importance.png")))

# %% [markdown]
# At enrollment, age (.045), course (.035) and gender (.019) have the
# largest individual mean losses. After semester one, shuffling approved
# units costs .202 macro-F1 and jointly shuffling approval count and grade
# costs .257, close to .262 for all academic inputs. The enrollment block's
# loss falls from .134 to .056. The paired academic shuffle also costs
# more than the sum of the two individual losses (.220).
#
# The EDA describes associations between measured inputs and recorded outcomes.
# The feature-subset experiment retrains with different inputs to measure their
# incremental value. The path experiment counts where trees choose academic
# features. Permutation asks how much an already-fitted model's score depends on
# those inputs. Correlated inputs can substitute for each other, and shuffling
# can generate implausible combinations across the shuffled and untouched
# columns. Group and individual scores need not add up. Comparing the two
# fitted forests describes scenario-dependent reliance. Establishing causal
# effects would require a separate design.

# %% [markdown]
# ## How does balanced class weighting change Enrolled errors?
#
# Refit each original configuration with the sole change
# `class_weight="balanced"`. Each classifier works out inverse-frequency
# weights from that fold's fit labels. Both variants keep the highest-score
# multiclass decision rule and all other settings. Compare balanced minus
# unweighted on each validation fold before averaging the differences.

# %%
weights = pd.read_csv(results / "class_weighting_summary.csv")
display(weights.loc[
    weights["label"].isin(["Enrolled", "overall"]),
    ["model", "scenario", "label", "metric", "unweighted_mean", "balanced_mean",
     "mean_paired_delta", "folds_with_increase"],
].round(3))
display(Image(filename=str(figures / "class_weighting_tradeoffs.png")))

# %%
counts = pd.read_csv(results / "class_weighting_confusion_matrices.csv")
pairs = counts.groupby(["model", "scenario", "actual", "predicted", "class_weight"])["count"].sum()
pairs = pairs.unstack("class_weight")
pairs["balanced_minus_unweighted"] = pairs["balanced"] - pairs["unweighted"]
display(pairs.loc[:, "balanced_minus_unweighted"].unstack("predicted"))

# %% [markdown]
# Logistic Regression gains 30.2 and 25.5 percentage points of Enrolled
# recall on these folds. It predicts Enrolled far more often, at lower
# precision and overall accuracy. The higher Enrolled F1 still raises
# macro-F1 despite weaker Dropout and Graduate F1. Enrolled ROC-AUC drops
# by about .006 at both moments. The forest gains 1.6 and 0.5 percentage
# points of recall. Its first-semester Enrolled ROC-AUC rises from .739
# to .750 and improves in all five folds.
#
# Logistic Regression optimizes a global weighted loss, so the weights can
# move its class boundaries throughout the feature space. Random Forest
# uses weights in split impurity and leaf class proportions. Deep trees
# can form nearly pure leaves. For a pure leaf with fixed membership,
# class proportions stay the same under reweighting, although different
# weights can change which splits are learned. This could contribute to
# the forest's smaller response. Leaf purity and split changes were
# outside the scope of this comparison.
#
# Enrolled one-vs-rest ROC-AUC checks ranking over the full range of cutoffs
# within each fold, while precision and recall describe the current decision
# rule. The separate Dropout threshold experiment changes the decision rule
# applied to existing scores. Weighting changes how the scores are learned.
#
# Balanced Logistic Regression has the highest first-semester mean CV
# macro-F1 (.635). It is a credible alternative under the existing selection
# metric, which gives each class equal weight. The forests have the highest
# rounded accuracy (71.8% versus 68.2% for balanced Logistic Regression),
# which counts correct predictions per student. Practical value depends on
# the cost of each kind of error, including the additional false Enrolled
# predictions. This exploratory comparison reuses the forest's tuning folds
# and retains the principal configurations for their original evaluation.
# A new choice needs independent evaluation, such as nested CV of the full
# selection procedure or a fresh cohort held aside until the model is locked.
