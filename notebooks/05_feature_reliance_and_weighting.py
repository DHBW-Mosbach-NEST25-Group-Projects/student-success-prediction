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
# weights from that fold's fit labels. Logistic Regression weights
# each observation's contribution to its loss. Random Forest uses the weights
# in split impurity and the class proportions at leaves. Both variants keep
# the highest-score multiclass decision rule. Compare balanced minus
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
# macro-F1 despite weaker Dropout and Graduate F1. Enrolled ranking dips
# slightly. The forest's first-semester Enrolled ROC-AUC rises in all five
# folds, while the mean recall increase is only 0.5 percentage points.
#
# Enrolled one-vs-rest ROC-AUC checks ranking over the full range of cutoffs
# within each fold, while precision and recall describe the current decision
# rule. The separate Dropout threshold experiment changes the decision rule
# applied to existing scores. Weighting changes how the scores are learned.
# These five paired folds describe an exploratory comparison within one dataset.
