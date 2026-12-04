"""Training-only permutation importance and paired class-weight comparisons."""

import argparse
from itertools import product

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from student_success import CLASS_LABELS
from student_success.data import get_features_and_target, load_dataset
from student_success.evaluation import evaluate_classifier
from student_success.features import get_feature_columns
from student_success.random_forest import ROOT, SCENARIOS
from student_success.split import SEED, load_split_indices
from student_success.visualization import export_figure

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "training_experiments"
MODELS = ("Logistic Regression", "Random Forest")
SPLIT = "training_cv_validation"
REPEATS = 10
SCENARIO_LABELS = {"enrollment_only": "Enrollment", "first_semester": "First semester"}


def permutation_scores(model, X_val, y_val, context, baseline):
    enrollment = get_feature_columns("enrollment_only")
    academic = [column for column in X_val if column not in enrollment]
    groups = {"Enrollment inputs": enrollment}
    if academic:
        groups.update({
            "All first-semester inputs": academic,
            "Approved units and grade": [
                "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
            ],
        })
    # Reuse each row permutation across inputs and scenarios on this fold.
    rng = np.random.default_rng([SEED, context["fold"]])
    orders = [rng.permutation(len(X_val)) for _ in range(REPEATS)]
    targets = [
        ("feature", column, [column]) for column in X_val
    ] + [
        ("group", name, columns) for name, columns in groups.items()
    ]
    for kind, name, columns in targets:
        shuffled = X_val.copy()
        for repeat, order in enumerate(orders, start=1):
            # Assign by position. All columns in a group travel together.
            shuffled[columns] = X_val[columns].iloc[order].set_axis(X_val.index)
            score = f1_score(y_val, model.predict(shuffled), average="macro")
            yield {
                **context, "metric": "macro_f1", "target_type": kind, "target": name,
                "columns": " | ".join(columns), "repeat": repeat,
                "baseline_score": baseline, "permuted_score": score, "importance": baseline - score,
            }


def fit_experiments():
    frame = load_dataset()
    train, _ = load_split_indices(ROOT / "data/processed/split_indices.npz", frame=frame)
    frame = frame.iloc[train]
    _, y = get_features_and_target(frame, get_feature_columns("enrollment_only"))
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(frame, y))
    importance_rows, metric_rows, confusion_rows = [], [], []
    with threadpool_limits(limits=1):
        for name, scenario in product(MODELS, SCENARIOS):
            X, _ = get_features_and_target(frame, get_feature_columns(scenario))
            artifact = ROOT / "artifacts" / f"{name.lower().replace(' ', '_')}_{scenario}.joblib"
            saved = joblib.load(artifact)
            if list(X) != list(saved.feature_names_in_):
                raise ValueError(f"{artifact.name} has different inputs from the approved scenario")
            template = clone(saved)
            if template.get_params()["classifier__class_weight"] is not None:
                raise ValueError(f"{artifact.name} must be an unweighted principal pipeline")
            for fold, (fit, val) in enumerate(folds, start=1):
                X_val, y_val = X.iloc[val], y.iloc[val]
                context = {
                    "model": name, "scenario": scenario, "split": SPLIT,
                    "fold": fold, "seed": SEED, "validation_students": len(y_val),
                }
                for weight in (None, "balanced"):
                    pipeline = clone(template).set_params(classifier__class_weight=weight)
                    pipeline.fit(X.iloc[fit], y.iloc[fit])
                    record, report, matrix = evaluate_classifier(
                        pipeline, X_val, y_val, SPLIT, scenario, owner="Exploratory", model_name=name,
                    )
                    weight_context = {**context, "class_weight": weight or "unweighted"}
                    confusion_rows.append(matrix[["actual", "predicted", "count"]].assign(**weight_context))
                    predicted_counts = matrix.groupby("predicted")["count"].sum()
                    metrics = [
                        ("overall", "accuracy", record["accuracy"]),
                        ("overall", "macro_f1", record["macro_f1"]),
                    ]
                    report = report.set_index("label")
                    for label in CLASS_LABELS:
                        scores = report.loc[label]
                        metrics.extend([
                            (label, "precision", scores["precision"]),
                            (label, "recall", scores["recall"]),
                            (label, "f1", scores["f1-score"]),
                            (label, "predicted_share", predicted_counts[label] / len(y_val)),
                        ])
                    enrolled_index = list(pipeline.classes_).index("Enrolled")
                    metrics.append(("Enrolled", "roc_auc_ovr", roc_auc_score(
                        y_val.eq("Enrolled"), pipeline.predict_proba(X_val)[:, enrolled_index],
                    )))
                    metric_rows.extend(
                        {**weight_context, "label": label, "metric": metric, "score": score}
                        for label, metric, score in metrics
                    )
                    if name == "Random Forest" and weight is None:
                        importance_rows.extend(permutation_scores(
                            pipeline, X_val, y_val, context, record["macro_f1"],
                        ))
            print(f"Finished {name}, {scenario}", flush=True)

    importance = pd.DataFrame(importance_rows)
    importance.to_csv(RESULTS / "permutation_importance_cv.csv", index=False)
    keys = ["model", "scenario", "split", "metric", "target_type", "target", "columns"]
    fold_means = importance.groupby(keys + ["fold"], sort=False)["importance"].mean()
    fold_means.groupby(level=keys, sort=False).agg(
        mean_importance="mean", sd_across_fold_means="std", folds="size",
    ).assign(repeats_per_fold=REPEATS).reset_index().to_csv(
        RESULTS / "permutation_importance_summary.csv", index=False,
    )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS / "class_weighting_cv.csv", index=False)
    pd.concat(confusion_rows, ignore_index=True).to_csv(
        RESULTS / "class_weighting_confusion_matrices.csv", index=False,
    )
    keys = ["model", "scenario", "split", "label", "metric"]
    pairs = metrics.pivot(index=keys + ["fold"], columns="class_weight", values="score")
    pairs["delta"] = pairs["balanced"] - pairs["unweighted"]
    pairs.groupby(level=keys, sort=False).agg(
        unweighted_mean=("unweighted", "mean"), balanced_mean=("balanced", "mean"),
        mean_paired_delta=("delta", "mean"), sd_paired_delta=("delta", "std"),
        folds_with_increase=("delta", lambda scores: scores.gt(0).sum()), folds=("delta", "size"),
    ).reset_index().to_csv(RESULTS / "class_weighting_summary.csv", index=False)


def plot_importance():
    summary = pd.read_csv(RESULTS / "permutation_importance_summary.csv")
    features = summary.loc[summary["target_type"].eq("feature")]
    enrollment = features.loc[features["scenario"].eq("enrollment_only")]
    shared = enrollment.nlargest(8, "mean_importance")["target"].tolist()
    academic = features.loc[~features["target"].isin(enrollment["target"])].nlargest(
        6, "mean_importance"
    )["target"].tolist()
    academic_labels = dict(zip(
        ["approved", "enrolled", "grade", "evaluations", "without evaluations", "credited"],
        ["Approved units", "Enrolled units", "Grade", "Evaluations",
         "Units without evaluations", "Credited units"],
    ))
    labels = {
        f"Curricular units 1st sem ({field})": label for field, label in academic_labels.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharex=True,
                            layout="constrained")
    panels = [
        (shared + ["Enrollment inputs"], "Enrollment inputs across prediction moments"),
        (academic + ["Approved units and grade", "All first-semester inputs"],
         "First-semester inputs and groups"),
    ]
    for ax, (targets, title) in zip(axes, panels):
        for offset, (scenario, color) in zip((-0.15, 0.15), zip(SCENARIOS, ("#6a45a0", "#007267"))):
            values = summary.loc[summary["scenario"].eq(scenario)].set_index("target").reindex(targets)
            plotted = values["mean_importance"].notna()
            if plotted.any():
                ax.errorbar(values.loc[plotted, "mean_importance"], np.flatnonzero(plotted) + offset,
                            xerr=values.loc[plotted, "sd_across_fold_means"], fmt="o", capsize=3,
                            color=color, label=SCENARIO_LABELS[scenario])
        ax.set(yticks=np.arange(len(targets)),
               yticklabels=[labels.get(target, target) for target in targets],
               ylim=(len(targets) - 0.55, -0.55), title=title, xlabel="Validation macro-F1 loss")
        ax.axvline(0, color="0.5", linewidth=1)
        ax.xaxis.grid(True, color="0.9")
    fig.suptitle("Random Forest permutation importance")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               title="Mean ± one SD across five fold means · 10 shuffles per fold", frameon=False)
    export_figure(fig, FIGURES, "permutation_importance")
    plt.close(fig)


def plot_weighting():
    summary = pd.read_csv(RESULTS / "class_weighting_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    panels = [
        ("Enrolled precision and recall", [("Enrolled", "precision"), ("Enrolled", "recall")]),
        ("Enrolled prediction frequency and ranking", [("Enrolled", "predicted_share"), ("Enrolled", "roc_auc_ovr")]),
        ("Overall performance", [("overall", "accuracy"), ("overall", "macro_f1")]),
        ("F1 for each recorded outcome", [(label, "f1") for label in CLASS_LABELS]),
    ]
    positions = np.arange(4)
    for ax, (title, measures) in zip(axes.flat, panels):
        for offset, (label, metric), color in zip(
            np.linspace(-0.2, 0.2, len(measures)), measures, ("#007267", "#6a45a0", "#a63d22"),
        ):
            values = summary.loc[summary["label"].eq(label) & summary["metric"].eq(metric)]
            values = values.set_index(["model", "scenario"]).loc[list(product(MODELS, SCENARIOS))]
            legend = label if metric == "f1" else {
                "precision": "Precision", "recall": "Recall", "predicted_share": "Predicted share",
                "roc_auc_ovr": "One-vs-rest ROC-AUC", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
            }[metric]
            ax.errorbar(values["mean_paired_delta"], positions + offset, xerr=values["sd_paired_delta"],
                        fmt="o", capsize=3, color=color, label=legend)
        ax.axvline(0, color="0.5", linewidth=1)
        ax.set(yticks=positions, yticklabels=["LR · Enrollment", "LR · First semester",
                                             "RF · Enrollment", "RF · First semester"],
               title=title, ylim=(3.55, -0.55))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
        ax.xaxis.grid(True, color="0.9")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=len(measures),
                  fontsize=9, frameon=False)
    fig.suptitle("Class weighting changes validation performance unevenly")
    fig.supxlabel("Balanced minus unweighted (percentage points) · Mean ± one SD of five paired folds")
    export_figure(fig, FIGURES, "class_weighting_tradeoffs")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Render figures from the exported summaries.")
    if not parser.parse_args().plot_only:
        fit_experiments()
    plot_importance()
    plot_weighting()
