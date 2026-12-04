# Evaluation protocol and results

Use the [experiment catalog](experiment-catalog.md) to find reusable CSVs,
figures and code by analytical question.

## Principal findings

The project asks how much better we can predict a student's recorded outcome
after the first semester than at enrollment. For the two model families tested,
the later information improves overall accuracy and the ranking of eventual
dropouts. The strength of that improvement depends on which outcome we want to
identify.

- **Additional information.** Held-out accuracy rises from 57.5% to 71.4% for
  Logistic Regression (+13.9 percentage points) and from 56.0% to 70.4% for
  Random Forest (+14.4 points). This measures the gain from adding first-semester
  features on the same 885 students. Macro-F1, which gives each class equal
  weight, also rises by about 0.15. Both comparisons use one internal holdout.
  [Held-out accuracy figure](../figures/random_forest/visual_experiments/held_out_accuracy_comparison.svg)
- **Information versus number of students.** In cross-validation, both
  first-semester models fitted on 350 students reach 67.7–68.4% accuracy.
  Both enrollment-only models fitted on 2,800 reach 57.8–60.0%. The learning
  curves show that adding student records with the same enrollment fields did
  less to improve prediction within these tested sizes and configurations.
  [Learning curves](#learning-curves)
- **Complexity and generalization.** Random Forest classifies every training
  student correctly, yet Logistic Regression scores slightly higher on both
  holdout comparisons. The forest has the capacity to fit the training rows,
  but the train–validation gaps show how much of that fit fails to generalize.
  The small holdout differences leave the relative ranking of the model families
  uncertain. [Generalization results](#generalization-across-the-two-prediction-moments)
- **Practical workload.** At about 80% dropout recall, first-semester inputs
  reduce false positives from 1,135 to 511 for Logistic Regression (55%) and
  from 1,248 to 501 for Random Forest (60%). Better discrimination translates
  into fewer contacts at similar recall. Cutoffs were chosen and assessed on the
  same out-of-fold predictions, so these counts illustrate the trade-off
  retrospectively. [Support scenarios](#dropout-ranking-for-hypothetical-student-support)
- **Limits by outcome.** Even after the first semester, held-out Enrolled recall
  reaches only 20.1% and 23.9%. Overall gains can mask a class the models still
  miss. Early academic profiles overlap across groups, but the error analysis
  cannot determine why individual students were misclassified.
  [Class and error analysis](#what-changed-for-individual-students)

- **Feature reliance and training objective.** The forest relies most on
  first-semester academic progress when it is available. Balanced class
  weighting makes Logistic Regression assign Enrolled more often, with much
  smaller changes in ranking. Balanced Random Forest changes Enrolled recall by at most 1.6 percentage points.
  [Permutation importance](#random-forest-permutation-importance) ·
  [Class weighting](#class-weighting)

## Design

The project predicts the retrospective recorded outcome `Dropout`, `Enrolled` or
`Graduate`, not an individual dropout date. It compares two permitted prediction
moments: **enrollment only** (18 inputs) and **end of first semester** (the same
18 plus six first-semester inputs). All scenarios exclude the target, every
second-semester feature and time-ambiguous finance/macro fields. Exact inputs and
timing decisions are in [the data dictionary](DATA_DICTIONARY.md).

One persisted stratified 80/20 split (`random_state=42`) supplies 3,539 training
and 885 held-out records for every model/scenario. Preprocessing is fit inside a
sklearn Pipeline: category-coded integers are one-hot encoded; numeric values are
imputed and standardized for Logistic Regression. Five shuffled stratified folds
on **training records only** provide Logistic Regression generalization estimates,
Random Forest tuning and the predefined feature-subset comparison. The frozen
holdout supports final comparison and descriptive analysis of existing errors.
All new fits and cutoff selection use training rows only.

Macro-F1 remains the selection metric. It gives each class equal weight by
averaging its F1, the harmonic mean of precision and recall. Accuracy counts
all correct predictions and can be driven by the largest class. The persisted split metadata includes a
row-order-sensitive dataset fingerprint to prevent accidental row/split mismatch.

## Required majority benchmark

A `DummyClassifier(strategy="most_frequent")` fitted on training labels predicts
`Graduate` for every record. As it does not use inputs, its result is identical
for both scenarios.

| Model | Held-out accuracy | Held-out macro-F1 | Dropout recall |
|---|---:|---:|---:|
| Majority class (`Graduate`) | 0.499 | 0.222 | 0.000 |

The benchmark is recorded separately in `results/majority_class_metrics.csv`; it
does not replace any of the four main model configurations.

## Generalization across the two prediction moments

| Inputs | Model | Accuracy (train / CV / test) | Macro-F1 (train / CV / test) |
|---|---|---|---|
| Enrollment | Logistic Regression | .639 / .599 / .575 | .545 / .492 / .455 |
| Enrollment | Random Forest | 1.000 / .576 / .560 | 1.000 / .459 / .447 |
| First semester | Logistic Regression | .749 / .712 / .714 | .667 / .615 / .604 |
| First semester | Random Forest | 1.000 / .718 / .704 | 1.000 / .620 / .602 |

First-semester information increases held-out macro-F1 by 0.149 for Logistic
Regression and 0.155 for Random Forest. The differences between model families
are much smaller (0.007 enrollment and 0.002 first semester); they do not
establish that one family is superior. The forests fit the training rows
perfectly at both moments, yet Logistic Regression has slightly higher test
accuracy at both. The large train–CV gaps indicate overfitting. Selection on
the same CV folds can make the Random Forest CV scores optimistic.

### Depth, minimum leaf size and ensembles

With half the candidate features per split and minimum leaf size one, raising
first-semester depth from 5 to 10 improves validation macro-F1 from .572 to .616.
The shallow forest has weaker training and validation scores, consistent with
underfitting in this comparison. Removing the depth limit after 10 improves
training macro-F1 from .888 to 1.000 and validation macro-F1 from .616 to .620.
Depth 10 gives up little validation performance for simpler trees. Unlimited
depth wins three of five folds, enough for the specified mean macro-F1 rule
but weak evidence of a practically meaningful advantage. Increasing the
minimum leaf size from one to five in the unlimited forests narrows the gap
by reducing training fit. It also lowers validation macro-F1 from .459 to .444
at enrollment and from .620 to .615 after semester one. The smaller gap
shows how much training fit the leaf-size limit removes. Improvement on
unseen students would require a higher validation score.

The academic features supply new measurements of student progress. Depth and
leaf limits control how finely a tree can partition its inputs. Ensembling
averages probabilities from diverse trees
and can make predictions less sensitive to individual trees. On the existing
one-fold stabilization experiment, validation macro-F1 rises from .534 with
one tree to .598 with 20, while disagreement with the full forest drops from
28.6% to 8.2% and reaches 4.0% at 50 trees. The academic-path experiment shows
how candidate sampling and depth affect exposure to the new features. With
14 candidates per split, 72.3% of paths use an academic feature by depth five,
compared with 97.3% through the terminal leaves of unlimited trees. Score gaps,
fold variability and variation across prefixes of this fixed forest summarize
observed performance or sensitivity. They do not estimate mathematical bias or variance.
With the original combination of depth 10, minimum leaf size five and
square-root candidate sampling, the first-semester tree scores .518 on
validation and the forest .510. At leaf size one and half the candidate
features the forest scores .058 and .069 above the matched tree at depth 10
and unlimited depth, respectively. This comparison varies bootstrap fitting
and aggregation together.
See the [flexible comparison](../figures/random_forest/visual_experiments/tree_vs_forest.svg),
[depth and leaf experiment](../notebooks/03_person_b_random_forest.ipynb),
[academic paths](../figures/random_forest/visual_experiments/academic_feature_paths.svg)
and [ensemble stabilization](../figures/random_forest/visual_experiments/ensemble_stabilization.svg).

### Learning curves

Within each of the five training-only folds, the four saved pipelines are
cloned and refit on the same nested stratified subsets of 350, 700, 1,400,
2,100 and 2,800 students. Each fit learns its own preprocessing. Validation
students stay fixed within each fold. The forest configurations retain the settings
previously selected using these folds. The learning curves vary the number of
students at a fixed configuration. The depth and ensemble curves vary tree
constraints or the number of trees voting.

| Model | Inputs | Validation accuracy, 350 → 2,800 | Train–validation gap, 350 → 2,800 |
|---|---|---|---|
| Logistic Regression | Enrollment | 55.0% → 60.0% | 19.5 → 4.5 pp |
| Logistic Regression | First semester | 67.7% → 71.1% | 15.9 → 4.1 pp |
| Random Forest | Enrollment | 55.4% → 57.8% | 44.6 → 42.2 pp |
| Random Forest | First semester | 68.4% → 71.2% | 31.6 → 28.8 pp |

The bands show one sample standard deviation above and below each mean
validation score across the five folds. They describe the spread of these
scores. Confidence intervals and mathematical estimator variance would require
different analyses.

Validation improves from the smallest to the largest subset in all four
configurations. The final increment of 700 students moves mean validation
accuracy by 0.7 and 0.5 percentage points for the enrollment models and by
about 0.1 point in either direction for the first-semester models. Logistic
Regression’s train–validation gaps shrink substantially as it sees more students.
The forests’ near-perfect training fit and persistent gaps show that capacity
to fit the training data was already ample. These curves cannot establish what
would happen at much larger sizes or in later cohorts.
See the [learning curves](../figures/random_forest/visual_experiments/learning_curves.svg)
and [fold-level accuracy](../results/learning_curve_accuracy.csv).

## Dropout ranking for hypothetical student support

The multiclass model assigns whichever of the three class scores is highest.
The support rule instead flags a student whenever their Dropout score reaches
a cutoff. For example, on the first-semester Logistic Regression OOF scores,
Dropout wins the multiclass comparison for 1,117 students. A cutoff of .50
flags 932. Flagging an eventual Dropout is a true positive (TP), and missing
one is a false negative (FN). Flagging an eventual Enrolled or Graduate
student is a false positive (FP), and leaving one unflagged is a true negative
(TN). Precision is TP/(TP+FP), the share of flagged students who eventually
drop out. Recall is TP/(TP+FN), the share of eventual dropouts flagged.
The false-positive rate is FP/(FP+TN) and
specificity is TN/(FP+TN). They sum to one.

Precision–recall and ROC use the demo’s rounded out-of-fold (OOF) scores for all 3,539 training
students, including 1,137 recorded dropouts (32.1%). Precision–recall shows
yield at different levels of coverage, with prevalence as the reference
for an uninformative ranking. ROC shows recall against the false-positive
rate. ROC-AUC measures the probability of ranking a random dropout above
a random non-dropout, counting ties as half a win. With semester-one inputs,
ROC-AUC rises from .747 to .874 for Logistic Regression and .720 to .865 for
Random Forest. The curves show improved separation over a wide range of
thresholds, including both examples below.
The curves summarize discrimination across thresholds. The outreach comparison
shows how many students are flagged at each selected threshold.
See the [precision–recall and ROC curves](../figures/random_forest/visual_experiments/dropout_threshold_tradeoffs.svg)
and [outreach comparison](../figures/random_forest/visual_experiments/dropout_support_scenarios.svg).

| Illustrative objective | Model | Inputs | Cutoff (score ≥) | Flagged | TP | FP | Precision | Recall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| At least 80% recall | Logistic Regression | Enrollment | .22435 | 2,045 | 910 | 1,135 | 44.5% | 80.0% |
| | Logistic Regression | First semester | .29165 | 1,422 | 911 | 511 | 64.1% | 80.1% |
| | Random Forest | Enrollment | .22000 | 2,162 | 914 | 1,248 | 42.3% | 80.4% |
| | Random Forest | First semester | .28000 | 1,414 | 913 | 501 | 64.6% | 80.3% |
| At most 25% flagged | Logistic Regression | Enrollment | .45237 | 884 | 537 | 347 | 60.7% | 47.2% |
| | Logistic Regression | First semester | .52395 | 884 | 708 | 176 | 80.1% | 62.3% |
| | Random Forest | Enrollment | .48000 | 863 | 481 | 382 | 55.7% | 42.3% |
| | Random Forest | First semester | .53000 | 869 | 690 | 179 | 79.4% | 60.7% |

For recall we take the highest cutoff meeting the target. For capacity we
take the lowest cutoff flagging at most 884 students. Equal scores enter
together, so the forest leaves 21 and 15 slots unused. At roughly 80% recall
Logistic Regression flags 623 fewer students with first-semester inputs,
including 624 fewer false positives. At capacity the same model flags 171
more eventual dropouts; the forest flags 209 more.

For example, the first-semester forest at the recall target has 913 TP, 224
FN, 501 FP and 1,901 TN. Its false-positive rate is 20.9% and specificity
79.1%. These are educational scenarios. The same pooled OOF scores choose
and describe the cutoffs, so the numbers describe these slices of the data.
They do not estimate how a deployed cutoff will perform. Dropout dates and
reachability at semester end are unavailable, and the data cannot establish
whether outreach would help.

## What changed for individual students?

The held-out confusion matrices have actual classes on rows and predicted
classes on columns. Dividing the diagonal count by its row total gives recall.
Dividing it by its column total gives precision. The Graduate-only benchmark
recognizes all 442 Graduates and misses all 284 Dropouts and 159 Enrolled
students. Its 49.9% accuracy illustrates why class-specific scores matter.

| Model | Inputs | Dropout P / R | Enrolled P / R | Graduate P / R |
|---|---|---|---|---|
| Logistic Regression | Enrollment | .560 / .489 | .314 / .101 | .604 / .801 |
| Logistic Regression | First semester | .719 / .722 | .444 / .201 | .748 / .894 |
| Random Forest | Enrollment | .525 / .518 | .262 / .101 | .612 / .753 |
| Random Forest | First semester | .699 / .662 | .427 / .239 | .753 / .898 |

Both precision and recall improve for all three classes in both model families.
With first-semester inputs, Graduate recall approaches 90%, while Enrolled recall
remains below 24%. The first-semester confusion matrices show that both model
families send more actual Enrolled students to Graduate (76 for Logistic Regression
and 66 for Random Forest) than to Dropout (51 and 55).
See the saved confusion matrices for [Logistic Regression](../results/logistic_regression_confusion_matrices.csv)
and [Random Forest](../results/random_forest_confusion_matrices.csv).

Pairing predictions by student reveals gains and losses hidden by accuracy.

| Actual class | Logistic Regression gained / lost | Random Forest gained / lost |
|---|---:|---:|
| Dropout | 88 / 22 | 71 / 30 |
| Enrolled | 21 / 5 | 31 / 9 |
| Graduate | 59 / 18 | 80 / 16 |
| Total | 168 / 45 | 182 / 55 |

The net gains are 123 and 127 correct predictions. Those counts explain
the change in accuracy. Macro-F1 additionally depends on which labels were
predicted. Despite similar first-semester macro-F1, only Logistic Regression
was correct for 66 students and only Random Forest for 57. Among actual
Dropouts these counts were 31 and 14, while among Enrolled students they
were 18 and 24. See the [paired correctness figure](../figures/random_forest/visual_experiments/student_correctness_transitions.svg).

### Early academic profiles in Enrolled errors

The Enrolled error distributions build on Person A’s EDA and the demo’s
group medians by showing the spread within each prediction group. For this
exploratory comparison, the largest saved out-of-fold score assigns each
training student a class. Tied scores use the first class in pipeline order.
The 635 actual Enrolled students are assigned to Dropout, Enrolled and
Graduate in groups of 192, 159 and 284 for Logistic Regression and 198, 151
and 286 for Random Forest. In both models the groups have median approved
unit counts of 3, 4 and 6, compared with 2 for actual Dropouts and 6 for
actual Graduates. See the [EDA notebook](../notebooks/01_person_a_eda.ipynb)
and [Enrolled error distributions](../figures/random_forest/visual_experiments/enrolled_error_distributions.svg).

Grade zero coincides with zero approvals in this dataset. Among students
with approvals, median grades for Enrolled students predicted Graduate are
12.50 and 12.57, closer to the actual Graduate median of 13.06 than the other
Enrolled groups. Grades still overlap substantially. The Enrolled students
predicted Dropout and those predicted Enrolled have median grades between
11.67 and 12.00 in this conditional comparison.

This pattern is consistent with the models learning associations between
early academic progress and recorded outcomes, with similar early profiles
sometimes leading to different labels. Enrolled describes students still
enrolled at the normal course duration, so later progress could matter.
The class is the smallest, and the distributions also show overlap.
Grouping by predictions made from these features is descriptive. It cannot
isolate what caused the errors or how much the smaller class contributed.

## Predefined Logistic Regression feature subsets

The following nested comparisons use the same fixed Logistic Regression pipeline
and five training-only folds. They were planned before final held-out comparison;
no test score selected a subset or changed the four main configurations.

| Inputs | Input count | CV macro-F1 (mean ± population SD) |
|---|---:|---:|
| Enrollment only | 18 | 0.492 ± 0.018 |
| Enrollment + approved units | 19 | 0.576 ± 0.010 |
| Enrollment + grade | 19 | 0.560 ± 0.015 |
| Enrollment + approved units and grade | 20 | 0.591 ± 0.008 |
| Enrollment + all first-semester inputs | 24 | 0.615 ± 0.009 |

Approved-unit count and grade together recover about 80% of the CV improvement
from enrollment-only to all six first-semester fields:
`(0.591 - 0.492) / (0.615 - 0.492) = 0.80`. This is a descriptive result for
these correlated, nested inputs—not a causal attribution or general feature
importance statement. Per-fold scores and summaries are in
`results/logistic_regression_feature_subset_cv.csv` and
`results/logistic_regression_feature_subset_summary.csv`.

## Logistic Regression coefficients

`results/logistic_regression_coefficients.csv` and
`figures/logistic_regression/coefficient_summary_{scenario}.png` describe the
saved full pipelines. Numeric coefficients correspond to one standard-deviation
changes after training-data scaling. Categorical values are one-hot indicators.
Each multinomial coefficient affects the class score relative to the other class
scores; it is **not** an independent causal effect, probability change or
standalone odds ratio. Correlated inputs, category prevalence and L2 regularization
mean that only the qualitative, model-specific patterns should be discussed.
In the first-semester model, approved-unit count is the largest numeric pattern:
its standardized coefficient is -1.722 for the Dropout score and +2.163 for the
Graduate score. This is consistent with the subset-CV improvement, but neither
result establishes that approving an additional unit causes graduation. Large
one-hot coefficients can represent small categories, so the plots should not be
used to rank demographic groups or infer sensitive-attribute effects.

## Random Forest permutation importance

Clone the two principal forest pipelines and refit each within the original
five training-only folds. Shuffle each raw validation column ten times
and subtract the resulting macro-F1 from its unshuffled value. The same
seeded row permutations are used for each target within a fold. A grouped
shuffle moves the selected columns together and preserves associations
within the group. Summaries average the repetitions within each fold,
then report the mean and sample SD of the five fold means.

At enrollment, the largest individual mean losses are age (.045), course
(.035) and gender (.019). After semester one, approved units dominate at
.202, followed by enrolled units (.026), course (.023) and grade (.019).
Shuffling all enrollment fields costs .134 at enrollment and .056 after
semester one. The individual loss for age also falls from .045 to .016
and for application mode from .012 to .001.

Shuffling all six academic fields costs .262, close to the .257 loss for
approved units and grade together. The pair exceeds the .220 sum of its
individual losses. Disrupting either field alone leaves a correlated source
of academic progress in place. The pattern is consistent with substitution
and sensitivity to the combinations created by shuffling. It complements
the Logistic Regression subset result, where the pair recovers about 80%
of the gain from adding all six fields, and the tree-path result showing
frequent use of academic splits.

EDA describes **predictive association**. Permutation measures **model
reliance** for a fitted pipeline, validation data and metric. Subset
refits measure the **incremental value** of providing inputs to a learning
algorithm. Path counts show where trees used an input. An intervention
design would be needed to estimate **causal effects**. Shuffling can
produce implausible combinations with unshuffled fields, and correlated
inputs can substitute for each other. Joint losses can differ from the sum
of individual losses. Differences across scenarios compare separate fitted
forests. See the [importance figure](../figures/training_experiments/permutation_importance.svg),
[summary](../results/permutation_importance_summary.csv) and
[fold and repeat scores](../results/permutation_importance_cv.csv).

## Class weighting

Within each fit fold, `class_weight="balanced"` uses inverse-frequency
weights, `n_fit / (3 × class_count)`, from that fold's labels. Each weighted
fit retains the features, preprocessing, other hyperparameters, folds and
highest-score decision rule of its unweighted comparison.
Fold-level deltas subtract the unweighted score from the balanced score.
The unweighted enrollment Logistic Regression refit is within .0003 macro-F1
of the historical CV result.

| Model | Inputs | Enrolled recall | Enrolled precision | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Enrollment | 15.0% → 45.2% | 41.9% → 30.7% | 59.9% → 54.9% | .492 → .515 |
| Logistic Regression | First semester | 25.0% → 50.6% | 48.2% → 37.9% | 71.2% → 68.2% | .615 → .635 |
| Random Forest | Enrollment | 10.6% → 12.1% | 32.3% → 31.1% | 57.6% → 57.2% | .459 → .460 |
| Random Forest | First semester | 25.0% → 25.5% | 46.7% → 46.5% | 71.8% → 71.8% | .620 → .621 |

Enrolled recall rises in all five folds for weighted Logistic Regression
while its precision falls in all five. At enrollment the share predicted
Enrolled grows from 6.4% to 26.5%. There are 192 more correct Enrolled
predictions across the validation folds, alongside 307 more Graduates and
213 more Dropouts predicted as Enrolled. After semester one, Enrolled
predictions rise from 9.3% to 24.0%, with 162 more correct and 358 more
false Enrolled predictions. Dropout and Graduate F1 fall at both moments,
while the Enrolled F1 increase raises mean macro-F1 by .023 and .020.
The Enrolled ROC-AUC falls by about .006 at each moment. The recall gain
comes chiefly from assigning Enrolled more often.

Random Forest gains 1.6 and 0.5 percentage points of Enrolled recall at
enrollment and after semester one, respectively. Recall improves in
three of five folds at each moment, and mean macro-F1 shifts by .0012 and
.0004. In the first-semester forest, Enrolled ROC-AUC rises from .739 to
.750 in mean and improves in all five folds. That modest ranking gain comes
with only three additional correct Enrolled predictions across the five
validation folds. These outcomes give limited support to class imbalance
as the principal explanation for low Enrolled recall.

Logistic Regression optimizes a global weighted loss, so giving Enrolled
students more weight can move the fitted class boundaries throughout the
feature space. Random Forest uses weights in split impurity and in the
class proportions estimated within leaves. Unrestricted trees can grow
nearly pure leaves. For a pure leaf with fixed membership, reweighting
leaves its class proportions unchanged. Weighting can still change the
splits and therefore leaf membership. The forest's ability to grow pure
leaves could help explain its smaller response. The experiment did not
measure leaf purity or changes in splits.

Class weighting changes the fitted scores. The earlier Dropout cutoff
experiment applies a new decision rule to existing scores. Enrolled
one-vs-rest ROC-AUC checks how the models rank this class across cutoffs,
while precision and recall describe the current multiclass decision rule.
See the [trade-off figure](../figures/training_experiments/class_weighting_tradeoffs.svg),
[paired summary](../results/class_weighting_summary.csv) and
[fold confusion matrices](../results/class_weighting_confusion_matrices.csv).

### What the weighting results mean for model selection

Balanced Logistic Regression has the highest mean first-semester CV macro-F1
of the four configurations (.635). The forests lead on accuracy (both 71.8%
when rounded, with the unweighted forest slightly ahead). Macro-F1 remains
the selection metric. It gives the Enrolled F1 gain enough influence to
outweigh declines for the other classes. Accuracy counts correct predictions
per student, so the loss of correct predictions in the larger classes
dominates. Balanced Logistic Regression is a credible alternative. Its
practical value depends on how missed cases, extra false positives, and
errors on Dropout and Graduate affect a specific use case. Its Enrolled
ranking also declined slightly.

The weighting comparison is exploratory. It is a follow-up at fixed settings,
reusing the five training folds previously used to tune the forest. Choosing
a winner on those scores can make its reported performance optimistic. The
principal configurations stay in place as the basis of the completed holdout
comparison. The course rubric calls for a baseline, an improved model, a
comparison with diagnostics, and a public prediction demo. It leaves the
choice of model architecture and metrics to the project. The first-semester
Random Forest export is a project deliverable documented in the
[Person B handoff](HANDOFF_PERSON_B.md).

To select and assess an alternative, use inner folds for all choices and
outer folds to estimate the full selection procedure, or lock the chosen
pipeline before testing it on a fresh independent cohort. The principal-model
holdout results have already been examined and reported.

## Why extra forest capacity yields limited gains

The depth experiment shows that most of the extra fit beyond depth 10 stays
in the training folds. Averaging flexible trees improves over a single tree
and makes predictions less sensitive to which trees vote. By roughly 20 trees,
additional votes make predictions more stable with little change in mean
validation macro-F1. Learning curves show limited gains from adding students
at the largest tested sizes. Changing which information is available produced
a much larger gain on the holdout.

Both families can exploit the dominant progress signal. The forest's
permutation results and the Logistic Regression subset results support
that conclusion through different measurements. The two-feature decision
regions and overlapping Enrolled profiles are consistent with a strong
progress signal plus ambiguity among students with similar early records.
Some finer forest partitions may fit patterns that recur poorly in unseen
students. The experiments show the gap in generalization and how differently
the two families respond to weighting. The underlying data-generating
relationships and the relative ranking of the model families remain uncertain.

## Presentation and viva preparation

Use the [experiment catalog](experiment-catalog.md) to find the figures and data.

- **Main presentation.** Establish the recorded outcomes, then compare what
  can be predicted at enrollment and with first-semester results. Explain how
  the forest combines trees before showing depth, held-out results and
  learning curves. The held-out confusion matrix motivates the exploratory
  weighting experiment for Enrolled. The fixed-recall Dropout comparison
  illustrates a separate use of fitted scores. The live demo ends with an
  example of how semester information changes one student's prediction.
  [Slide order and rehearsal timings](../presentation/README.md#rehearsal)
- **Supporting material.** Review individual feature subsets, decision regions,
  ensemble stabilization, the full depth grid, learning-curve fold variability
  and grouped permutation importance for follow-up questions. Full weighting
  results, leaf-purity hypotheses, PR and ROC curves, the fixed-capacity
  scenario and paired errors are also available. [Presentation guide](../presentation/README.md#figure-reproduction-and-viva)
- **Streamlit integration.** Prioritize held-out class metrics and confusion
  matrices alongside the illustrative Dropout workload scenarios. Grouped
  importance can provide aggregate context for the two prediction moments.
- **Individual viva.** Explain how the frozen holdout and training-only folds
  support different claims, how permutation and subset refits measure
  different quantities, and how the two algorithms use weights. Use the
  balanced Logistic Regression result to discuss recall, ranking and how to
  evaluate a new model choice independently.

## Reproduction

```bash
PYTHONPATH=src python src/majority_class_benchmark.py
PYTHONPATH=src python src/regenerate_evaluation_reports.py
PYTHONPATH=src python src/compare_feature_subset.py
PYTHONPATH=src python src/analyze_logistic_coefficients.py
python src/compare_feature_reliance_and_weighting.py
jupytext --to ipynb notebooks/03_person_b_random_forest.py
jupytext --sync notebooks/04_person_b_visual_experiments.py notebooks/05_feature_reliance_and_weighting.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 \
  notebooks/01_person_a_eda.ipynb notebooks/03_person_b_random_forest.ipynb \
  notebooks/04_person_b_visual_experiments.ipynb notebooks/05_feature_reliance_and_weighting.ipynb
PYTHONPATH=src python -m pytest -q
python app/verify_prediction_parity.py
```

The new experiments clone the saved principal pipelines for their configuration
and fit the clones from scratch on training-only folds. The investigation
notebook reads the committed outputs. Pass `--plot-only` to
`src/compare_feature_reliance_and_weighting.py` or `src/compare_feature_subset.py`
to rebuild figures from the corresponding exported summaries. Regenerate the
experiment CSVs after a change to the underlying data or principal pipelines.

The visual notebook reads the committed OOF scores, holdout predictions,
selection results and five-fold learning accuracy CSV. It exports figures as
PNG and SVG. Set `refit_learning_curves = True` in the learning-curve cell only
to rebuild that CSV using the original training-only refits. Rebuild the OOF
input when the saved pipelines change with `python app/build_validation_probabilities.py`.

The report-regeneration and coefficient commands load persisted pipelines; they do
not refit or tune the four principal models. `src/train_logistic_regression.py`
and `src/train_random_forest.py` retrain their respective models and should be
used only when deliberate re-execution is required.

## Limitations

This is one institution's historic data, evaluated with one internal random
hold-out. It does not establish prospective performance at DHBW or later cohorts,
causal relationships, calibration of individual risk, or the time at which a
student could be contacted. The public demo must present outputs as uncalibrated
model scores for a recorded outcome, not punitive or automated decisions.
