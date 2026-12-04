# Improve model evaluation and demonstrate understanding of Data Science concepts

## 1. Objective

Improve the evaluation of the existing student success prediction project on the `person-b` branch.

This is a third-semester Bachelor Computer Science Data Science course project. The primary objective is to demonstrate understanding of Data Science concepts through meaningful experiments, evaluation and interpretation—not to maximize predictive performance.

The central research question remains:

**How much does first-semester information improve our ability to predict student outcomes compared with enrollment information alone?**

The existing evaluation has a solid methodological foundation. However, it relies too heavily on aggregate macro-F1 comparisons and does not fully exploit the analytical potential of the existing models, data and predictions.

Improve the evaluation along three complementary dimensions:

- Decision-oriented evaluation.
- Generalization analysis.
- Diagnostic error analysis.

## 2. Principles and constraints

- Inspect the existing implementation, experiments, results and documentation before making changes.
- Read `docs/team-and-submission.md` and `docs/evaluation.md`.
- Preserve existing useful work and intentional design decisions.
- Reuse existing infrastructure, predictions and fitted models wherever reasonable.
- Retain the principal models, hyperparameters, feature scenarios and frozen train-test split.
- Retain macro-F1 as the existing model-selection metric, but make accuracy, precision, recall and confusion matrices more prominent where they provide clearer interpretations.
- Conduct new exploratory experiments and any parameter or threshold selection using training-only validation.
- Do not optimize against the already-inspected holdout.
- Avoid duplicating Person A's or Person C's existing functionality.
- Keep notebooks, code and documentation lean and understandable.
- Do not modify the presentation yet.

Prioritize analytical depth and educational value over the number of experiments.

## 3. Work package A — Decision-oriented evaluation

### Motivation

The existing aggregate metrics establish that first-semester information improves prediction performance. Investigate what this improvement actually enables.

Use a hypothetical student-support scenario in which a university wants to identify students at risk of dropping out.

### Investigations

**A1. Binary evaluation of Dropout versus the remaining classes**

Connect the existing multiclass evaluation to the familiar binary classification concepts:

- True positives and true negatives.
- False positives and false negatives.
- Precision and recall.
- False-positive rate and specificity.

Explain their concrete meaning in this setting.

Distinguish between multiclass classification using the highest class score and independently flagging students using a dropout-score threshold.

**A2. Precision-recall and ROC curves**

Compare all four principal model configurations using:

- Precision-recall curves.
- ROC curves.
- ROC-AUC.

Reuse `results/validation_oof_probabilities.csv` and the existing infrastructure in `app/build_validation_probabilities.py` and `app/streamlit_app.py`.

Investigate whether first-semester information improves discrimination across thresholds, rather than only performance under the default classification rule.

**A3. Compare meaningful operating points**

Investigate two complementary hypothetical objectives:

- At approximately 80% dropout recall, how many students must be flagged, and how many false positives occur?
- With capacity to contact at most 25% of students, how many eventual dropouts can be identified?

Compare enrollment-only and first-semester predictions.

Report interpretable quantities such as student counts, precision, recall and false positives.

Handle tied scores appropriately. Clearly identify these targets as illustrative assumptions, not actual stakeholder requirements.

The purpose is to demonstrate the relationship between prediction quality, decision thresholds and practical objectives.

Do not claim that identifying eventual dropouts establishes the feasibility or effectiveness of interventions. The dataset does not establish whether students would still be reachable after the first semester.

## 4. Work package B — Generalization analysis

### Motivation

The project already contains useful experiments concerning Random Forest complexity, regularization and ensemble learning. Connect them more explicitly to the bias-variance trade-off and the research question.

Relevant existing files include:

- `notebooks/03_person_b_random_forest.py`
- `notebooks/04_person_b_visual_experiments.py`
- `results/random_forest_search_*.csv`
- `results/model_comparison.csv`

### Investigations

**B1. Training versus unseen-data performance**

Make training, validation and test accuracy more prominent alongside macro-F1.

Investigate the particularly interesting observation that Random Forest achieves perfect training accuracy in both scenarios, while Logistic Regression generalizes similarly or slightly better.

Explain what this demonstrates about model capacity, overfitting and generalization.

**B2. Complexity and regularization**

Preserve and strengthen the existing depth and minimum-leaf-size experiments.

Investigate whether the marginal validation improvement of the unconstrained forest justifies its substantially greater training fit and complexity.

Distinguish between:

- Evidence of overfitting.
- Evidence that additional regularization improves validation performance.

These are not equivalent.

Discuss the trade-off without changing the existing selected models.

**B3. Learning curves**

Add learning curves showing training and validation accuracy against increasing training-set size.

Compare the four principal model configurations where computationally reasonable:

- Logistic Regression, enrollment only.
- Logistic Regression, first semester.
- Random Forest, enrollment only.
- Random Forest, first semester.

Use fixed model configurations, comparable training subsets and training-only cross-validation.

Investigate:

- Whether additional training data appears likely to help.
- Whether generalization gaps decrease with more data.
- How informative features affect learning and generalization.
- Whether limitations appear more closely related to model capacity, data quantity or available information.

Do not confuse learning curves with complexity curves or ensemble-size curves.

**B4. Connect the existing experiments**

Develop a coherent interpretation of three distinct mechanisms:

- Additional features provide new predictive information.
- Regularization restricts model complexity.
- Ensemble learning aggregates diverse predictors and can reduce sensitivity to individual trees.

Preserve the existing ensemble stabilization and academic-feature-path experiments where useful.

Do not interpret generalization gaps, cross-validation score variability or variability across tree subsets as direct measurements of mathematical estimator bias and variance.

## 5. Work package C — Diagnostic error analysis

### Motivation

Aggregate metrics conceal important differences between classes, models and individual students.

Investigate the actual errors rather than merely reporting them.

### Investigations

**C1. Class-specific performance**

Compare precision and recall for the three outcome classes across prediction moments and model families.

Connect the results to the majority-class benchmark, class imbalance and existing confusion matrices.

Identify which classes benefit from first-semester information and which remain difficult to predict.

**C2. Paired correctness transitions**

Reuse the existing held-out predictions and correctness-transition experiment.

Investigate:

- Previously incorrect predictions that become correct.
- Previously correct predictions that become incorrect.
- Differences between outcome classes.
- Differences between Logistic Regression and Random Forest despite similar aggregate scores.

Communicate the distinction between net aggregate improvements and individual prediction changes.

**C3. Investigate the difficult Enrolled class**

Conduct targeted exploratory data analysis of classification errors.

For actual Enrolled students, compare students predicted as:

- Dropout.
- Enrolled.
- Graduate.

Investigate whether distributions of approved units, grades or other relevant features support plausible explanations for these errors.

Where useful, compare these groups with actual Dropout and Graduate students.

Connect findings to existing EDA and the meaning of the target classes.

Distinguish observed patterns, plausible explanations and demonstrated relationships. Do not claim causal explanations or assume that class imbalance alone explains the difficulty.

## 6. Course alignment

Explicitly connect the experiments and interpretations to these lecture concepts:

**Evaluation Metrics:**

- Confusion matrices.
- Accuracy and its limitations.
- Precision and recall.
- Classification thresholds.
- Precision-recall curves.
- F1-score.
- False-positive rate and specificity.
- ROC curves and ROC-AUC.
- Class imbalance.
- Error analysis beyond aggregated metrics.
- Metric selection based on practical objectives.

**Bias-Variance-Tradeoff:**

- Train-test splitting and generalization.
- Underfitting and overfitting.
- Model complexity.
- Training versus validation performance.
- Learning curves.
- Regularization.
- Additional data and feature engineering.
- Sensitivity to training data.

Demonstrate these concepts through actual project results rather than adding generic theoretical explanations.

Each explanation should contribute directly to understanding what happens, why it happens, and why it matters.

## 7. Implementation and deliverables

Integrate the improvements coherently into the existing repository.

Produce:

- Reproducible evaluation code and experiments.
- Updated or additional notebooks where appropriate, respecting the existing Jupytext workflow.
- Meaningful, readable figures suitable for later presentation use.
- Updated evaluation documentation.
- A concise synthesis of the most important findings.

Use the existing project architecture rather than introducing unnecessary abstractions or parallel evaluation pipelines.

Prefer visuals that reveal relationships, mechanisms or trade-offs over visuals that merely reproduce tables.

Avoid adding new classifiers, extensive hyperparameter searches, complex explainability frameworks or unrelated metrics.

Optional extensions such as class weighting, paired bootstrap intervals or direct experiments on prediction variability across resampled training datasets should only be included if there is a compelling analytical reason and little additional complexity.

## 8. Execution and critical evaluation

Execute the relevant experiments and inspect their actual results.

Do not assume that the expected patterns will occur. Adapt the interpretation to the evidence.

Critically evaluate the resulting work against these criteria:

1. **Methodological validity:** Fair comparisons, appropriate validation and no leakage.
2. **Analytical value:** Findings reveal something meaningful beyond existing aggregate scores.
3. **Course alignment:** Experiments demonstrate understanding of the lecture concepts.
4. **Interpretability:** Results and explanations are understandable to Bachelor students.
5. **Coherence:** Experiments collectively contribute to the research question.
6. **Efficiency:** Minimal unnecessary code, computation, duplication and documentation.
7. **Reproducibility:** Results can be regenerated and existing functionality remains intact.

Run appropriate tests and verify consistency between generated results, figures and written conclusions.

## 9. Final report

After implementation, provide a concise report containing:

- What was changed and why.
- The most important empirical findings, with concrete results.
- Which lecture concepts are now demonstrated more effectively.
- Which findings are particularly suitable for the presentation.
- Remaining limitations and uncertainties.
- Any deviations from this prompt and their justification.
- Verification performed.

Prioritize findings over implementation details.

The desired outcome is not simply a larger evaluation section. It is a more coherent, meaningful and defensible Data Science investigation.
