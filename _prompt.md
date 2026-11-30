# Implement Person B — Student Success Prediction

## Objective

Complete Person B's responsibilities in the DHBW Data Science bachelor group project.

The primary objective is **education about machine learning techniques and demonstration of understanding, not maximizing predictive performance**.

Keep the implementation lean, reproducible, understandable and consistent with the existing repository. Avoid unnecessary abstractions, experiments, dependencies and optimization.

Implement, execute, evaluate and verify the solution autonomously.

## Repository constraints

- Work exclusively on the `person-b` branch.
- Read the repository documentation and existing implementation before modifying anything.
- Preserve Person A's work and the established shared interfaces.
- Do not implement Person C's responsibilities.
- Do not push or merge changes without explicit authorization.

The shared infrastructure and Logistic Regression baselines are already implemented.

Particularly relevant documentation:

- `README.md`
- `docs/evaluation.md`
- `docs/team-and-submission.md`
- `docs/HANDOFF_PERSON_A.md`
- `docs/SPRINT_1_HANDOFF.md`
- `docs/FEATURE_AVAILABILITY.md`
- `src/README.md`
- `data/README.md`
- `app/README.md`

## 1. Establish the execution environment

Verify the current branch, working tree, Python environment, dependencies and existing tests.

Use the committed processed dataset and frozen split. Do not download or regenerate the dataset unnecessarily.

Establish that the existing infrastructure works before making substantial changes.

## 2. Implement Random Forest

Implement Random Forest for both approved feature scenarios:

- `enrollment_only`: 18 raw features.
- `first_semester`: 24 raw features.

Reuse the existing:

- Dataset loading functions.
- `get_feature_columns()`.
- `load_split_indices()`.
- `build_preprocessor(X_train, "random_forest")`.
- `evaluate_classifier()` and metric conventions.

Follow the architecture of Person A's Logistic Regression implementation.

Use the frozen stratified split of 3,539 training students and 885 test students. Preserve dataset row ordering.

Use five-fold stratified cross-validation with shuffling and seed 42, matching Person A.

Keep all learned preprocessing inside the fitted scikit-learn Pipeline.

## 3. Hyperparameter experiment

Use a small, systematic hyperparameter search that demonstrates the effects of Random Forest settings.

Suggested starting configuration:

| Parameter | Values |
|---|---|
| `max_depth` | 5, 10, None |
| `min_samples_leaf` | 1, 5 |
| `max_features` | sqrt, 0.5 |
| `n_estimators` | Fixed at 100 |
| `random_state` | 42 |

Adapt this grid if there is a concrete educational or computational reason.

Use `GridSearchCV`, macro-F1 as the selection metric and `return_train_score=True`.

Record the search configurations and results, including mean training and validation scores and validation variability.

Select hyperparameters exclusively using training data and cross-validation. Fix the configurations and analysis procedure before inspecting new held-out results.

Tune each feature scenario. Also compare the information gain using at least one matched Random Forest configuration on training-only CV, so the effect of additional information can be distinguished from changes in hyperparameters.

Do not conduct extensive optimization merely to obtain a better score.

## 4. Educational analysis

The notebook should demonstrate understanding through experiments and interpretation of actual observations.

Focus on three questions:

### A. How does tree complexity affect generalization?

Analyze how maximum depth and minimum leaf size affect training and validation performance.

Use a compact visualization or table showing the effect of depth while holding other parameters constant.

Explain the relationship between model flexibility, training fit and generalization. Do not assume that deeper forests necessarily generalize worse.

Distinguish variance reduction through ensemble averaging from complexity restrictions on individual trees.

### B. What does ensemble learning contribute?

Perform a small supplementary comparison between a single Decision Tree and Random Forest using training-only cross-validation.

Use the same feature scenario, folds, metric and comparable tree-complexity settings.

Explain bootstrap sampling, random feature selection, tree diversity and ensemble aggregation in relation to the observed behavior.

Do not attribute every observed difference exclusively to aggregation if other model properties also differ.

### C. How much improvement comes from additional information versus model choice?

Compare all four principal configurations:

| Model | Enrollment only | First semester |
|---|---|---|
| Logistic Regression | Existing baseline | Existing baseline |
| Random Forest | New | New |

Compare feature scenarios within each model and model families within each scenario.

Distinguish improvements associated with:

- Additional first-semester information.
- Random Forest's nonlinear modeling capabilities.
- Hyperparameter selection.

The comparison between separately tuned models does not isolate a pure information effect.

Use Person A's EDA findings where they help explain results. Do not repeat the EDA unnecessarily.

### Further analysis

Inspect the actual results for interesting model-specific behavior, trade-offs or failure cases.

For example, Person A's baseline struggles particularly with the Enrolled class. Investigate whether Random Forest exhibits similar behavior and whether the results support an explanation.

Add supplementary analyses only when they provide substantial educational value relative to their complexity. Prefer one meaningful observation over several superficial observations.

## 5. Final evaluation

Reuse Person A's existing baseline results and metric definitions.

Report:

- Macro-F1.
- Dropout precision.
- Dropout recall.
- Accuracy and other existing shared metrics where appropriate.
- Training and validation performance.
- Held-out confusion matrices and class-specific results.

Complete the comparison in `docs/evaluation.md`.

Explain why macro-F1 is useful for this imbalanced three-class problem and what precision and recall reveal that accuracy alone cannot.

Evaluate final configurations on the frozen test set only after selection is complete. Do not use the test set for subsequent tuning.

A selected configuration's CV score can be optimistic because it was used for selection. Distinguish this from its held-out score.

Do not make causal claims about dropout or claims about intervention timing. The dataset contains recorded outcomes, not individual dropout dates.

## 6. Implementation structure

Follow existing repository conventions. Suggested new files:

```text
src/student_success/random_forest.py
src/train_random_forest.py
notebooks/03_person_b_random_forest.py
notebooks/03_person_b_random_forest.ipynb
tests/test_random_forest.py
docs/HANDOFF_PERSON_B.md
```

Store generated results, figures and fitted artifacts in the existing corresponding directories.

Keep Person B's generated results separate from Person A's baseline results. Combine them in an additional comparison output rather than overwriting the baseline.

Avoid unnecessary refactoring of shared modules.

## 7. Notebook workflow

Use Jupytext with `py:percent` as the editable source of truth for Person B's notebook.

Generate and execute the corresponding `.ipynb` using Jupytext and Jupyter nbconvert.

Add or document any necessary compatible dependencies.

Do not convert or modify Person A's notebooks.

The notebook should:

- Be understandable independently of the presentation.
- Explain the experimental questions and methodological choices.
- Show relevant experiment configurations, results and visualizations.
- Contain enough visible analytical code to demonstrate understanding.
- Reuse the implementation in `src/` rather than duplicate training logic.
- Avoid repeatedly executing expensive training unnecessarily.
- Execute successfully from start to finish using documented commands.

Generate the final executed notebook only after its content and analysis have been checked.

### Writing quality

Keep explanations concise but meaningful.

Each explanation should contribute directly to understanding what happens, why it happens, or why it matters.

Make causal relationships within the machine learning techniques explicit. Distinguish established mechanisms from hypotheses about observed dataset behavior.

Avoid generic textbook summaries, superficial observations and unsupported explanations.

Write empirical conclusions only after observing the actual results.

## 8. Handoff to Person C

Export the fitted first-semester Random Forest pipeline, including preprocessing, using Joblib.

Provide:

- Raw input feature names and order.
- Feature types.
- Target labels and their order.
- Selected hyperparameters.
- Relevant dependency versions.
- A minimal inference example.
- Held-out predictions and true labels with stable original row identifiers.
- Confusion matrix data and evaluation results.

Verify that loading the exported pipeline produces the same predictions as the fitted pipeline before serialization.

Export held-out predictions for all four configurations where practical. Person A's saved pipelines can be used without retraining.

The documentation is slightly ambiguous about whether the demo must use Random Forest or the best first-semester model according to validation. Export the intended Random Forest pipeline regardless, compare both models using validation results, and flag any conflict rather than silently resolving it using test performance.

Document the handoff in `docs/HANDOFF_PERSON_B.md`.

## 9. Verification

Before declaring completion:

- Run all existing and new tests.
- Verify that both Random Forest configurations use the frozen split and approved features.
- Verify that preprocessing and hyperparameter selection do not use test data.
- Verify that evaluation outputs are compatible with Person A's results.
- Verify that held-out prediction identifiers, labels and confusion matrices agree.
- Verify model serialization and inference.
- Execute the complete notebook successfully.
- Inspect generated tables, plots and explanations.
- Check the Git diff for unintended changes.
- Update the root README with reproducible commands and accurate project status.

Do not claim verification that has not actually been performed.

## 10. Execution strategy

First establish a minimal working end-to-end Random Forest implementation.

Then perform the hyperparameter experiments, analyze the actual results, develop the educational narrative and complete the integration outputs.

Iterate based on empirical observations, not speculative improvements.

Prioritize mandatory deliverables and meaningful educational insights. Stop refining when further work would primarily improve model performance or add complexity without substantial learning value.

At completion, summarize:

- What was implemented.
- Important experimental findings.
- Decisions and deviations from this brief.
- Verification performed.
- Remaining limitations or blockers.
- What Person B should understand for the individual viva.
