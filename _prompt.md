# Revise the student success prediction presentation

## 1. Objective

Revise the existing Typst presentation and speaker notes to incorporate the improved evaluation and demonstrate understanding of the Data Science course concepts.

This is a third-semester Bachelor Computer Science group project. The audience consists of fellow students and the lecturer.

The presentation should demonstrate understanding through meaningful empirical findings, rather than summarize everything implemented in the repository.

Optimize for:

- Demonstrated understanding of Data Science techniques.
- Coherent scientific narrative.
- Meaningful empirical findings.
- Understandability and visual clarity.
- Individual contributions and grading coverage.

The analytical implementation is considered complete. Do not introduce further modeling experiments or change the principal models.

## 2. Preparation and constraints

Inspect:

- `docs/team-and-submission.md`
- `docs/evaluation.md`
- `presentation/content/content.typ`
- `presentation/README.md`
- The existing notebooks, relevant figures and experimental results.
- The Streamlit application's existing capabilities.

Constraints:

- Maximum 15 slides.
- Target approximately 8:50 minutes for the presentation, including the live demo, leaving 3:10 minutes for Q&A within the 12-minute session.
- Preserve the existing three-person allocation of responsibilities.
- Preserve the existing Typst/Touying theme and separation of content and appearance.
- Retain existing effective slides and speaker notes where appropriate.
- Prefer focused revisions over rebuilding the presentation.
- Do not modify the trained models, evaluation protocol or application unnecessarily.

The proposed slide structure below is a strong starting point. Adapt it if there is a concrete improvement in coherence, educational value or timing.

## 3. Central narrative

The research question remains:

**How much does first-semester information improve our ability to predict student outcomes compared with enrollment information alone?**

Connect the investigation through several distinct mechanisms:

- Additional features change what the model knows.
- Model complexity changes what relationships the model can represent.
- Ensemble learning changes how multiple predictors are combined.
- Additional training observations change how much evidence the model learns from.
- Decision thresholds change how predictions are used.

The empirical results show that, within the tested configurations, obtaining more informative features contributes substantially more than switching model families or increasing the number of training observations.

Organize the narrative into three connected stages:

1. Person A: Understanding and exploiting the data.
2. Person B: Learning and generalization.
3. Person C: Evaluating and using predictions.

Avoid making the presentation feel like three independent reports.

## 4. Proposed slide structure

### Person A — Understanding and exploiting the data

Target duration: 2:40.

**Slide 1 — Student Success Prediction (0:10)**

Brief introduction and research question.

**Slide 2 — Earlier prediction or better information? (0:35)**

Retain the prediction-timing diagram.

Explain:

- The two prediction moments and their available features.
- The trade-off between earlier prediction and additional information.
- Why later and time-ambiguous features are excluded to avoid leakage.

Do not imply that students necessarily remain reachable after the first semester.

**Slide 3 — Accuracy alone can be misleading (0:40)**

Introduce the dataset, three recorded outcomes and class imbalance.

Explain why the majority-class benchmark achieves approximately 50% accuracy while entirely missing two classes.

Introduce macro-F1 as the equal-weight average of the class-specific F1 scores. Explain its motivation without unnecessary mathematical detail.

**Slide 4 — Academic progress provides a signal (0:35)**

Retain the existing approved-unit EDA visualization.

Explain the relationship between academic progress and recorded outcomes, including the overlap between Enrolled and Graduate.

Connect this observation to feature selection and the later error analysis.

**Slide 5 — Two academic features recover most of the improvement (0:40)**

Retain the existing Logistic Regression feature-subset experiment.

Explain:

- The basic mechanism of multinomial Logistic Regression.
- Why approved units and grades were investigated.
- Why holding the model configuration and validation folds constant enables a meaningful feature comparison.
- How these two features recover approximately 80% of the observed validation macro-F1 improvement from adding all first-semester features.

Do not interpret the 80% result as causal attribution or general feature importance.

### Person B — Learning and generalization

Target duration: 3:05.

**Slide 6 — How do we ensure a fair comparison? (0:40)**

Retain the existing experimental design diagram.

Explain the reasons behind:

- Shared student splits.
- Stratification.
- Training-only cross-validation and hyperparameter selection.
- Fitting preprocessing inside each fold.
- Evaluating the selected pipelines on the frozen holdout.

Focus on why these decisions make the comparisons credible, rather than simply describing the implementation.

**Slide 7 — More complexity does not guarantee better predictions (0:55)**

Retain the existing `complexity_and_generalization.svg` figure or adapt it if necessary.

Explain the Random Forest mechanism concisely:

- Decision Trees recursively partition the feature space.
- Bootstrap sampling and random candidate-feature selection diversify trees.
- The forest aggregates tree-level class probabilities before selecting a class.

Connect this mechanism to the depth experiment and the bias-variance trade-off.

The important empirical observation is that removing the depth limit after depth 10 substantially improves training fit, while validation macro-F1 improves by only approximately 0.004.

Explain:

- Why deeper trees can fit more specific training patterns.
- Why improved training fit does not guarantee improved generalization.
- Why the unlimited forest was selected under the existing validation-score criterion.
- Why a smaller generalization gap does not necessarily mean better validation performance.

Avoid treating the generalization gap as a direct measurement of mathematical estimator variance.

Move the dedicated ensemble stabilization slide to supporting material. Preserve sufficient explanation of ensemble learning in the main presentation and verify that it fits the allocated time.

**Slide 8 — First-semester information improves accuracy by 14 points (0:45)**

Use `held_out_accuracy_comparison.svg` instead of the existing macro-F1 comparison as the main visual.

The held-out results are:

| Model | Enrollment | First semester |
|---|---:|---:|
| Logistic Regression | 57.5% | 71.4% |
| Random Forest | 56.0% | 70.4% |

Consider adding the 49.9% majority-class benchmark as a clearly labeled reference line.

Explain the distinction between changing the algorithm and changing the information available to it.

Macro-F1 supports the same general conclusion and can be mentioned briefly.

Acknowledge that the small differences between the model families do not establish general superiority of either family.

**Slide 9 — Better information beats eight times as many training students (0:45)**

Use `learning_curves.svg`, adapting it for presentation readability if necessary.

Explain what a learning curve measures and how this differs from the preceding complexity experiment.

Highlight two findings:

1. Both first-semester models trained on 350 students outperform both enrollment-only models trained on 2,800 students in the tested cross-validation experiments.
2. Logistic Regression's training-validation gap decreases substantially as the training-set size increases, while the Random Forest retains a substantial gap.

Connect these findings to data quantity, available predictive information, model complexity and generalization.

Do not attempt to explain every curve in detail.

The shaded bands represent descriptive validation-score variability across folds, not confidence intervals.

Limit conclusions to the tested dataset sizes and configurations.

### Person C — Understanding and using predictions

Target duration: 3:05.

**Slide 10 — 70% accuracy still hides important errors (0:45)**

Retain or refine the existing first-semester Random Forest confusion matrix.

Focus on:

- Only 38 of 159 actual Enrolled students are correctly identified.
- 96 of 284 actual Dropout students are missed.

Explain how class-specific recall reveals weaknesses hidden by aggregate accuracy.

Connect the Enrolled errors to the academic-feature overlap observed in Person A's EDA. Present this as a plausible explanation supported by descriptive evidence, not a demonstrated cause.

Use precision and recall in a way that naturally prepares the audience for the next slide.

**Slide 11 — Better information reduces false alarms (0:55)**

Create a simplified, presentation-specific visualization of the Random Forest fixed-recall experiment.

Use two stacked horizontal bars distinguishing eventual dropouts from other students flagged:

| | Enrollment | First semester |
|---|---:|---:|
| True positives | 914 | 913 |
| False positives | 1,248 | 501 |
| Precision | 42.3% | 64.6% |
| Recall | 80.4% | 80.3% |

Explain:

- The difference between selecting the highest-scoring outcome and flagging students using a dropout-score threshold.
- How lowering the threshold can identify more eventual dropouts while also flagging more other students.
- How better discrimination enables similar recall with substantially fewer false positives.

The central result is approximately 60% fewer false positives at comparable recall.

The ROC-AUC improvement from 0.720 to 0.865 can provide supplementary evidence if it can be explained concisely.

Do not overload this slide with the complete four-configuration, two-objective comparison.

Clearly identify these results as exploratory out-of-fold comparisons using 3,539 training students. The cutoffs were selected and evaluated on the same pooled OOF scores. They are not results from an independently validated intervention policy.

The 80% recall target is illustrative. Actual student reachability and intervention effectiveness are unknown.

**Slide 12 — Live demonstration and conclusion (1:25)**

Prefer a demonstration comparing enrollment-only and first-semester predictions for the same student, provided a suitable example can be verified and rehearsed.

This directly reinforces the research question.

Inspect the application's existing comparison functionality and identify a reproducible example with verified model outputs.

If the existing approved-units what-if demonstration proves more effective or reliable, retain it and explain why.

The example illustrates model behaviour, not general predictive performance or a causal effect.

Conclude with the principal insights:

- First-semester information substantially improves predictions.
- More complex models do not necessarily generalize better.
- More informative features can contribute more than additional training observations.
- Better predictions improve achievable decision trade-offs but retain important limitations.

Retain the public application link, repository link and documented individual contributions.

## 5. Speaker notes

Revise the speaker notes together with the slides.

The notes should help the speakers demonstrate understanding, rather than merely read numerical results or slide text.

Where appropriate, follow this reasoning structure:

**Mechanism → empirical observation → interpretation → implication.**

Requirements:

- Use natural, concise spoken language.
- Make important causal and logical relationships explicit.
- Explain technical terms when they first become relevant.
- Refer directly to the figures and their meaningful features.
- Include natural transitions between speakers.
- Distinguish observed results, plausible explanations and limitations.
- Avoid generic theoretical explanations disconnected from the project.
- Avoid claims that exceed the available evidence.
- Keep the speaking load realistic for the allocated time.

The timings above sum to 8:50. Evaluate whether the planned explanations and live demo are realistically achievable within this budget. Remove secondary material if needed rather than accelerating the presentation.

## 6. Supporting material and viva preparation

Preserve the following existing analyses for questions and individual preparation:

- Single Decision Tree versus Random Forest.
- Ensemble stabilization.
- Academic-feature paths.
- Minimum-leaf-size and depth experiments.
- Macro-F1 comparison.
- Complete precision-recall and ROC curves.
- Fixed-capacity outreach analysis.
- Paired correctness transitions.
- Enrolled error distributions.

Do not force all these experiments into the main presentation.

If adding backup slides, respect the 15-slide maximum. Where necessary, keep supporting material separate from the main deck.

Ensure the main presentation and notes provide sufficient foundation for each speaker to defend their methodological decisions.

## 7. Visual and presentation quality

Prefer one principal finding per slide.

Maintain the existing visual style and consistent terminology, colors and notation.

Ensure:

- Figures are legible at normal presentation size.
- Titles communicate meaningful findings or questions.
- Labels and annotations support interpretation.
- Visual emphasis reflects the most important information.
- Slides contain only the text needed to support the spoken explanation.
- Metrics and data splits are clearly identified.
- Training, cross-validation, OOF and held-out results are not conflated.
- New visuals are generated reproducibly from existing results rather than manually entered where avoidable.

Do not introduce decorative complexity or unnecessary custom layout abstractions.

## 8. Critical evaluation and verification

After revising the presentation, evaluate it against:

1. **Scientific correctness:** Are results, methodological explanations and limitations accurate?
2. **Demonstrated understanding:** Do the speakers explain how techniques work, why they are used and what the results mean?
3. **Narrative coherence:** Does each slide contribute to the research question or an important learning outcome?
4. **Understandability:** Can fellow Bachelor students follow the reasoning?
5. **Visual effectiveness:** Can the principal message of each slide be understood quickly?
6. **Grading coverage:** Are the documented submission criteria and individual contributions adequately represented?
7. **Timing:** Is the material realistically presentable within the allocated time?

Compile both the presentation PDF and speaker-notes PDF.

Render and visually inspect every revised slide. Check for clipping, overflow, unreadable figures, poor spacing and inconsistencies between slides and notes.

Verify numerical claims against the committed results.

Check the selected demonstration against the existing application and saved pipelines where possible. Do not claim successful public or signed-out deployment unless actually verified.

Update the presentation README if the demonstration or timing plan changes.

## 9. Final report

Provide a concise report containing:

- The resulting presentation structure and timing.
- Principal changes and their justification.
- How the revision improves demonstration of course understanding.
- Material moved to supporting analysis or omitted.
- Verification performed.
- Remaining weaknesses, assumptions or required team actions.

Stop when the presentation is coherent, scientifically defensible, visually readable and ready for rehearsal.

Do not pursue further refinements without a concrete expected benefit.
