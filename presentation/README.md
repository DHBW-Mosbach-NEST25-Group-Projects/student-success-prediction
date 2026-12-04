# Student Success Prediction slides

The deck uses the defaults from [Touying Metropolis](https://touying-typ.github.io/docs/themes/metropolis).

- `main.typ` sets the deck metadata and includes the slide content.
- `content/content.typ` contains the slides in order. Add a slide with a new `== Slide title` heading followed by its content.
- `layouts/metropolis.typ` imports the pinned Touying package and applies the theme.
- `assets/` holds presentation-specific graphics. The deck also reads EDA and model figures directly from `figures/`.

From inside `presentation/`, run:

```sh
typst compile --root .. main.typ student-success-slides.pdf
```

The PDF is written to `presentation/student-success-slides.pdf`. The `--root ..` flag lets Typst read the shared figures in the repository's `figures/` directory.

Replace `compile` with `watch` to rebuild the same PDF while editing. Typst needs network access to download the package on the first build if it is absent from the local cache.

## Speaker notes

Add a `#speaker-note[Your talking points]` block within a slide or immediately after `#title-slide()`. Export a separate notes PDF from inside `presentation/`:

```sh
typst compile --root .. --input notes=true main.typ student-success-notes.pdf
```

The notes PDF contains one page per slide in deck order. The regular slide PDF keeps notes off the slides.

## Rehearsal

| Speaker | Slides | Time | Focus |
| --- | --- | --- | --- |
| Sahil | 1–5 | 0:00–2:40 | Prediction timing, preprocessing, class imbalance, EDA and Logistic Regression feature subsets |
| Fabian | 6–9 | 2:40–5:20 | Shared evaluation, tree depth, held-out results, feature reliance and learning curves |
| Mohamed | 10–13 | 5:20–8:50 | Held-out errors, class weighting, Dropout outreach cutoffs and live demo |
| Team | — | 8:50–12:00 | Individual Q&A |

The 13-slide plan allows 7:25 for the talk through slide 12 and 1:25 for
the demo and conclusion. The notes contain about 880 spoken words. At roughly
125–135 words per minute, the 800 words before the demo leave about a minute
for figures, pauses and handoffs. Budget the first 35 seconds of the demo
for switching and running the preloaded app. Check these estimates aloud
in rehearsal, including both handoffs. Verify the
public app in a signed-out window before the session. Preload **Student Predictor**
and select **Compare prediction cutoffs**, **Random Forest** and **Held-out student
#591 – recorded Enrolled**. Leave the recorded inputs in place and click
**Predict outcome**. With the saved pipelines, enrollment predicts **Graduate
(69%)** and first-semester inputs predict **Enrolled (50%)**. The student's
recorded outcome is Enrolled. The preset was selected to illustrate the change
in a single prediction.

Run `streamlit run app/streamlit_app.py` from the repository root for a local
backup. If switching to the backup would take too long, give the two verified
outputs from the speaker notes and move to the conclusion.

## Figure reproduction and viva

From the repository root, regenerate the class-weighting recall chart from
the exported CV summary and the outreach bars from the saved out-of-fold
scores with the project Python environment.

```sh
python presentation/plot_class_weighting.py
python presentation/plot_fixed_recall.py
```

Use the [experiment catalog](../docs/experiment-catalog.md) to trace figures
and claims to their CSVs and methods.

- **Sahil** can review preprocessing, the overlap in academic progress and what the feature-subset refits measure. [EDA notebook](../notebooks/01_person_a_eda.ipynb) · [Logistic Regression feature subsets](../docs/experiment-catalog.md#data-exploration-and-feature-information)
- **Fabian** can review the single Decision Tree comparison, ensemble stabilization, academic-feature paths and full permutation analysis. Jointly shuffling approved units and grade costs 0.257 validation macro-F1, versus 0.220 for the individual losses added together. Correlated inputs can substitute for each other, and shuffling can create unrealistic combinations with other fields. [Complexity and ensembles](../docs/experiment-catalog.md#model-complexity-and-ensemble-learning) · [Academic paths and permutation](../docs/experiment-catalog.md#feature-reliance-and-interpretability) · [Permutation results](../docs/evaluation.md#random-forest-permutation-importance)
- **Mohamed** can review the complete weighting results, full Dropout precision–recall and ROC curves, fixed-capacity outreach, paired correctness transitions and Enrolled error distributions. Nearly pure leaves could help explain the forest's small recall response because reweighting alone leaves a pure leaf's class proportions unchanged at fixed membership. The experiment did not measure leaf purity or split changes. [Class errors, weighting and cutoffs](../docs/experiment-catalog.md#class-errors-training-objectives-and-decision-rules) · [Complete weighting results](../docs/evaluation.md#class-weighting)

For model-selection questions, recall that Logistic Regression settings were
fixed and Random Forest settings were selected by mean validation macro-F1.
The original configurations were then scored on the frozen holdout, and the
forest pipelines supply the demo through the project's export handoff. Balanced
Logistic Regression's 0.635 is the highest mean first-semester macro-F1 in the
later exploratory weighting CV. Use nested CV for a new selection procedure
or lock a chosen pipeline before assessing it on a fresh cohort.
[Selection protocol](../docs/evaluation.md#what-the-weighting-results-mean-for-model-selection) · [Random Forest handoff](../docs/HANDOFF_PERSON_B.md)
