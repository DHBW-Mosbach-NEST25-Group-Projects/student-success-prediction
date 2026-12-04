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

| Speaker | Slides | Time | Spoken words | Question |
| --- | --- | --- | ---: | --- |
| Sahil | 1–5 | 0:00–2:10 | 172 | What information helps us predict student outcomes? |
| Fabian | 6–10 | 2:10–4:50 | 206 | How effectively can the models learn from that information? |
| Mohamed | 11–15 | 4:50–8:20 | 271 | What changes which students the models identify? |
| Team | — | 8:20–8:50 | — | Presentation buffer |
| Team | — | 8:50–12:00 | — | Individual Q&A, pending confirmation |

| Slide | Main message | Duration |
| ---: | --- | ---: |
| 1 | Research question | 0:10 |
| 2 | Waiting gives us more information | 0:25 |
| 3 | Accuracy alone can be misleading | 0:35 |
| 4 | Passed units show a signal, with overlap | 0:25 |
| 5 | Two measures recover about 80% of the CV gain | 0:35 |
| 6 | A shared split makes comparisons fairer | 0:30 |
| 7 | Random Forest averages predictions from diverse trees | 0:30 |
| 8 | Deeper trees mainly improve training fit | 0:35 |
| 9 | First-semester inputs add about 14 accuracy points | 0:30 |
| 10 | First-semester inputs win with fewer training students | 0:35 |
| 11 | 70% accuracy hides missed students | 0:25 |
| 12 | Class weighting affects the two models differently | 0:30 |
| 13 | Higher Enrolled recall comes with trade-offs | 0:30 |
| 14 | First-semester inputs cut false alarms by about 60% | 0:40 |
| 15 | Conclusion and live demonstration | 1:25 |

The notes contain about 649 spoken words, excluding timings and bracketed
cues. The plan allows 6:55 through slide 14 and 1:25 for the demo and
conclusion. Budget 35 seconds on slide 15 for switching to and running the
preloaded app, then about 30 seconds for the example and 20 seconds to close.
Rehearse aloud with both handoffs and allow time to read the learning-curve
endpoints on slide 10 and the metric trade-offs on slide 13. Confirm the
lecturer's Q&A timing and check the public app in a signed-out window.

Preload **Student Predictor**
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

From the repository root, use the project Python environment to regenerate
the presentation versions of the depth and learning curves, the class-weighting
recall chart and the fixed-recall outreach bars from the exported results.

```sh
python presentation/plot_generalization.py
python presentation/plot_class_weighting.py
python presentation/plot_fixed_recall.py
```

Use the [experiment catalog](../docs/experiment-catalog.md) to trace figures
and claims to their CSVs and methods.

- **Sahil** can review preprocessing, the overlap in academic progress and what the feature-subset refits measure. [EDA notebook](../notebooks/01_person_a_eda.ipynb) · [Logistic Regression feature subsets](../docs/experiment-catalog.md#data-exploration-and-feature-information)
- **Fabian** can review the full depth and leaf-size grid, learning-curve variability, the single Decision Tree comparison, decision regions, ensemble stabilization and permutation importance. A generalization gap compares observed scores. Estimator variance concerns how predictions vary when the training sample changes. In the permutation analysis, correlated features can substitute for each other, and shuffling can create unrealistic combinations with other fields. [Complexity and ensembles](../docs/experiment-catalog.md#model-complexity-and-ensemble-learning) · [Learning curves and fold variability](../docs/evaluation.md#learning-curves) · [Permutation results](../docs/evaluation.md#random-forest-permutation-importance)
- **Mohamed** can review the complete weighting results, full Dropout precision–recall and ROC curves, fixed-capacity outreach, paired correctness transitions and Enrolled error distributions. Nearly pure leaves could help explain the forest's small recall response because reweighting alone leaves a pure leaf's class proportions unchanged at fixed membership. The experiment did not measure leaf purity or split changes. [Class errors, weighting and cutoffs](../docs/experiment-catalog.md#class-errors-training-objectives-and-decision-rules) · [Complete weighting results](../docs/evaluation.md#class-weighting)

For model-selection questions, recall that Logistic Regression settings were
fixed and Random Forest settings were selected by mean validation macro-F1.
The original configurations were then scored on the frozen holdout, and the
forest pipelines supply the demo through the project's export handoff. Balanced
Logistic Regression's 0.635 is the highest mean first-semester macro-F1 in the
later exploratory weighting CV. Use nested CV for a new selection procedure
or lock a chosen pipeline before assessing it on a fresh cohort.
[Selection protocol](../docs/evaluation.md#what-the-weighting-results-mean-for-model-selection) · [Random Forest handoff](../docs/HANDOFF_PERSON_B.md)
