# Student Success Prediction slides

The deck uses [Touying Metropolis](https://touying-typ.github.io/docs/themes/metropolis)
with DejaVu Sans for the slides, speaker notes and chart labels. Install the
regular, bold and oblique variants as system fonts so Typst can find and embed them.
Check availability with `typst fonts --variants`.

- `main.typ` sets the deck metadata and includes the slide content.
- `content/content.typ` contains the slides in order. Add a slide with a new `== Slide title` heading followed by its content.
- `layouts/metropolis.typ` imports the pinned Touying package and applies the theme.
- `assets/` holds all seven generated slide charts.

From inside `presentation/`, run:

```sh
typst compile --root .. main.typ student-success-slides.pdf
```

The PDF is written to `presentation/student-success-slides.pdf`. The `--root ..` flag sets the repository root for compilation.

Replace `compile` with `watch` to rebuild the same PDF while editing. Typst needs network access to download the package on the first build if it is absent from the local cache.

## Speaker notes

Add a `#speaker-note[Your talking points]` block within a slide or immediately after `#title-slide()`. Export a separate notes PDF from inside `presentation/`:

```sh
typst compile --root .. --input notes=true main.typ student-success-notes.pdf
```

The notes PDF contains one page per slide in deck order. The regular slide PDF keeps notes off the slides.

## Person B candidate deck

`candidates.typ` compiles the alternative deck. Its slide content and brief
speaker notes are in `content/candidates.typ`, with candidate IDs shown beside
the figure captions. The original deck still builds from `main.typ`.

Run from the repository root:

```sh
.venv/bin/python -m presentation.plot_candidates
typst compile --root . presentation/candidates.typ presentation/student-success-candidates.pdf
typst compile --root . --input notes=true presentation/candidates.typ presentation/student-success-candidate-notes.pdf
```

The generator rebuilds `assets/candidates/` from the saved results and frozen
training data. A1 and B1 reuse the existing presentation graphics. B4 restyles
the saved decision-region SVG from notebook 04. E1 and E3 use the frozen
training rows. E2 uses the saved out-of-fold probabilities for both models.
No model fits are needed to rebuild the candidate slides.

## Integrated draft

`integration.typ` builds the 14-slide draft. Slides 6–13 are Person B's
analytical section and have provisional speaker notes. The closing slide is
the placeholder for Person C's demonstration. Run from the repository root.

```sh
.venv/bin/python -m presentation.plot_integration
typst compile --root . presentation/integration.typ presentation/student-success-integration-slides.pdf
typst compile --root . --input notes=true --pages 6-13 presentation/integration.typ presentation/student-success-integration-notes.pdf
```

The generator reuses the candidate plotting code to add held-out macro-F1
from [the model comparison](../results/model_comparison.csv) to the forest
matrices and subgroup counts from the frozen training set to the age chart.
[The weighting summary](../results/class_weighting_summary.csv) supplies the
recall and precision comparison. The other charts reuse the original or
candidate SVGs.

The candidate age chart uses 20 or younger versus 21 or older. Age 20 is
the verified median enrollment age among the 3,539 frozen training rows.
Keeping students aged 20 in the younger group gives 2,061 younger and
1,478 older students overall. The semester progress rows exclude students
with zero registered units (110 younger and 38 older). The candidate code
fixes the boundary at 20, and the repository records no original selection
rationale beyond the implementation. The integrated slide retains the
boundary as a descriptive median split.

## Rehearsal

| Speaker | Slides | Time | Spoken words | Question |
| --- | --- | --- | ---: | --- |
| Sahil | 1–5 | 0:00–2:10 | 196 | What can we predict at enrollment and after the first semester? |
| Fabian | 6–10 | 2:10–4:50 | 224 | How well do the models predict outcomes for unseen students? |
| Mohamed | 11–15 | 4:50–8:20 | 285 | Which students are hardest to identify, and what changes when we adjust training or the decision rule? |
| Team | — | 8:20–8:50 | — | Presentation buffer |
| Team | — | 8:50–12:00 | — | Individual Q&A, pending confirmation |

| Slide | Main message | Duration |
| ---: | --- | ---: |
| 1 | The three outcomes at the end of the normal program duration | 0:15 |
| 2 | Predict at enrollment or after the first semester? | 0:20 |
| 3 | Accuracy alone can be misleading | 0:30 |
| 4 | How much do passed units tell us? | 0:20 |
| 5 | Two semester measures recover about 80% of the gain | 0:45 |
| 6 | How we trained and tested the models | 0:30 |
| 7 | How a Random Forest makes a prediction | 0:30 |
| 8 | How deep should the trees grow? | 0:35 |
| 9 | First-semester results add about 14 percentage points of accuracy | 0:25 |
| 10 | Better information can matter more than more training data | 0:40 |
| 11 | Which students does the forest miss? | 0:20 |
| 12 | Does giving smaller classes more weight help? | 0:25 |
| 13 | Higher Enrolled recall comes with trade-offs | 0:40 |
| 14 | About 60% fewer false positives at similar Dropout recall | 0:40 |
| 15 | Conclusion and live demonstration | 1:25 |

The notes contain 705 spoken words, excluding timings and bracketed
cues. The plan allows 6:55 through slide 14 and 1:25 for the demo and
conclusion. Budget 35 seconds on slide 15 for switching to and running the
preloaded app, then about 30 seconds for the example and 20 seconds to close.
The example is the fastest segment at about 110 words per minute. Each
slide before the demo averages at most 108 words per minute.
Rehearse aloud with both handoffs and time the switch to the app and back to
the fallback slide. Allow time to read the learning-curve endpoints on slide
10 and the metric trade-offs on slide 13. Confirm the lecturer's Q&A timing
and check the public app in a signed-out window.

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

## Regenerate slide graphics

From the repository root, use the existing `.venv` with the dependencies in
`requirements.txt` installed.

```sh
.venv/bin/python -m presentation.regenerate_assets
```

The command writes seven SVGs directly to `presentation/assets/` using the
checked-in data, frozen split and result exports. It runs without a display and
requires no notebooks, model fits or downloads. Rebuild the PDFs with the Typst
commands above.

| Slides | Graphic | Source and generation |
| ---: | --- | --- |
| 4 | `approved-units.svg` | Matplotlib box plot from `data/processed/student_success.csv` and the frozen split. As in the EDA notebook, the boxes span the first through third quartiles, whiskers reach the outermost observations within 1.5 IQR, and outlier markers are omitted. |
| 8 | `depth-comparison.svg` | Matplotlib from `results/random_forest_search_first_semester.csv`. |
| 9 | `held-out-accuracy.svg` | Slide version from the test rows of `results/model_comparison.csv`. The standalone, titled chart remains in `figures/`. |
| 10 | `learning-curves.svg` | Matplotlib from five-fold averages computed from `results/learning_curve_accuracy.csv`. |
| 11 | `forest-confusion.svg` | Matplotlib vector cells from `results/random_forest_confusion_matrices.csv`. Percentages and color intensity are normalized within each actual outcome. |
| 12 | `class-weighting-recall.svg` | Matplotlib from `results/class_weighting_summary.csv`. |
| 14 | `fixed-recall-outreach.svg` | Matplotlib from saved forest scores in `results/validation_oof_probabilities.csv`. |
| 2, 3, 5–7, 13, 15 | Timeline, bars, workflows and tables | Native Typst in `content/content.typ` and `layouts/metropolis.typ`. Numerical summaries draw on the training outcome distribution, feature-subset results, frozen split and class-weighting results. |

The deck's external graphics are vector SVGs. Typst renders its native diagrams
and tables as vectors in the PDF.

## Viva

Use the [experiment catalog](../docs/experiment-catalog.md) to trace figures
and claims to their CSVs and methods.

- **Sahil** can review preprocessing, the overlap in academic progress and what the feature-subset refits measure. One-hot encoding gives each program a yes-or-no input and avoids treating program codes as ordered numbers. [EDA notebook](../notebooks/01_person_a_eda.ipynb) · [Logistic Regression feature subsets](../docs/experiment-catalog.md#data-exploration-and-feature-information)
- **Fabian** can review the full depth and leaf-size grid, learning-curve variability, the single Decision Tree comparison, decision regions, ensemble stabilization and permutation importance. A generalization gap compares observed scores. Estimator variance concerns how predictions vary when the training sample changes. In the permutation analysis, correlated features can substitute for each other, and shuffling can create unrealistic combinations with other fields. [Complexity and ensembles](../docs/experiment-catalog.md#model-complexity-and-ensemble-learning) · [Learning curves and fold variability](../docs/evaluation.md#learning-curves) · [Permutation results](../docs/evaluation.md#random-forest-permutation-importance)
- **Mohamed** can review the complete weighting results, full Dropout precision–recall and ROC curves, fixed-capacity outreach, paired correctness transitions and Enrolled error distributions. Forest weights affect both split choices and leaf estimates. Nearly pure leaves are one possible explanation for the forest's small recall response, since reweighting cannot change a pure leaf's proportions at fixed membership. Leaf purity and split changes remain unmeasured. To reach about 80% Dropout recall, the enrollment and first-semester forests used thresholds of 0.22 and 0.28, respectively, selected and evaluated on the same pooled cross-validation predictions. [Class errors, weighting and cutoffs](../docs/experiment-catalog.md#class-errors-training-objectives-and-decision-rules) · [Complete weighting results](../docs/evaluation.md#class-weighting)

For model-selection questions, recall that Logistic Regression settings were
fixed and Random Forest settings were selected by mean validation macro-F1.
The selected first-semester forest had unlimited depth, scoring 0.620
against 0.616 at depth 10 with the other settings held fixed.
The unweighted models were then scored on the frozen holdout, and the
forest pipelines supply the demo through the project's export handoff. Balanced
Logistic Regression's 0.635 is the highest mean first-semester macro-F1 in the
later exploratory weighting CV. Use nested CV for a new selection procedure
or lock a chosen pipeline before assessing it on a fresh cohort.
[Selection protocol](../docs/evaluation.md#what-the-weighting-results-mean-for-model-selection) · [Random Forest handoff](../docs/HANDOFF_PERSON_B.md)
