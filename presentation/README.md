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
| Sahil | 1–5 | 0:00–2:40 | Prediction timing, data, metric and feature comparison |
| Fabian | 6–9 | 2:40–5:45 | Fair evaluation, tree depth, held-out accuracy and learning curves |
| Mohamed | 10–12 | 5:45–8:50 | Class errors, dropout thresholds and live demo |
| Team | — | 8:50–12:00 | Individual Q&A |

Rehearse both handoffs and allow 1:25 for the demo and conclusion. Verify the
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

From the repository root, run `python presentation/plot_fixed_recall.py` to
regenerate the slide's stacked bars from the saved training out-of-fold scores.

- Sahil can revisit the [EDA](../notebooks/01_person_a_eda.ipynb) and the [Logistic Regression feature subsets](../docs/evaluation.md#predefined-logistic-regression-feature-subsets).
- Fabian can revisit the [single Decision Tree and Random Forest comparison](../notebooks/04_person_b_visual_experiments.ipynb), [ensemble stabilization, academic-feature paths and leaf-size experiments](../docs/evaluation.md#depth-minimum-leaf-size-and-ensembles), and the [held-out macro-F1 figure](../figures/random_forest/visual_experiments/held_out_model_comparison.svg).
- Mohamed can revisit the [precision–recall and ROC curves and fixed-capacity comparison](../docs/evaluation.md#dropout-ranking-for-hypothetical-student-support), [paired correctness transitions](../docs/evaluation.md#what-changed-for-individual-students) and [Enrolled error distributions](../docs/evaluation.md#early-academic-profiles-in-enrolled-errors).
