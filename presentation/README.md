# Student Success Prediction presentation

## Requirements

- Python 3.11 with the project's [pinned dependencies](../requirements.txt).
- Typst (verified with 0.15.1) and the DejaVu Sans system font. The build uses
  Touying 0.8.0 and needs network access if the package is missing from the
  local Typst cache.

## Source files

Edit the slides and speaker notes in [content/content.typ](content/content.typ).
Person B's `#timed-slide` blocks use start and stop times in seconds from the
beginning of that section. The timing appears only in the speaker notes.
[main.typ](main.typ) loads the content and [layouts/metropolis.typ](layouts/metropolis.typ)
defines the shared layout. The `plot_*.py` modules generate the SVGs in `assets/`.

## Regenerate and compile

Run from presentation:

```sh
PYTHONPATH=.. ../.venv/bin/python -m presentation.regenerate_assets
typst compile main.typ student-success-slides.pdf
typst compile --input notes=true --pages 6-10 --no-pdf-tags main.typ student-success-notes.pdf
```

The generator rebuilds all six SVGs from the committed data and results.
The [slides PDF](student-success-slides.pdf) contains 11 slides, including
Person C's conclusion and demo placeholder. The 12-slide limit leaves room
for one more slide. The [notes PDF](student-success-notes.pdf) contains
Person B's notes for slides 6–10, timed to 3:40.

## Figure sources

| SVG | Input |
| --- | --- |
| `approved-units.svg`, `outcomes-by-progress.svg`, `dropout-by-age-and-progress.svg` | [Processed dataset](../data/processed/student_success.csv) and [frozen split](../data/processed/split_indices.npz). Only training students are used. |
| `held-out-accuracy.svg`, `forest-confusion-comparison.svg` | Held-out rows in the [model comparison](../results/model_comparison.csv) and [Random Forest confusion counts](../results/random_forest_confusion_matrices.csv). Matrix percentages are calculated within each actual outcome. |
| `learning-curves.svg` | [Learning-curve fold scores](../results/learning_curve_accuracy.csv). |

The age chart uses a descriptive split at 20, the median enrollment age among
the 3,539 frozen training students. The younger group includes students aged 20.
The overall row includes all training students. The progress rows require at
least one registered first-semester unit and group students by whether they
passed none, some (at least one but fewer than all), or all of their registered
units. The age-group comparisons are descriptive associations.

The approved-units box plot uses quartile boxes and 1.5 IQR whiskers, with
outlier markers omitted. See the [experiment catalog](../docs/experiment-catalog.md)
for the analytical methods, including the
[feature-subset results](../results/logistic_regression_feature_subset_summary.csv)
used in the slides.
