# Student Success Prediction presentation

## Requirements

- Python 3.11 with the project's [pinned dependencies](../requirements.txt).
- Typst (verified with 0.15.1) and the DejaVu Sans system font. The build uses
  Touying 0.8.0 and needs network access if the package is missing from the
  local Typst cache.

## Source files

Edit the slides and `#speaker-note[...]` blocks in [content/content.typ](content/content.typ).
[main.typ](main.typ) loads the content and [layouts/metropolis.typ](layouts/metropolis.typ)
defines the shared layout. The `plot_*.py` modules generate the SVGs in `assets/`.

## Regenerate and compile

Run from the repository root with the project environment active.

```sh
python -m presentation.regenerate_assets
typst compile --root . presentation/main.typ presentation/student-success-slides.pdf
typst compile --root . --input notes=true --pages 6-13 --no-pdf-tags presentation/main.typ presentation/student-success-notes.pdf
```

The generator rebuilds all nine SVGs from the committed data and results.
The [slides PDF](student-success-slides.pdf) contains all 14 slides. The
[notes PDF](student-success-notes.pdf) contains Person B's notes for slides 6–13.

## Figure sources

| SVG | Input |
| --- | --- |
| `approved-units.svg`, `outcomes-by-progress.svg`, `dropout-by-age-and-progress.svg` | [Processed dataset](../data/processed/student_success.csv) and [frozen split](../data/processed/split_indices.npz). Only training students are used. |
| `held-out-accuracy.svg`, `forest-confusion-comparison.svg` | Held-out rows in the [model comparison](../results/model_comparison.csv) and [Random Forest confusion counts](../results/random_forest_confusion_matrices.csv). Matrix percentages are calculated within each actual outcome. |
| `depth-comparison.svg`, `learning-curves.svg` | [First-semester forest search](../results/random_forest_search_first_semester.csv) and [learning-curve fold scores](../results/learning_curve_accuracy.csv). |
| `class-weighting-recall.svg` | [Class-weighting validation summary](../results/class_weighting_summary.csv). |
| `fixed-recall-outreach.svg` | [Out-of-fold Dropout probabilities](../results/validation_oof_probabilities.csv). Each forest's cutoff is chosen and evaluated on the same pooled predictions at a target of at least 80% recall. |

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
