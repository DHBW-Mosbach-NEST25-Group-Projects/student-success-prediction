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

Allow 8:50 for the presentation and live demo, then 3:10 for individual Q&A.
Open the public app signed out. Submit the Enrolled preset as shown, then set
first-semester approved units to 4 and submit again. The speaker notes include
the expected output from the checked-in model. Rehearse both submissions and
the two presenter handoffs against the notes' time ranges.
