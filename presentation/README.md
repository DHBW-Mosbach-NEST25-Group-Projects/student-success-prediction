# Student Success Prediction slides

The demo uses the defaults from [Touying Metropolis](https://touying-typ.github.io/docs/themes/metropolis).

- `main.typ` sets the deck metadata and includes the slide content.
- `content/demo.typ` contains the slides in order. Add a slide with a new `== Slide title` heading followed by its content.
- `layouts/metropolis.typ` imports the pinned Touying package and applies the theme.
- `assets/` holds presentation-specific graphics. The outcome chart is shared with the project's `figures/eda/` directory.

From inside `presentation/`, run:

```sh
typst compile --root .. main.typ student-success-demo.pdf
```

The PDF is written to `presentation/student-success-demo.pdf`. The `--root ..` flag lets Typst read the shared outcome chart in the repository's `figures/` directory.

Replace `compile` with `watch` to rebuild the same PDF while editing. Typst needs network access to download the package on the first build if it is absent from the local cache.
