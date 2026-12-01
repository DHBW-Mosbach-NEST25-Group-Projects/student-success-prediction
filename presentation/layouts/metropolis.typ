#import "@preview/touying:0.8.0": themes, config-common, config-info, speaker-note, utils
#import themes.metropolis: metropolis-theme, notes, title-slide

#let deck(title: [], subtitle: [], institution: [], body) = {
  let notes-only = sys.inputs.at("notes", default: "false") == "true"
  show: metropolis-theme.with(
    config-common(
      show-only-notes: notes-only,
      notes-fn: notes.with(
        header: self => pad(x: 32pt, y: 16pt, text(
          fill: self.colors.neutral-lightest,
          if self.at("headings", default: ()) == () {
            self.info.title
          } else {
            utils.display-current-heading(depth: self.slide-level)
          },
        )),
        // Keep the hidden slide in the layout so Touying can collect its notes.
        preview-setting: preview => place(hide(preview)),
      ),
    ),
    config-info(title: title, subtitle: subtitle, institution: institution),
  )
  body
}
