#import "@preview/touying:0.8.0": themes, config-common, config-info, speaker-note, utils
#import themes.metropolis: metropolis-theme, notes, title-slide as metropolis-title-slide

#let title-slide = metropolis-title-slide.with(config: config-common(freeze-slide-counter: false))

#let diagram-step(body) = block(
  width: 100%,
  fill: rgb("#e7f2ef"),
  inset: 10pt,
  radius: 3pt,
  align(center, body),
)

#let diagram-arrow(body) = text(fill: rgb("#164c42"), weight: "bold", body)

#let feature-timeline(enrollment, semester) = align(center, block(width: 92%, [
  #let accent = rgb("#eb811b")
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1.5em,
    row-gutter: 0.45em,
    text(weight: "bold", fill: rgb("#6a45a0"), enrollment.at(0)),
    text(weight: "bold", fill: rgb("#007267"), semester.at(0)),
    grid.cell(colspan: 2, grid(
      columns: (1fr, auto),
      align: horizon,
      line(length: 100%, stroke: 1.5pt + accent),
      text(fill: accent, weight: "bold")[›],
    )),
    enrollment.at(1),
    semester.at(1),
  )
]))

#let slide-number(self) = if not self.appendix {
  context utils.slide-counter.display() + " / " + utils.last-slide-number
}

#let deck(title: [], subtitle: [], institution: [], body) = {
  let notes-only = sys.inputs.at("notes", default: "false") == "true"
  show: metropolis-theme.with(
    footer-right: slide-number,
    config-common(
      show-only-notes: notes-only,
      notes-fn: notes.with(
        header: self => pad(x: 32pt, y: 16pt, {
          set text(fill: self.colors.neutral-lightest)
          grid(
            columns: (1fr, auto),
            column-gutter: 12pt,
            if self.at("headings", default: ()) == () {
              self.info.title
            } else {
              utils.display-current-heading(depth: self.slide-level)
            },
            slide-number(self),
          )
        }),
        note-setting: note => pad(x: 48pt, {
          set text(size: 20pt)
          set par(leading: 0.5em, spacing: 0.8em)
          note
        }),
        // Keep the hidden slide in the layout so Touying can collect its notes.
        preview-setting: preview => place(hide(preview)),
      ),
    ),
    config-info(title: title, subtitle: subtitle, institution: institution),
  )
  body
}
