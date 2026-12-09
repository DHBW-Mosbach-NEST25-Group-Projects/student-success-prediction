#import "@preview/touying:0.8.0": themes, config-common, config-info, config-store, speaker-note, touying-set-config, utils
#import themes.metropolis: metropolis-theme, notes, title-slide as metropolis-title-slide

#let title-slide = metropolis-title-slide.with(config: config-common(freeze-slide-counter: false))

#let diagram-step(inset: 10pt, height: auto, body) = block(
  width: 100%,
  height: height,
  fill: rgb("#e7f2ef"),
  inset: inset,
  radius: 3pt,
  align(center + horizon, body),
)

#let diagram-arrow(body) = text(fill: rgb("#164c42"), weight: "bold", body)

#let feature-timeline(enrollment, semester) = align(center, block(width: 100%, [
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1.4em,
    row-gutter: 0.85em,
    text(size: 1.1em, weight: "bold", fill: rgb("#6a45a0"), enrollment.at(0)),
    text(size: 1.1em, weight: "bold", fill: rgb("#00685d"), semester.at(0)),
    grid.cell(colspan: 2, grid(
      columns: (1fr, auto),
      align: horizon,
      line(length: 100%, stroke: 1.5pt + rgb("#23373b")),
      text(fill: rgb("#23373b"), weight: "bold")[›],
    )),
    diagram-step(inset: (x: 10pt, y: 17pt), enrollment.at(1)),
    diagram-step(inset: (x: 10pt, y: 17pt), semester.at(1)),
  )
]))

#let slide-number(self) = if not self.appendix {
  context utils.slide-counter.display() + " / " + utils.last-slide-number
}

#let timed-slide(start, stop, body, note) = {
  let timestamp(seconds) = {
    let minutes = str(calc.quo(seconds, 60))
    let remainder = ("0" + str(calc.rem(seconds, 60))).slice(-2)
    minutes + ":" + remainder
  }
  let start-time = timestamp(start)
  let stop-time = timestamp(stop)
  let duration = str(stop - start) + "s"
  let footer = text(size: 11pt, fill: rgb("#4d6265"))[Start #start-time · Stop #stop-time · Duration #duration]
  touying-set-config(config-store(footer: footer), body + speaker-note[
    #set smartquote(enabled: false)
    *#start-time–#stop-time · #duration*

    #note
  ])
}

#let deck(title: [], subtitle: [], institution: [], body) = {
  let notes-only = sys.inputs.at("notes", default: "false") == "true"
  set text(font: "DejaVu Sans")
  show: metropolis-theme.with(
    footer-right: slide-number,
    config-common(
      show-strong-with-alert: false,
      show-only-notes: notes-only,
      notes-fn: notes.with(
        header: self => pad(x: 32pt, y: 16pt, {
          set text(size: 18pt, fill: self.colors.neutral-lightest)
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
          set text(size: 18pt)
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
