#import "@preview/touying:0.8.0": themes, config-info
#import themes.metropolis: metropolis-theme, title-slide

#let deck(title: [], subtitle: [], institution: [], body) = {
  show: metropolis-theme.with(
    config-info(title: title, subtitle: subtitle, institution: institution),
  )
  body
}
