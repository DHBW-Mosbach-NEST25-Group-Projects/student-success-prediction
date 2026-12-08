#let candidate-figure(id, asset, alt, caption, width: 100%) = block(width: 100%)[
  #align(center, image("../assets/" + asset, width: width, alt: alt))
  #v(3pt)
  #grid(
    columns: (1fr, auto, 1fr),
    [],
    align(center, text(size: 16pt, caption)),
    align(right, box(text(size: 12pt, fill: rgb("#53636c"), id))),
  )
]
