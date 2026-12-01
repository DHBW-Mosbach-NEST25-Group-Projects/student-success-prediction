#import "../layouts/metropolis.typ": speaker-note, title-slide

#title-slide()

#speaker-note[
  Introduce the DHBW project and explain that the comparison is about when information becomes available.
]

== Research question

How much do first-semester results improve predictions of recorded degree outcomes?

We compare two points in time using the same students and held-out split.

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment features are available at enrollment. First-semester features become available after semester one."))

#speaker-note[
  Walk through the two cutoffs. The second configuration keeps the enrollment features and adds first-semester results.
]

== Recorded student outcomes

#grid(
  columns: (3fr, 2fr),
  gutter: 1em,
  align: horizon,
  image("/figures/eda/01_outcome_distribution.png", width: 100%, alt: "Outcome distribution for dropout, enrolled, and graduate students."),
  [
    *4,424 students* were classified as Dropout, Enrolled, or Graduate at the end of the normal program duration.

    The chart shows the 3,539 students in the training split.
    #text(size: 0.65em)[Source: #link("https://doi.org/10.24432/C5MC89")[UCI dataset, Realinho et al. (2021)], CC BY 4.0.]
  ],
)

#speaker-note[
  Point out that Graduate is the largest group in the training split and Enrolled is the smallest. Explain why performance across all three classes matters.
]

== Experiment design

- Compare Logistic Regression and tuned Random Forest at both feature cutoffs.
- Reuse the same stratified split for all four configurations.
- Fit preprocessing and tune models on training data with cross-validation.
- Compare macro-F1 on the 885 held-out students.

#speaker-note[
  Explain that all four models use the same held-out students. Macro-F1 gives each outcome class equal weight.
]

== Held-out macro-F1

#table(
  columns: (1.2fr, 1fr, 1.15fr),
  table.header([*Model*], [*Enrollment*], [*+ First semester*]),
  [Logistic Regression], [0.455], [0.604],
  [Random Forest], [0.447], [0.602],
)

Both models gained about 0.15 macro-F1 with first-semester features.

#speaker-note[
  Highlight the roughly 0.15 gain for each model. The two models have similar macro-F1 once semester results are available.
]

== Discussion

- First-semester information improved held-out macro-F1 for both models.
- The dataset lacks individual withdrawal dates, so the results cannot establish how much time an adviser would have to act.

#speaker-note[
  Close by distinguishing the recorded degree outcome from the timing of withdrawal. Invite questions about what additional data advisers would need.
]
