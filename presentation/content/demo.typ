#import "../layouts/metropolis.typ": speaker-note, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/fearless-dhbw/student-success-prediction"
#let visuals = "/figures/random_forest/visual_experiments/"

#title-slide(author: [Sahil · Fabian · Mohamed])
#speaker-note[Sahil. Introduce the team and move to the research question. The title and question share 40 seconds.]

== What changes after semester one?

How much do first-semester results improve predictions of recorded degree outcomes?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment and semester-one prediction cutoffs."))
#align(center)[*18 enrollment inputs* → *24 inputs after semester one*]

#speaker-note[0:40 · Sahil. The second cutoff keeps all enrollment inputs and adds six academic measures. Compare the same students at both cutoffs.]

== What outcome are we predicting?

#grid(columns: (3fr, 2fr), gutter: 1em, align: horizon,
  image("/figures/eda/01_outcome_distribution.png", width: 100%, alt: "Training counts: 1,137 Dropout, 635 Enrolled, 1,767 Graduate."),
  [
    *4,424 students* in the UCI dataset.

    Dropout, Enrolled, and Graduate are statuses at the end of the normal program duration.

    The chart shows *3,539 training students*.

    #text(size: 0.65em)[#link("https://doi.org/10.24432/C5MC89")[Realinho et al. (2021), UCI], CC BY 4.0.]
  ],
)

#speaker-note[0:50 · Sahil. The data had no missing cells or duplicate rows. We kept valid zero counts and excluded semester-two results because they are unavailable at both cutoffs. Enrolled is the smallest class, about 18% of the training set.]

== Approved units show an early signal

#align(center, image("../assets/approved-units.png", width: 47%, alt: "Training box plots for approved units. Medians are 2, 5 and 6 for Dropout, Enrolled and Graduate."))
#align(center)[Median approved units · *2 Dropout · 5 Enrolled · 6 Graduate*]

#speaker-note[0:40 · Sahil. The distributions overlap. Approved units are a reason to test first-semester information in the model rather than draw a causal conclusion from the chart.]

== How much do two academic measures add?

#table(
  columns: (2fr, 0.7fr, 1.4fr),
  table.header([*Logistic Regression inputs*], [*Count*], [*Training CV macro-F1*]),
  [Enrollment only], [18], [0.492 ± 0.018],
  [Enrollment + approved units and grade], [20], [0.591 ± 0.008],
  [Enrollment + all semester-one inputs], [24], [0.615 ± 0.009],
)

Approved units and grade added *0.099* macro-F1 over enrollment alone. The full set added another *0.024*.

#speaker-note[0:50 · Sahil. The two fields were predefined. The same fixed classifier and five training folds were used, with preprocessing fitted inside each fold. The values after ± are fold standard deviations. The held-out split was untouched.

  *Handoff to Fabian.* The baseline suggests that semester-one results add useful signal. Fabian will show how we tested that on held-out students and whether a more flexible model helped.
]

== How did we make the comparison fair?

#align(center)[*4,424 validated rows → 3,539 training · 885 held out*]

- One frozen stratified split for all four configurations.
- Five stratified folds on the training set for feature comparison and forest tuning.
- Fit preprocessing within each fold. One-hot encode categories and scale numeric inputs for Logistic Regression.
- Use macro-F1 to give each recorded outcome equal weight.

#speaker-note[0:50 · Fabian. The split and folds use seed 42. Every configuration is evaluated on the same 885 held-out students. Macro-F1 averages the three class F1 scores equally.]

== Deeper trees fit training data much better

#align(center, image(visuals + "complexity_and_generalization.svg", width: 75%, alt: "Training macro-F1 reaches 1.000 at unlimited depth, while validation improves by only 0.004 over depth 10."))

#speaker-note[0:50 · Fabian. Compare a fixed Logistic Regression baseline with a forest tuned on training-fold macro-F1. The selected forest uses 100 trees, unlimited depth, leaf size 1, and half the candidate features per split. At the shown settings, unlimited depth adds only 0.004 validation macro-F1 over depth 10 despite perfect training fit.]

== Both models gain about 0.15 macro-F1

#align(center, image(visuals + "held_out_model_comparison.svg", width: 73%, alt: "Held-out macro-F1 increases from 0.455 to 0.604 for Logistic Regression and from 0.447 to 0.602 for Random Forest."))
#align(center)[#text(size: 0.7em)[
  #table(
    columns: 3,
    inset: (x: 8pt, y: 3pt),
    table.header([*Held-out inputs and model*], [*Dropout precision*], [*Dropout recall*]),
    [Enrollment · Logistic Regression], [0.560], [0.489],
    [Enrollment · Random Forest], [0.525], [0.518],
    [Enrollment + semester one · Logistic Regression], [0.719], [0.722],
    [Enrollment + semester one · Random Forest], [0.699], [0.662],
  )
]]

#speaker-note[1:00 · Fabian. The same 885 students were used each time. Precision asks how many students flagged as Dropout had that recorded outcome. Recall asks how many recorded Dropout students were identified. After semester one, Logistic Regression catches a larger share of Dropout cases despite the close overall macro-F1 scores.]

== Why the demo uses the first-semester forest

- The project required a forest export. First-semester training CV macro-F1 was *0.620* for the tuned forest and *0.615* for fixed Logistic Regression.
- The forest was tuned on those same folds.

#align(center)[*Student inputs → Fitted preprocessing → Random Forest → Predicted outcome*]

#speaker-note[
  0:40 · Fabian. The CV edge is small and may be optimistic because it comes from the folds used for tuning. The exported pipeline packages preprocessing with the classifier.

  *Handoff to Mohamed.* Those aggregate scores are close, but the models miss different students. Mohamed will show where the deployed forest makes mistakes and what the app returns for one example.
]

== The deployed forest often misses Enrolled students

#grid(columns: (1.25fr, 1fr), gutter: 0.8em, align: horizon,
  image("../assets/forest-confusion.svg", width: 100%, alt: "First-semester Random Forest confusion matrix with counts and actual-class percentages."),
  [
    *38 of 159* Enrolled students were identified. The forest predicted Graduate for *66*.

    Of *284* Dropout students, the forest identified *188* and Logistic Regression identified *205*.
  ],
)

#speaker-note[0:55 · Mohamed. Percentages divide by the actual class count. If the predictions were used to prioritize outreach, Dropout cases assigned another label could be overlooked. The dataset lacks individual withdrawal dates, so we cannot tell how much lead time an adviser would have.]

== Thank you & Live demo

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.15em, fill: rgb("#164c42"))[*Live demo · Open Streamlit*] \
  #text(size: 0.8em, link(demo-url)) \
  #text(size: 0.8em)[Choose the Dropout example → change approved units from 0 to 1 → submit.]
]

#table(
  columns: (1fr, 3fr),
  [*Sahil*], [Data preparation, EDA, Logistic Regression and feature-subset analysis],
  [*Fabian*], [Frozen split, metrics, tuning, model comparison and pipeline export],
  [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
)

#text(size: 0.8em)[*GitHub* #link(repo-url)]

#speaker-note[
  1:35 · Mohamed. Point out both links, then switch to signed-out Streamlit.
  Choose the Dropout preset, change approved units from 0 to 1, and submit.
  The preset names the recorded outcome. Read the model's prediction.

  *App unavailable?* Stay on this slide. The same edit locally predicted
  Dropout (72% Dropout, 25% Graduate, 3% Enrolled).

  *Close aloud.* Semester-one results helped both models. The forest still
  misses Dropout cases. Thank everyone and start 3:10 of Q&A from the app
  or this slide if using the fallback.
]
