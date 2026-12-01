#import "../layouts/metropolis.typ": speaker-note, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/fearless-dhbw/student-success-prediction"
#let visuals = "/figures/random_forest/visual_experiments/"

#let title = [Student Success Prediction]
#let subtitle = [What changes after the first semester?]
#let institution = [DHBW Data Science group project]

#title-slide(
  title: text(size: 34pt, weight: "bold", title),
  subtitle: text(size: 24pt, subtitle),
  author: text(size: 22pt)[Sahil · Fabian · Mohamed],
  institution: text(size: 19pt, institution),
)
#speaker-note[
  *Sahil · 0:00–0:10 (0:10)*

  Hi everyone. I'm Sahil, and I'm presenting with Fabian and Mohamed. We looked at what the first semester adds to our ability to predict student outcomes.
]

== What changes after semester one?

How much do first-semester results improve predictions of recorded degree outcomes?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment and semester-one prediction cutoffs."))
#align(center)[*18 enrollment inputs* → *24 inputs after semester one*]

#speaker-note[
  *Sahil · 0:10–0:40 (0:30)*

  Imagine making a prediction on the day a student enrolls. We have 18 inputs at that point. By the end of semester one, we have six more, including grades and the number of units the student passed. We compare those two moments using the same students.
]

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

#speaker-note[
  *Sahil · 0:40–1:30 (0:50)*

  We have records for 4,424 students. The outcome tells us whether they had dropped out, graduated, or were still enrolled at the end of the normal program duration. Enrolled is the smallest group in our training set, at about 18 percent. We found no missing entries or duplicate rows. We kept real zeros, like a student passing zero units, and left out second-semester results because they weren't available at either prediction point.
]

== Approved units show an early signal

#align(center, image("../assets/approved-units.png", width: 47%, alt: "Training box plots for approved units. Medians are 2, 5 and 6 for Dropout, Enrolled and Graduate."))
#align(center)[Median approved units · *2 Dropout · 5 Enrolled · 6 Graduate*]

#speaker-note[
  *Sahil · 1:30–2:10 (0:40)*

  Look at the number of units students passed. The median was two for students who dropped out, five for students who were still enrolled, and six for graduates. The groups overlap, so a student's unit count alone doesn't tell us their outcome. It did give us a good reason to test whether those results help the model.
]

== How much do two academic measures add?

#table(
  columns: (2fr, 0.7fr, 1.4fr),
  table.header([*Logistic Regression inputs*], [*Count*], [*Training CV macro-F1*]),
  [Enrollment only], [18], [0.492 ± 0.018],
  [Enrollment + approved units and grade], [20], [0.591 ± 0.008],
  [Enrollment + all semester-one inputs], [24], [0.615 ± 0.009],
)

Approved units and grade added *0.099* macro-F1 over enrollment alone. The full set added another *0.024*.

#speaker-note[
  *Sahil · 2:10–3:00 (0:50)*

  We chose approved units and grade up front. With the same Logistic Regression model and training folds, adding those two fields raised macro-F1 from 0.492 to 0.591. Adding all six semester-one measures took it to 0.615. Most of the gain came from those first two measures. Fabian, how did that hold up on students the models hadn't seen?
]

== How did we make the comparison fair?

#align(center)[*4,424 validated rows → 3,539 training · 885 held out*]

- One frozen stratified split for all four configurations.
- Five stratified folds on the training set for feature comparison and forest tuning.
- Fit preprocessing within each fold. One-hot encode categories and scale numeric inputs for Logistic Regression.
- Use macro-F1 to give each recorded outcome equal weight.

#speaker-note[
  *Fabian · 3:00–3:50 (0:50)*

  We set aside the same 885 students for all four comparisons. Within each training fold, we fitted preprocessing using only the rows assigned to training. We scored the predictions with macro-F1, which gives each outcome equal weight. That way, the smaller Enrolled group counts just as much as Graduate.
]

== Deeper trees fit training data much better

#align(center, image(visuals + "complexity_and_generalization.svg", width: 75%, alt: "Training macro-F1 reaches 1.000 at unlimited depth, while validation improves by only 0.004 over depth 10."))

#speaker-note[
  *Fabian · 3:50–4:40 (0:50)*

  We tuned the forest on the five training folds. Look at what happens when we let the trees grow beyond depth ten. The training score reaches one, but the validation score improves by only four thousandths. The deeper trees fit the examples they'd seen much better, with very little extra benefit on validation.
]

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

#speaker-note[
  *Fabian · 4:40–5:40 (1:00)*

  On the held-out students, both models gained about 0.15 macro-F1 when we added semester-one results. With those results the overall scores were almost tied. If our priority is finding students who dropped out, though, Logistic Regression caught about 72 percent of those cases and the forest caught about 66 percent.
]

== Why the demo uses the first-semester forest

- The project required a forest export. First-semester training CV macro-F1 was *0.620* for the tuned forest and *0.615* for fixed Logistic Regression.
- The forest was tuned on those same folds.

#align(center)[*Student inputs → Fitted preprocessing → Random Forest → Predicted outcome*]

#speaker-note[
  *Fabian · 5:40–6:20 (0:40)*

  The project called for a forest export, so that's what powers the demo. The forest had a small cross-validation edge, but those were also the folds we tuned it on. We exported preprocessing with the model so the app applies the same transformations. Mohamed, can you show where the forest gets it wrong and what a prediction looks like?
]

== The deployed forest often misses Enrolled students

#grid(columns: (1.25fr, 1fr), gutter: 0.8em, align: horizon,
  image("../assets/forest-confusion.svg", width: 100%, alt: "First-semester Random Forest confusion matrix with counts and actual-class percentages."),
  [
    *38 of 159* Enrolled students were identified. The forest predicted Graduate for *66*.

    Of *284* Dropout students, the forest identified *188* and Logistic Regression identified *205*.
  ],
)

#speaker-note[
  *Mohamed · 6:20–7:15 (0:55)*

  Look at the Enrolled row. The forest got 38 of those 159 students right and called 66 of them graduates. It also missed 96 students who actually dropped out. An adviser using these predictions to prioritize outreach could overlook those students. We don't have individual withdrawal dates, so we can't say how much time an adviser would have to act.
]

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
  *Mohamed · 7:15–8:50 (1:35)*

  Both links are here. Let's open Streamlit. I'll use the Dropout example. That's the recorded outcome. I'll change approved units from zero to one and submit.

  _[Read the prediction and probabilities.]_

  Semester-one results helped both models. The forest still misses some Dropout cases. Thanks for listening. We're happy to take questions.

  *Q&A · 8:50–12:00 (3:10)*
]
