#import "../layouts/metropolis.typ": appendix, speaker-note, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/fearless-dhbw/student-success-prediction"
#let visuals = "/figures/random_forest/visual_experiments/"

#title-slide()
#speaker-note[Introduce the question during the opening slide's 40 seconds.]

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

#speaker-note[0:45 · Sahil. Enrolled is the smallest class at about 18% of the training set. Macro-F1 averages the three class F1 scores equally.]

== How did we keep the comparison fair?

#align(center)[*4,424 validated rows → 3,539 training · 885 held out*]

- One stratified split for all four configurations. Five-fold stratified CV on training data.
- Zero missing cells or duplicate rows. Valid zero unit counts were retained.
- One-hot encode categories and scale numeric inputs for Logistic Regression inside the folds.
- Exclude the target, semester-two results, and fields with uncertain timing.

#speaker-note[0:55 · Sahil. The split and folds use seed 42. For example, payment and debtor status could change after enrollment. Preprocessing learns only from the fitting portion of a fold.]

== Approved units show an early signal

#align(center, image("../assets/approved-units.png", width: 47%, alt: "Training box plots for approved units. Medians are 2, 5 and 6 for Dropout, Enrolled and Graduate."))
#align(center)[Median approved units · *2 Dropout · 5 Enrolled · 6 Graduate*]

#speaker-note[0:40 · Sahil. The distributions overlap. Approved units are a reason to test first-semester information in the model rather than draw a causal conclusion from the chart.]

== Deeper trees fit training data much better

#align(center, image(visuals + "complexity_and_generalization.svg", width: 75%, alt: "Training macro-F1 reaches 1.000 at unlimited depth, while validation improves by only 0.004 over depth 10."))

#speaker-note[0:55 · Fabian. Compare a fixed Logistic Regression baseline with a forest tuned on training-fold macro-F1. The selected forest uses 100 trees, unlimited depth, leaf size 1, and half the candidate features per split. At the shown settings, unlimited depth adds only 0.004 validation macro-F1 over depth 10 despite perfect training fit.]

== Two academic inputs retain much of the signal

#table(
  columns: (2fr, 0.7fr, 1.4fr),
  table.header([*Logistic Regression inputs*], [*Count*], [*CV macro-F1*]),
  [Enrollment + approved units and grade], [20], [0.591 ± 0.008],
  [Enrollment + all semester-one inputs], [24], [0.615 ± 0.009],
)

The full set improved training CV macro-F1 by *0.024*.

#speaker-note[0:45 · Sahil. The two fields were predefined. The same fixed classifier and five training folds were used, with preprocessing fitted inside each fold. The values after ± are fold standard deviations. The held-out split was untouched.]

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

#speaker-note[0:55 · Fabian. The same 885 students were used each time. Precision asks how many students flagged as Dropout had that recorded outcome. Recall asks how many recorded Dropout students were identified.]

== The deployed forest often misses Enrolled students

#grid(columns: (1.25fr, 1fr), gutter: 0.8em, align: horizon,
  image("../assets/forest-confusion.svg", width: 100%, alt: "First-semester Random Forest confusion matrix with counts and actual-class percentages."),
  [
    *38 of 159* Enrolled students were identified. The forest predicted Graduate for *66*.

    Of *284* Dropout students, the forest identified *188* and Logistic Regression identified *205*.
  ],
)

#speaker-note[0:55 · Mohamed. Percentages divide by the actual class count. If the predictions were used to prioritize outreach, Dropout cases assigned another label could be overlooked. Similar macro-F1 can coexist with different errors.]

== Why the demo uses the first-semester forest

- The project required a forest export. First-semester training CV macro-F1 was *0.620* for the tuned forest and *0.615* for fixed Logistic Regression.
- Held-out macro-F1 was close for the two models.
- The dataset has no individual withdrawal dates. We cannot estimate how much lead time an adviser would have.

#speaker-note[0:45 · Fabian. The forest's CV advantage is small and tuning used the same folds. The serialized pipeline packages preprocessing and the model. The retrospective outcome says nothing about when an intervention could happen.]

== Live prediction

#link(demo-url)[*Open the public Streamlit app*]

1. Choose the Dropout example.
2. Increase first-semester approved units by one.
3. Submit and read the model output.

#speaker-note[1:10 · Mohamed. Start with a signed-out window. The preset's name comes from the record; the prediction comes from the fitted pipeline after the input edit. The label may stay the same. If the app is unavailable, show the demo fallback.]

== Who built what?

#table(
  columns: (1fr, 3fr),
  [*Sahil Panicker*], [Data preparation, EDA, Logistic Regression and feature-subset analysis],
  [*Fabian*], [Frozen split, metrics, tuning, model comparison and pipeline export],
  [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
)

#link(repo-url)[GitHub repository] · #link(demo-url)[Public demo]

#speaker-note[0:25 · Introduce the handoff to individual Q&A. Sahil covers feature timing and the baseline. Fabian covers split and tuning. Mohamed covers inference and errors.]

== Thank you

#link(repo-url)[Code, data and reproducible commands] · #link(demo-url)[Public demo]

#speaker-note[Reserve 3:10 for individual Q&A. The following slides are available during questions.]

#show: appendix

== Backup · Individual predictions changed in both directions

#align(center, image(visuals + "student_correctness_transitions.svg", width: 95%, alt: "The forest gained 182 correct classifications and lost 55 when adding first-semester inputs."))

#speaker-note[These are paired correctness transitions on the same held-out students. They measure changes in the count of correct classifications.]

== Backup · Enrollment patterns

#grid(columns: (1fr, 1fr), gutter: 0.5em, align: horizon,
  image("/figures/eda/02_enrollment_characteristics.png", width: 100%, alt: "Age and admission grade by recorded outcome."),
  image("/figures/eda/03_course_outcome_composition.png", width: 100%, alt: "Recorded outcome composition by course code."),
)

#speaker-note[Both charts describe training data. Discuss overlap or the variation across course codes if asked.]

== Backup · Logistic Regression errors

#align(center, image("/figures/logistic_regression/confusion_matrix_first_semester.png", width: 53%, alt: "First-semester Logistic Regression confusion matrix."))

#speaker-note[Use this slide if asked how baseline errors differ from those of the deployed forest.]

== Demo fallback · Dropout example

Approved units in semester one · *0 → 1*

*Predicted outcome · Dropout*

#table(
  columns: (1.3fr, 1fr),
  table.header([*Recorded outcome class*], [*Model probability*]),
  [Dropout], [72%],
  [Graduate], [25%],
  [Enrolled], [3%],
)

#speaker-note[Show this if the public app is unavailable. These values come from the exported forest after applying the demo edit to the app's Dropout preset, dataset row 0. The probabilities are model outputs and have not been calibrated.]
