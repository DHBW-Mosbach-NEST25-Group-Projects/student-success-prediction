#import "../layouts/metropolis.typ": diagram-arrow, diagram-step, feature-timeline, timed-slide, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/DHBW-Mosbach-NEST25-Group-Projects/student-success-prediction"

#let title = [Student Success Prediction]
#let subtitle = [How much do first-semester results improve predictions?]
#let institution = [DHBW Data Science group project]

#title-slide(
  title: text(size: 34pt, weight: "bold", title),
  subtitle: text(size: 22pt, subtitle),
  author: text(size: 22pt)[Sahil · Fabian · Mohamed],
  institution: text(size: 19pt, institution),
)
== Predict at enrollment or after the first semester?

#feature-timeline(
  ([At enrollment], [
    #text(size: 1.1em)[*Earlier chance to offer support*] \
    Less information \
    #text(size: 0.9em)[Program, age, admission grade]
  ]),
  ([After the first semester], [
    #text(size: 1.1em)[*More predictive information*] \
    Less time to offer support \
    #text(size: 0.9em)[Adds grades and units passed]
  ]),
)
#v(9pt)
#align(center)[How much more accurately can we predict if we wait?]

== Accuracy alone can be misleading

#grid(columns: (1.15fr, 1fr), gutter: 1.6em, align: horizon,
  [
    *Outcomes in the training set*

    #grid(
      columns: (auto, 1fr, auto),
      column-gutter: 10pt,
      row-gutter: 9pt,
      align: horizon,
      [Dropout], rect(width: 64%, height: 15pt, fill: rgb("#b65055")), [32%],
      [Enrolled], rect(width: 36%, height: 15pt, fill: rgb("#b76838")), [18%],
      [Graduate], rect(width: 100%, height: 15pt, fill: rgb("#3e8664")), [50%],
    )
  ],
  [
    *4,424 students* from one higher education institution.

    *49.9% accuracy on the test set* by predicting Graduate for everyone.

    *Macro-F1* averages the three class F1 scores equally.

    #text(size: 0.65em)[#link("https://doi.org/10.24432/C5MC89")[Realinho et al. (2021), UCI], CC BY 4.0.]
  ],
)

== How much do passed units tell us?

#grid(columns: (1.45fr, 1fr), gutter: 1em, align: horizon,
  image("../assets/approved-units.svg", width: 100%, alt: "Training box plots for first-semester units passed. Medians are 2 for Dropout, 5 for Enrolled, and 6 for Graduate. The boxes for Enrolled and Graduate overlap."),
  [
    *Median units passed*

    #grid(columns: (auto, auto), column-gutter: 10pt, row-gutter: 5pt,
      [Dropout], [2],
      [Enrolled], [5],
      [Graduate], [6],
    )
  ],
)

== Two semester measures recover about 80% of the gain

#align(center)[Logistic Regression · Mean validation macro-F1]

#grid(
  columns: (1fr, auto, 1fr, auto, 1fr),
  gutter: 9pt,
  align: horizon,
  diagram-step(inset: 8pt, height: 118pt)[#text(size: 1.65em)[*0.492*] \ #text(size: 18pt)[Enrollment \ inputs only]],
  text(size: 0.82em, diagram-arrow([+0.099 →])),
  diagram-step(inset: 8pt, height: 118pt)[#text(size: 1.65em, fill: rgb("#00685d"))[*0.591*] \ #text(size: 18pt)[Add units passed \ + average grade]],
  text(size: 0.82em, diagram-arrow([+0.024 →])),
  diagram-step(inset: 8pt, height: 118pt)[#text(size: 1.65em)[*0.615*] \ #text(size: 18pt)[Add remaining \ four measures]],
)

#align(center)[Five-fold cross-validation · Same settings for each refit]

== Semester results matter more than model choice

#timed-slide(0, 45)[
#align(center, image("../assets/held-out-accuracy.svg", width: 100%, alt: "Held-out accuracy rises from 57.5% to 71.4% for Logistic Regression and from 56.0% to 70.4% for Random Forest."))
#align(center)[#text(size: 0.85em)[
  *Macro-F1* · Enrollment → First semester \
  Logistic Regression *0.455 → 0.604* · Random Forest *0.447 → 0.602* \
  Chart shows accuracy · Same 885 held-out students in all four comparisons
]]
][
  We compared Logistic Regression with a more flexible Random Forest, using the same training and test students for both prediction moments.

  We tuned the forest using five-fold cross-validation before evaluating the models on the held-out students.

  Interestingly, switching model families barely changes performance. Adding first-semester information, however, improves accuracy by about fourteen percentage points. Macro-F1 shows a similar improvement.

  So what actually limits our predictive performance?
]

== Better information can matter more than more training data

#timed-slide(45, 90)[
#align(center, image("../assets/learning-curves.svg", width: 100%, alt: "Mean training and validation accuracy at five sample sizes for Logistic Regression and Random Forest. The highlighted first-semester validation points at 350 training students exceed the highlighted enrollment points at 2,800 in both panels. The training–validation gap narrows for Logistic Regression but stays large for Random Forest."))
#align(center)[#text(size: 0.85em)[
  Five-fold CV · First semester at *350 students* beats enrollment at *2,800*.
]]
][
  We investigated whether training on more students could compensate for the missing information.

  Look at the highlighted points. With first-semester information, just 350 training students were enough to outperform models trained on 2,800 students using enrollment information alone.

  The Random Forest also achieves almost perfect training accuracy, but its validation accuracy remains considerably lower.

  Together, these results suggest that missing information is a more important limitation here than model capacity or training dataset size.
]

== The forest improves on all three outcomes

#timed-slide(90, 135)[
#align(center, image("../assets/forest-confusion-comparison.svg", width: 100%, alt: "Random Forest confusion matrices. Held-out macro-F1 is 0.447 at enrollment and 0.602 after the first semester. Recall rises from 52% to 66% for Dropout, from 10% to 24% for Enrolled, and from 75% to 90% for Graduate."))
#align(center)[#text(size: 0.84em)[
  Random Forest · 885 held-out students · Percent within each actual outcome \
  *Enrolled remains the hardest to identify.*
]]
][
  However, these overall metrics hide considerable differences between the three outcomes.

  The diagonal of each matrix shows the proportion of each outcome correctly identified.

  All three improve with first-semester information. We can now identify around ninety percent of graduates, but only around a quarter of students who remain enrolled.

  Why is continued enrollment so difficult to predict? Let's look directly at the data.
]

== Early progress separates Dropout and Graduate most clearly

#timed-slide(135, 175)[
#align(center, image("../assets/outcomes-by-progress.svg", width: 100%, alt: "Training outcome shares by fraction of registered units passed. Dropout dominates among students passing none or less than half. Graduation dominates among those passing all. All three outcomes are common among students passing at least half but fewer than all."))
#align(center)[#text(size: 0.84em)[
  First-semester units passed as a share of units registered · 3,539 training students \
  *Enrolled students appear across the range of early progress.*
]]
][
  Among students who passed no units, ninety-one percent dropped out. Among those who passed everything, eighty percent graduated.

  Students who remain enrolled, however, appear across the entire range of academic performance. There is no group here in which continued enrollment is the most common outcome.

  This overlap helps us understand why even our more complex model struggles to distinguish them.
]

== The dropout gap by age shrinks when students pass all units

#timed-slide(175, 220)[
#align(center, image("../assets/dropout-by-age-and-progress.svg", width: 100%, alt: "Dropout rates for ages 20 and under versus 21 and above are 21% versus 47% overall, 85% versus 94% for students who passed none, 24% versus 49% for those who passed some, and 8% versus 11% for those who passed all. Each row gives the younger and older sample sizes."))
#align(center)[#text(size: 0.84em)[
  3,539 training students · Counts younger / older · Progress groups require registration
]]
][
  First-semester results also change how we interpret information that was already available at enrollment.

  For example, older students have a considerably higher dropout rate overall.

  But among students who passed all their units, dropout is uncommon in both age groups.

  This is an observed association, not a causal conclusion. It illustrates how additional information can put existing student characteristics into perspective.

  We've seen how much prediction quality improves and where its limitations remain. Mohamed will now demonstrate how we can interact with these models.
]

== How we Connected the Models

#grid(
  columns: (1fr, 1fr),
  gutter: 1.4em,
  diagram-step(inset: (x: 10pt, y: 17pt))[
    #text(size: 0.85em)[*One Streamlit app for both models*] \
    Logistic Regression \
    Random Forest
  ],
  diagram-step(inset: (x: 10pt, y: 17pt))[
    #text(size: 0.85em)[*Two input setups*] \
    Enrollment only (18 features) \
    First semester (24 features)
  ],
)

*Prediction and verification*

#set list(spacing: 8pt)
- Load model + metadata from artifacts
- Match input order and data types before prediction
- Run `predict` and `predict_proba`
- Checked results with parity script and tests

== Technology Used

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 1.4em,
  row-gutter: 10pt,
  [*Web app*], [*Models*], [*Data and checks*],
  [Streamlit for the web app UI],
  [scikit-learn for model pipelines],
  [pandas + numpy for data handling],
  [Altair for charts],
  [joblib to load saved models],
  [pytest + Streamlit testing for checks],
)

== Conclusion and live demonstration

#set list(spacing: 8pt)
#text(size: 1.1em)[
  - *First-semester results gave the largest gains* in our tests.
  - *More complex models* can still struggle on new students.
  - *Class weights and thresholds* affect who we identify correctly.
]

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(fill: rgb("#164c42"))[*Live demo → See one student's prediction at both times*] \
  #text(size: 0.8em, link(demo-url))
]

#text(size: 0.8em)[
  *Team contributions*
  #table(
    columns: (auto, 1fr),
    inset: (x: 7pt, y: 4pt),
    stroke: (x, y) => if y < 2 { (bottom: 0.5pt + rgb("#cfdedb")) },
    [*Sahil*], [Data preparation, exploration, Logistic Regression and feature-subset analysis],
    [*Fabian*], [Train–test split, metrics, forest tuning, model comparison and model export],
    [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
  )
  *GitHub* #link(repo-url)
]
