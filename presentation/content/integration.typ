#import "../layouts/metropolis.typ": diagram-arrow, diagram-step, feature-timeline, speaker-note, title-slide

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

#align(center, image("../assets/held-out-accuracy.svg", width: 100%, alt: "Held-out accuracy rises from 57.5% to 71.4% for Logistic Regression and from 56.0% to 70.4% for Random Forest."))
#align(center)[#text(size: 0.85em)[
  *Macro-F1* · Enrollment → First semester \
  Logistic Regression *0.455 → 0.604* · Random Forest *0.447 → 0.602* \
  Chart shows accuracy · Same 885 held-out students in all four comparisons
]]

#speaker-note[
  The feature-subset comparison used cross-validation. Here, we score the two unweighted models on the same students held back from training, once with enrollment inputs and once with first-semester inputs. Both models gain much more from the added information than we gain by switching model families at either point. Macro-F1 tells a similar story when all three outcomes count equally.

  The forest's depth comparison shows what extra flexibility changed during validation.
]

== Beyond depth 10, validation barely improves

#align(center, image("../assets/depth-comparison.svg", width: 88%, alt: "At maximum depth 5, 10 and unlimited, mean training macro-F1 is 0.617, 0.888 and 1.000, while mean validation macro-F1 is 0.572, 0.616 and 0.620. From depth 10 to unlimited, validation gains only 0.004."))
#align(center)[#text(size: 0.84em)[
  First-semester Random Forest · Five-fold cross-validation · Other settings fixed
]]

#speaker-note[
  Follow the lines from depth 10 to unlimited depth. The forest fits the students in its training folds almost perfectly, while the improvement on the validation folds is small. Unlimited depth had the highest mean validation macro-F1 in the search. The gap shows why we use validation performance to choose settings.

  The learning curves show how the training and validation scores respond when we change the number of training students.
]

== Better information can matter more than more training data

#align(center, image("../assets/learning-curves.svg", width: 100%, alt: "Mean training and validation accuracy at five sample sizes for Logistic Regression and Random Forest. The highlighted first-semester validation points at 350 training students exceed the highlighted enrollment points at 2,800 in both panels. The training–validation gap narrows for Logistic Regression but stays large for Random Forest."))
#align(center)[#text(size: 0.85em)[
  Five-fold CV · First semester at *350 students* beats enrollment at *2,800*.
]]

#speaker-note[
  Compare the ringed dots. With fixed settings, both models scored higher on validation using first-semester data from 350 training students per fold than using enrollment data from 2,800. As the training sample grows, Logistic Regression's training and validation scores move closer. The forest still shows a wide gap.

  Those curves average accuracy across outcomes. Back on the held-out split, the confusion matrices show which students the forest recognizes.
]

== The forest improves on all three outcomes

#align(center, image("../assets/integration/forest-confusion-comparison.svg", width: 100%, alt: "Random Forest confusion matrices. Held-out macro-F1 is 0.447 at enrollment and 0.602 after the first semester. Recall rises from 52% to 66% for Dropout, from 10% to 24% for Enrolled, and from 75% to 90% for Graduate."))
#align(center)[#text(size: 0.84em)[
  Random Forest · 885 held-out students · Percent within each actual outcome \
  *Enrolled remains the hardest to identify.*
]]

#speaker-note[
  Each row starts with the student's recorded outcome. The outlined diagonal shows the share correctly identified within that group. All three diagonal values improve with semester results. Even then, the forest identifies only about one in four Enrolled students and most often mistakes them for Graduates.

  We can see why early progress offers limited separation for Enrolled students by looking directly at the outcomes in the training data.
]

== Early progress separates Dropout and Graduate most clearly

#align(center, image("../assets/candidates/e1.svg", width: 100%, alt: "Training outcome shares by fraction of registered units passed. Dropout dominates among students passing none or less than half. Graduation dominates among those passing all. All three outcomes are common among students passing at least half but fewer than all."))
#align(center)[#text(size: 0.84em)[
  First-semester units passed as a share of units registered · 3,539 training students \
  *Enrolled students appear across the range of early progress.*
]]

#speaker-note[
  These bars describe the recorded outcomes in the training set. Dropout dominates at low pass shares and Graduate dominates among students who pass everything. Enrolled students appear across the range, and most fall in the group that passed at least half but fewer than all. That group includes substantial numbers of all three outcomes, so a similar level of progress can precede different outcomes.

  The next chart looks at how the observed dropout rates by enrollment age vary across these progress groups.
]

== The dropout gap by age shrinks when students pass all units

#align(center, image("../assets/integration/age-and-progress.svg", width: 100%, alt: "Dropout rates for ages 20 and under versus 21 and above are 21% versus 47% overall, 85% versus 94% for students who passed none, 24% versus 49% for those who passed some, and 8% versus 11% for those who passed all. Each row gives the younger and older sample sizes."))
#align(center)[#text(size: 0.84em)[
  3,539 training students · Counts younger / older · Progress groups require registration
]]

#speaker-note[
  The age groups use the candidate's boundary at 20, which is the median enrollment age in the frozen training set. Across all training students, the older group dropped out more often. The gap varies with observed progress. It remains large for students who passed some units, while dropout was uncommon in both age groups among those who passed everything.

  These are descriptive comparisons within one dataset. The groups can differ in other ways, so read the rates as associations. Given the overlap we've seen, the next slide asks how much changing the model's training objective shifts who it identifies.
]

== Class weighting lifts Enrolled recall mainly in Logistic Regression

#align(center)[*Enrolled recall*]
#align(center, image("../assets/class-weighting-recall.svg", width: 68%, alt: "With balanced training, mean Enrolled recall rises from 25.0% to 50.6% for Logistic Regression and from 25.0% to 25.5% for Random Forest."))
#align(center)[#text(size: 0.88em)[
  *Logistic Regression trade-off* · Enrolled precision falls from 48.2% to 37.9%.
]]
#align(center)[#text(size: 0.84em)[First-semester inputs · Exploratory five-fold cross-validation]]

#speaker-note[
  Balanced weights give examples from smaller classes more influence during training. Logistic Regression finds many more of the students recorded as Enrolled, while the forest's recall barely moves. Logistic Regression also labels more students from other groups as Enrolled. As a result, a smaller share of its Enrolled predictions are correct.

  This comparison uses validation folds. The earlier held-out results use unweighted models. We can also change who gets flagged by adjusting the threshold on an existing model's score.
]

== About 60% fewer false positives at similar Dropout recall

#align(center)[#text(size: 0.88em)[Random Forest · Illustrative 80% Dropout recall target]]
#align(center, image("../assets/fixed-recall-outreach.svg", width: 99%, alt: "Enrollment: 914 eventual dropouts and 1,248 other students flagged, 42.3% precision and 80.4% recall. First semester: 913 eventual dropouts and 501 other students flagged, 64.6% precision and 80.3% recall."))
#align(center)[#text(size: 0.9em)[
  Exploratory pooled CV · 3,539 training students \
  Thresholds chosen and evaluated on the same predictions
]]

#speaker-note[
  Suppose an adviser wanted a list that captures about four out of five eventual dropouts. We use each forest's Dropout score and choose a cutoff to reach that recall. Both lists capture nearly the same number of eventual dropouts. The semester model includes far fewer other students, making the list shorter at similar recall.

  We chose and evaluated both cutoffs on the same pooled cross-validation predictions, so this illustrates the trade-off within those predictions. The Streamlit demonstration can bring the comparison down to one student's model scores at the two prediction times.
]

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
