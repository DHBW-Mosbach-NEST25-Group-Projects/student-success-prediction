#import "../layouts/metropolis.typ": diagram-arrow, diagram-step, speaker-note, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/DHBW-Mosbach-NEST25-Group-Projects/student-success-prediction"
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

  How much better can we predict student outcomes with first-semester information than with enrollment information alone?
]

== Earlier prediction or better information?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment and semester-one prediction cutoffs. Later information is excluded."))
#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [*18 inputs* \ Program, admission grade, age \ Earliest prediction],
  [*24 inputs* \ Adds six measures of academic progress \ More information at a later cutoff],
)

#speaker-note[
  *Sahil · 0:10–0:45 (0:35)*

  _[Trace the two cutoffs.]_ At enrollment we have things like the program and admission grade. A semester later we can see grades and units passed. That gives the model more evidence, but waiting may leave less time to offer support. We don't know who would still be reachable. We excluded second-semester results and fields with unclear timing, like fee status. Otherwise we could leak information we wouldn't have at prediction time.
]

== Accuracy alone can be misleading

#grid(columns: (3fr, 2fr), gutter: 1em, align: horizon,
  image("/figures/eda/01_outcome_distribution.png", width: 100%, alt: "Training outcomes: 1,137 Dropout, 635 Enrolled, 1,767 Graduate."),
  [
    *4,424 students* from one higher education institution.

    *49.9% held-out accuracy* by predicting Graduate for everyone.

    *Macro-F1* gives all three outcomes equal weight.

    #text(size: 0.65em)[#link("https://doi.org/10.24432/C5MC89")[Realinho et al. (2021), UCI], CC BY 4.0.]
  ],
)

#speaker-note[
  *Sahil · 0:45–1:25 (0:40)*

  UCI records whether each student dropped out, graduated or was still enrolled at the normal program duration. We checked for missing values and duplicates and kept meaningful zeros, like zero units passed.

  _[Point to the class counts.]_ Graduate is the largest group. Predicting it for everyone gets about half the held-out labels right and misses both other groups entirely. F1 balances how often a class prediction is right with how many actual members it catches. Macro-F1 averages those three scores equally.
]

== Passed units show a signal, with overlap

#grid(columns: (1.45fr, 1fr), gutter: 1em, align: horizon,
  image("../assets/approved-units.png", width: 100%, alt: "Training box plots for approved units. Medians are 2 for Dropout, 5 for Enrolled, and 6 for Graduate. The boxes for Enrolled and Graduate overlap."),
  [
    *Median semester-one units passed*

    2 Dropout · 5 Enrolled · 6 Graduate

    Would passed units and grade capture most of the added signal?
  ],
)

#speaker-note[
  *Sahil · 1:25–2:00 (0:35)*

  _[Point to the medians and the overlapping boxes.]_ In the training data, students who dropped out typically passed fewer units. Around five or six units, we find both Enrolled and Graduate students. That overlap gives us a reason to watch for confusion between those groups later.

  We picked two measures to test together. Passed units tell us how much a student completed. Average grade tells us how well they did.
]

== Two measures recover about 80% of the CV gain

Fixed Logistic Regression · Mean validation macro-F1

#grid(
  columns: (1fr, auto, 1fr, auto, 1fr),
  gutter: 9pt,
  align: horizon,
  diagram-step([*0.492* \ Enrollment only]),
  diagram-arrow([+0.099 →]),
  diagram-step([*0.591* \ Add passed units and grade]),
  diagram-arrow([+0.024 →]),
  diagram-step([*0.615* \ Add remaining four measures]),
)

Five-fold cross-validation on training students

#speaker-note[
  *Sahil · 2:00–2:40 (0:40)*

  Logistic Regression learns a weighted score for each outcome and picks the highest. We kept its settings and the five groups of students fixed, so the input set was the thing we changed. In each round we fit on four groups and score the fifth.

  _[Trace the two gains.]_ The pair recovers about 80 percent of the full validation gain in this comparison. That share depends on what we added together and what was already in the model. Fabian, how did we check how well these models generalize?
]

== How do we ensure a fair comparison?

One stratified split · Same students for both models and both input sets

#grid(
  columns: (1fr, 24pt, 1.35fr, 24pt, 1.05fr),
  column-gutter: 9pt,
  row-gutter: 3pt,
  align: horizon,
  diagram-step([*Development* \ 3,539 students]),
  align(center, diagram-arrow([→])),
  diagram-step([*Cross-validation* \ Five folds · compare inputs and tune forest]),
  align(center, diagram-arrow([→])),
  diagram-step([*Refit final pipelines* \ All development students]),
  grid.cell(colspan: 4)[],
  align(center, diagram-arrow([↓])),
  diagram-step([*Holdout* \ 885 students]),
  grid.cell(colspan: 3)[#align(center)[Reserved until final scoring #diagram-arrow([→])]],
  diagram-step([*Held-out evaluation* \ Score all four configurations]),
)

Within each CV round, fit preprocessing and the model on the four training folds.

#speaker-note[
  *Fabian · 2:40–3:20 (0:40)*

  _[Trace the two rows.]_ Using the same students gives every configuration the same test. Stratifying keeps rare outcomes represented in similar proportions. We compare features and tune the forest by rotating the validation fold inside the development set.

  Each fit learns its preprocessing there too. For example, scaling uses averages from the four fit folds, so the fifth group's measurements can't influence the fit. After picking the settings, we refit on all development students and score once on the frozen holdout.
]

== Deeper trees improve training fit much more

#align(center, image(visuals + "complexity_and_generalization.svg", width: 79%, alt: "First-semester Random Forest depth sweep. At depth 10, training macro-F1 is 0.888 and validation is 0.616. With unlimited depth, training rises to 1.000 and validation to 0.620."))
#align(center)[#text(size: 0.77em)[
  *Selected by mean validation macro-F1* · 100 trees · Unlimited depth
]]

#speaker-note[
  *Fabian · 3:20–4:15 (0:55)*

  A tree splits students into groups, say by units passed, then splits those groups again. Each tree trains on a sample drawn with replacement and considers random candidate features at every split. That gives us different trees. The forest averages their class probabilities and picks the highest.

  _[Trace depth 10 to unlimited.]_ Deeper trees can capture finer patterns, including noise. That's the bias–variance trade-off. Flexibility helps capture structure, and averaging makes the forest less sensitive to individual trees. Here the training score climbs to one, while validation gains just 0.004. We picked unlimited depth for its highest mean validation score. Depth ten had a smaller gap and slightly worse validation performance.
]

== First-semester inputs add about 14 percentage points

#align(center, image(visuals + "held_out_accuracy_comparison.svg", width: 98%, alt: "Held-out accuracy rises from 57.5% to 71.4% for Logistic Regression, and from 56.0% to 70.4% for Random Forest."))
#align(center)[#text(size: 0.85em)[Graduate-only benchmark · *49.9% accuracy*]]

#speaker-note[
  *Fabian · 4:15–5:00 (0:45)*

  _[Point to each pair of bars.]_ On the same 885 held-out students, both models gain about fourteen percentage points when we add first-semester information. Macro-F1 goes up by about 0.15 for both, so we see the same pattern when we give the classes equal weight.

  Switching algorithms changes how the model combines inputs. Adding semester results gives it direct evidence of academic progress. The gain from that extra information is much larger here. The small differences between the algorithms leave their relative ranking uncertain.
]

== First-semester inputs win with one eighth of the data

#align(center, image(visuals + "learning_curves.svg", width: 99%, alt: "Five-fold accuracy by training size. Both first-semester models at 350 training students beat both enrollment models at 2,800. The Logistic Regression training–validation gap shrinks as training size increases, while a large gap persists for Random Forest."))

#speaker-note[
  *Fabian · 5:00–5:45 (0:45)*

  A learning curve keeps the model settings fixed and changes how many students it learns from. Compare the solid green lines at 350 with the solid purple lines at 2,800. Both first-semester models score higher, even with one eighth as many training students.

  More data closes much of the Logistic Regression gap. The forest still fits training almost perfectly, with much lower validation accuracy. The bands show one standard deviation either side of the mean validation score across folds. These comparisons cover the sizes we tested. Mohamed, which students are still being missed?
]

== 70% accuracy still hides important errors

#grid(columns: (1.32fr, 1fr), gutter: 1em, align: horizon,
  image("../assets/forest-confusion.svg", width: 100%, alt: "Rows are actual outcomes and columns are predicted outcomes. 38 of 159 Enrolled students are correctly identified. Of 284 Dropout students, 188 are correctly identified and 96 are missed."),
  [
    *38 of 159 Enrolled identified* \
    24% Enrolled recall

    *96 of 284 Dropouts missed* \
    66% Dropout recall
  ],
)
#align(center)[#text(size: 0.85em)[First-semester Random Forest · 885 held-out students]]

#speaker-note[
  *Mohamed · 5:45–6:30 (0:45)*

  _[Point across the Enrolled row.]_ Read the actual outcomes across each row. Only 38 of 159 Enrolled students are on the diagonal. That's recall: the share of the actual group we identify. The forest most often mistakes Enrolled students for Graduates. That fits the overlap in passed units Sahil showed. We can't tell from this matrix what caused individual errors.

  _[Point to the Dropout row.]_ The forest also misses 96 eventual dropouts. Could we catch more of them, and how many of the students we flag would actually drop out? That second share is precision.
]

== Better information means 60% fewer false alarms

#align(center)[#text(size: 0.86em)[Random Forest · Illustrative 80% dropout recall target]]
#align(center, image("../assets/fixed-recall-outreach.svg", width: 99%, alt: "Enrollment: 914 eventual dropouts and 1,248 other students flagged, 42.3% precision and 80.4% recall. First semester: 913 eventual dropouts and 501 other students flagged, 64.6% precision and 80.3% recall."))
#align(center)[#text(size: 0.75em)[
  Exploratory out-of-fold scores · 3,539 training students \
  Cutoffs chosen and evaluated on the same pooled scores
]]

#speaker-note[
  *Mohamed · 6:30–7:25 (0:55)*

  So far the highest of three scores has picked the class. For outreach, we can flag anyone whose Dropout score crosses a cutoff. Lower it and we catch more eventual dropouts, but we can flag more other students too.

  _[Compare the green segments, then the purple ones.]_ At roughly 80 percent recall, the green counts barely change. With semester results, the forest separates the groups better and flags about 60 percent fewer other students.

  Each training student was scored by a fit that left them out. We used those same pooled scores to choose the cutoffs and count the flags. That's exploratory. We still don't know who could be reached or whether outreach would help.
]

== Live demonstration and conclusion

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.1em, fill: rgb("#164c42"))[*#link(demo-url)[Open the Streamlit app]*] \
  #text(size: 0.85em)[Student Predictor · Compare prediction cutoffs · Random Forest · Student \#591]
]

#text(size: 0.86em)[
  *First-semester inputs gave the largest gain in our comparisons.* \
  Deeper trees mainly improved training fit. More students helped less than better inputs. \
  Better scores reduced false alarms at similar recall. Some outcomes remained hard to predict.
]

#text(size: 0.8em)[
  #table(
    columns: (0.85fr, 4fr),
    inset: (x: 7pt, y: 4pt),
    [*Sahil*], [Data preparation, EDA, Logistic Regression and feature-subset analysis],
    [*Fabian*], [Frozen split, metrics, tuning, model comparison and pipeline export],
    [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
  )
  #link(repo-url)[GitHub repository]
]

#speaker-note[
  *Mohamed · 7:25–8:50 (1:25)*

  _[0:00–0:35 · Switch to the preloaded Student Predictor. Use Compare prediction cutoffs, Random Forest and held-out student \#591. Keep inputs as recorded. Click Predict outcome.]_

  This student's recorded outcome is Enrolled. The left pipeline sees enrollment data and picks Graduate at 69 percent. The right pipeline also sees semester results, including four of seven units passed, and picks Enrolled at 50 percent.

  _[If the app stalls, return here and say the two outputs aloud. Allow roughly 30 seconds for the example and 20 seconds to close.]_

  We chose one example to show how the saved models respond. The scores are uncalibrated. The holdout gives us the overall comparison.

  Semester results gave us the biggest gains. Deeper trees mostly helped on training data, and more enrollment records helped less than better inputs here. Better scores can reduce false alarms, but we still miss students. Thanks.

  *Q&A · 8:50–12:00 (3:10)*
]
