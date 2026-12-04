#import "../layouts/metropolis.typ": diagram-arrow, diagram-step, speaker-note, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/DHBW-Mosbach-NEST25-Group-Projects/student-success-prediction"
#let visuals = "/figures/random_forest/visual_experiments/"

#let title = [Student Success Prediction]
#let subtitle = [How much does prediction improve after the first semester?]
#let institution = [DHBW Data Science group project]

#title-slide(
  title: text(size: 34pt, weight: "bold", title),
  subtitle: text(size: 22pt, subtitle),
  author: text(size: 22pt)[Sahil · Fabian · Mohamed],
  institution: text(size: 19pt, institution),
)
#speaker-note[
  *Sahil · 0:00–0:10 (0:10)*

  How much does first-semester information improve our ability to predict student outcomes compared with enrollment information alone?
]

== Waiting gives us more information

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "The enrollment cutoff uses enrollment features. The semester-one cutoff adds academic progress."))
#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [*18 inputs* \ Program, admission grade, age],
  [*24 inputs* \ Adds six measures of academic progress],
)

#speaker-note[
  *Sahil · 0:10–0:35 (0:25)*

  _[Trace the two cutoffs.]_ Waiting lets us see grades and units passed, but leaves less time to offer support.

  We excluded later grades and fields with unclear timing. Using them would leak information we might lack at prediction time.
]

== Accuracy alone can be misleading

#grid(columns: (3fr, 2fr), gutter: 1em, align: horizon,
  image("/figures/eda/01_outcome_distribution.png", width: 100%, alt: "Training outcomes: 1,137 Dropout, 635 Enrolled, 1,767 Graduate."),
  [
    *4,424 students* from one higher education institution.

    *49.9% held-out accuracy* by predicting Graduate for everyone.

    *Macro-F1* averages the three class F1 scores equally.

    #text(size: 0.65em)[#link("https://doi.org/10.24432/C5MC89")[Realinho et al. (2021), UCI], CC BY 4.0.]
  ],
)

#speaker-note[
  *Sahil · 0:35–1:10 (0:35)*

  _[Point to the tallest bar.]_ Predicting Graduate every time misses both other groups. Enrolled means still studying at the normal program duration.

  F1 combines precision and recall. Averaging the class scores gives each group equal influence.
]

== Passed units show a signal, with overlap

#grid(columns: (1.45fr, 1fr), gutter: 1em, align: horizon,
  image("../assets/approved-units.png", width: 100%, alt: "Training box plots for approved units. Medians are 2 for Dropout, 5 for Enrolled, and 6 for Graduate. The boxes for Enrolled and Graduate overlap."),
  [
    *Median semester-one units passed*

    2 Dropout · 5 Enrolled · 6 Graduate

    The Enrolled and Graduate boxes overlap.
  ],
)

#speaker-note[
  *Sahil · 1:10–1:35 (0:25)*

  _[Point to the overlapping boxes.]_ Students who dropped out usually passed fewer units. Around five or six, we see both Enrolled and Graduate students.

  Passed units help us predict, but students with similar records can have different outcomes.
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
  *Sahil · 1:35–2:10 (0:35)*

  Logistic Regression learns a weighted sum for each outcome. One-hot encoding gives each course a yes-or-no input, so its code carries no numerical order.

  _[Trace the two gains.]_ We changed the inputs and refit on the same folds with the same settings. The first pair accounts for most of the gain in this comparison.

  Fabian, how did we check generalization?
]

== A shared split makes comparisons fairer

Stratified split · Same students for both models and both input sets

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

#speaker-note[
  *Fabian · 2:10–2:40 (0:30)*

  Stratification keeps class proportions similar. We rotate the validation fold and fit preprocessing and the model on the other four folds each time.

  _[Trace the lower row.]_ We tune the forest on validation macro-F1. After refitting, each configuration faces the same untouched holdout.
]

== Random Forest averages predictions from diverse trees

#grid(
  columns: (1.1fr, auto, 1fr, auto, 1fr, auto, 1.15fr, auto, 1fr),
  column-gutter: 7pt,
  row-gutter: 7pt,
  align: center + horizon,
  [], [], [*Bootstrap samples*], [], [*Decision trees*], [], [], [], [],
  grid.cell(rowspan: 3, diagram-step([*Training data* \ Students A, B, C])),
  diagram-arrow([↗]), diagram-step([A, A, C]), diagram-arrow([→]), diagram-step([Tree 1]), diagram-arrow([↘]),
  grid.cell(rowspan: 3, diagram-step([*Average class* \ *probabilities*])),
  grid.cell(rowspan: 3, diagram-arrow([→])),
  grid.cell(rowspan: 3, diagram-step([*Top class* \ prediction])),
  diagram-arrow([→]), diagram-step([B, C, B]), diagram-arrow([→]), diagram-step([Tree 2]), diagram-arrow([→]),
  diagram-arrow([↘]), diagram-step([C, A, C]), diagram-arrow([→]), diagram-step([Tree 3]), diagram-arrow([↗]),
  [], [], text(size: 0.84em)[Sample with replacement], [],
  text(size: 0.84em)[Random feature candidates at each split], [], [], [], [],
)

#align(center)[Illustration shows three trees. Our forest uses *100*.]

#speaker-note[
  *Fabian · 2:40–3:10 (0:30)*

  Successive splits can capture nonlinear patterns and interactions. For example, a grade can mean something different depending on how many units a student passed.

  _[Trace the three paths.]_ Resampling students and drawing random feature candidates at each split make trees differ. Averaging reduces the influence of any one tree.
]

== Deeper trees mainly improve training fit

#align(center, image("../assets/depth-comparison.svg", width: 88%, alt: "At maximum depth 5, 10 and unlimited, mean training macro-F1 is 0.617, 0.888 and 1.000, while mean validation macro-F1 is 0.572, 0.616 and 0.620. From depth 10 to unlimited, validation gains only 0.004."))
#align(center)[#text(size: 0.84em)[
  First-semester Random Forest · Five-fold CV · Other settings fixed
]]

#speaker-note[
  *Fabian · 3:10–3:45 (0:35)*

  Shallow trees can miss real patterns. Deeper trees can describe finer ones, including quirks specific to their training students.

  _[Trace depth 10 to unlimited.]_ The extra flexibility fits the training students much better. The near-flat validation line shows how little of that gain carries over to unseen students in these folds.
]

== First-semester inputs add about 14 accuracy points

#align(center, image(visuals + "held_out_accuracy_comparison.svg", width: 98%, alt: "Held-out accuracy rises from 57.5% to 71.4% for Logistic Regression, and from 56.0% to 70.4% for Random Forest."))
#align(center)[#text(size: 0.85em)[885 held-out students · *Macro-F1 also rises by about 0.15 for both models*]]

#speaker-note[
  *Fabian · 3:45–4:15 (0:30)*

  _[Point to the gap within each pair of bars.]_ Both algorithms benefit substantially from seeing first-semester progress. The gain is much larger than the difference between the two algorithms at either cutoff.

  Their relative ranking remains uncertain on a single holdout.
]

== First-semester inputs win with fewer training students

#align(center, image("../assets/learning-curves.svg", width: 100%, alt: "Mean training and validation accuracy at five sample sizes for Logistic Regression and Random Forest. The highlighted first-semester validation points at 350 training students exceed the highlighted enrollment points at 2,800 in both panels. The training–validation gap narrows for Logistic Regression but stays large for Random Forest."))
#align(center)[#text(size: 0.85em)[
  Ringed points compare first semester with *350 training students* to enrollment with *2,800* per fold.
]]

#speaker-note[
  *Fabian · 4:15–4:50 (0:35)*

  _[Compare the ringed dots.]_ We held settings fixed. In these folds, both first-semester models beat both enrollment models despite training on far fewer students.

  _[Look at the dashed lines.]_ As the sample grows, Logistic Regression's training and validation curves converge. The forest still fits training almost perfectly.

  Mohamed, which students are we missing?
]

== 70% accuracy hides missed students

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
  *Mohamed · 4:50–5:15 (0:25)*

  _[Point to the Enrolled diagonal cell.]_ Recall is the share of the actual group we identify. Graduate is the most common wrong label for Enrolled students.

  _[Point to the Dropout row.]_ We also miss many eventual dropouts. Would giving the smallest class more influence during training help?
]

== Class weighting affects the two models differently

#align(center)[*Enrolled recall*]
#align(center, image("../assets/class-weighting-recall.svg", width: 77%, alt: "With balanced training, mean Enrolled recall rises from 25.0% to 50.6% for Logistic Regression and from 25.0% to 25.5% for Random Forest."))
#align(center)[#text(size: 0.84em)[First-semester inputs · Mean validation scores · Five-fold CV on training students]]

#speaker-note[
  *Mohamed · 5:15–5:45 (0:30)*

  Balanced training gives rarer classes more influence. Logistic Regression gives their observations more weight in the loss it minimizes. In the forest, weights affect how each split measures class mixing and how each leaf estimates class probabilities.

  _[Compare the bar pairs.]_ Enrolled recall doubles in Logistic Regression and barely moves in the forest.
]

== Higher Enrolled recall comes with trade-offs

First-semester Logistic Regression · Exploratory five-fold CV on training students

#table(
  columns: (1.6fr, 1fr, 1fr, 0.8fr),
  align: (left, right, right, right),
  inset: (x: 10pt, y: 7pt),
  stroke: (x, y) => if y == 0 { (bottom: 1pt + rgb("#164c42")) },
  fill: (x, y) => if x == 3 and y > 0 { rgb("#e7f2ef") },
  table.header([*Metric*], [*Unweighted*], [*Balanced*], [*Change*]),
  [Enrolled recall], [25.0%], [50.6%], [*+25.5 pp*],
  [Enrolled precision], [48.2%], [37.9%], [*−10.3 pp*],
  [Accuracy], [71.2%], [68.2%], [*−3.0 pp*],
  [Macro-F1], [0.615], [0.635], [*+0.020*],
)

#text(size: 0.75em)[Changes use unrounded scores. The earlier holdout used the original configurations.]

#speaker-note[
  *Mohamed · 5:45–6:15 (0:30)*

  _[Point to the first two rows.]_ Predicting Enrolled more often catches more of that group and brings in more false positives. Its ranking of Enrolled students actually slipped slightly.

  _[Point to the bottom two rows.]_ Accuracy counts correct labels overall. Macro-F1 gives each class equal weight, so the Enrolled gain mattered enough for balanced Logistic Regression to lead this exploratory comparison.
]

== First-semester inputs cut false alarms by about 60%

#align(center)[#text(size: 0.88em)[Random Forest · Illustrative 80% Dropout recall target]]
#align(center, image("../assets/fixed-recall-outreach.svg", width: 99%, alt: "Enrollment: 914 eventual dropouts and 1,248 other students flagged, 42.3% precision and 80.4% recall. First semester: 913 eventual dropouts and 501 other students flagged, 64.6% precision and 80.3% recall."))
#align(center)[#text(size: 0.77em)[
  Cutoffs chosen and evaluated on the same pooled out-of-fold scores · 3,539 training students
]]

#speaker-note[
  *Mohamed · 6:15–6:55 (0:40)*

  Weighting changes the fitted model. Here we keep the scores and change the cutoff for flagging Dropout. Lowering it can catch more eventual dropouts and flag more students from other groups.

  _[Compare the bars at similar recall.]_ Semester data lets us flag far fewer other students, so more of the flags are correct. These are exploratory counts. Whether students can be reached or support would help remains untested.
]

== Conclusion and live demonstration

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.1em, fill: rgb("#164c42"))[*#link(demo-url)[Open the Streamlit app]*] \
  #text(size: 0.85em)[Student Predictor · Compare prediction cutoffs · Random Forest · Student \#591]
]

#text(size: 0.91em)[
  *Semester results gave us the biggest gain.* \
  Extra tree depth mainly improved training fit. \
  Training weights and decision cutoffs change who gets identified.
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
  *Mohamed · 6:55–8:20 (1:25)*

  _[First 35 seconds: switch to the preloaded Student Predictor. Use Compare prediction cutoffs, Random Forest and held-out student \#591. Keep the recorded inputs and click Predict outcome. If the app stalls, return here and say the two outputs aloud. Allow roughly 30 seconds for the example and 20 seconds to close.]_

  This student's recorded outcome is Enrolled. The enrollment model picks Graduate at 69 percent. After seeing semester results, including four of seven units passed, the other model picks Enrolled at 50 percent. Those are uncalibrated model scores, and the example shows one student's prediction changing.

  In our comparisons, seeing semester results helped most. Deeper trees mostly improved training fit. What we prioritize in training and where we put a cutoff affect who we identify. Thanks.

  *Buffer · 8:20–8:50 (0:30)* \
  *Q&A · 8:50–12:00 (3:10)*
]
