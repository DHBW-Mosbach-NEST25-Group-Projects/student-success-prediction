#import "../layouts/metropolis.typ": diagram-arrow, diagram-step, speaker-note, title-slide

#let demo-url = "https://student-success-prediction-pf9xviki5gtemagbvcwbapp.streamlit.app/"
#let repo-url = "https://github.com/DHBW-Mosbach-NEST25-Group-Projects/student-success-prediction"
#let visuals = "/figures/random_forest/visual_experiments/"

#let title = [Student Success Prediction]
#let subtitle = [How much do first-semester results improve student outcome predictions?]
#let institution = [DHBW Data Science group project]

#title-slide(
  title: text(size: 34pt, weight: "bold", title),
  subtitle: text(size: 22pt, subtitle),
  author: text(size: 22pt)[Sahil · Fabian · Mohamed],
  institution: text(size: 19pt, institution),
)
#speaker-note[
  *Sahil · 0:00–0:15 (0:15)*

  We predict a student's status at the end of the normal program duration: Graduate, Dropout, or Enrolled, meaning still studying at that point.
]

== Predict at enrollment or after the first semester?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "18 inputs at enrollment, including program, admission grade and age. By the end of the first semester, there are 24 inputs, adding grades and five other measures of academic progress."))
#align(center)[How much more accurately can we predict if we wait?]

#speaker-note[
  *Sahil · 0:15–0:35 (0:20)*

  _[Trace the timeline.]_ An earlier prediction could help advisers decide whom to check in with. Waiting gives us grades and units passed, with less lead time.

  At each point we use only information known by then.
]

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

#speaker-note[
  *Sahil · 0:35–1:05 (0:30)*

  We found no missing entries or duplicate rows. Zero units passed is a valid result, so we kept it.

  _[Point to Graduate.]_ Guess Graduate every time and you're right about half the time, while missing both other groups. F1 combines precision and recall. Macro-F1 averages those scores so all three outcomes count equally.
]

== How much do passed units tell us?

#grid(columns: (1.45fr, 1fr), gutter: 1em, align: horizon,
  block(clip: true, inset: (top: -1em),
    image("../assets/approved-units.png", width: 100%, alt: "Training box plots for passed units. Medians are 2 for Dropout, 5 for Enrolled, and 6 for Graduate. The boxes for Enrolled and Graduate overlap."),
  ),
  [
    *Median semester-one units passed*

    #grid(columns: (auto, auto), column-gutter: 10pt, row-gutter: 5pt,
      [Dropout], [2],
      [Enrolled], [5],
      [Graduate], [6],
    )
  ],
)

#speaker-note[
  *Sahil · 1:05–1:25 (0:20)*

  _[Point to the medians, then the overlapping boxes.]_ Eventual dropouts tended to pass fewer units. Around five or six, there's a lot of overlap between students who graduated and those who stayed enrolled.
]

== Two semester measures give most of the predictive gain

Logistic Regression · Mean validation macro-F1

#grid(
  columns: (1fr, auto, 1fr, auto, 1fr),
  gutter: 9pt,
  align: horizon,
  diagram-step([*0.492* \ Enrollment only]),
  diagram-arrow([+0.099 →]),
  diagram-step([*0.591* \ Add units passed and average grade]),
  diagram-arrow([+0.024 →]),
  diagram-step([*0.615* \ Add remaining four measures]),
)

Five-fold cross-validation · Same settings for each refit

#speaker-note[
  *Sahil · 1:25–2:10 (0:45)*

  We one-hot encode program codes as yes-or-no indicators so there's no implied order. Logistic Regression learns a weighted sum of inputs for each outcome and picks the highest score.

  _[Trace the two gains.]_ We refit it on the same folds. Units passed and average grade gave us about four fifths of the gain from all six semester measures.

  Fabian will show how we tested the models on new students.
]

== How we trained and tested the models

Same students in each split for both models and both sets of inputs

#grid(
  columns: (1fr, 24pt, 1.35fr, 24pt, 1.05fr),
  column-gutter: 9pt,
  row-gutter: 3pt,
  align: horizon,
  diagram-step([*Training set* \ 3,539 students]),
  align(center, diagram-arrow([→])),
  diagram-step([*Cross-validation* \ Five folds to compare inputs and tune the forest]),
  align(center, diagram-arrow([→])),
  diagram-step([*Refit models* \ All 3,539 students]),
  grid.cell(colspan: 4)[],
  align(center, diagram-arrow([↓])),
  diagram-step([*Test set* \ 885 students]),
  grid.cell(colspan: 3)[#align(center)[Reserved until final scoring #diagram-arrow([→])]],
  diagram-step([*Held-out evaluation* \ Test both models at both times]),
)

#speaker-note[
  *Fabian · 2:10–2:40 (0:30)*

  We kept the outcome proportions similar in the two sets. For cross-validation, we fit preprocessing and the model on four folds and rotate which fold we score.

  _[Trace the lower row.]_ The test set stays separate until the final comparison.
]

== How a Random Forest makes a prediction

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

  We compared Logistic Regression with a more flexible model. Trees can capture interactions, such as a grade meaning something different for students who pass just one unit.

  _[Trace the three paths.]_ Each tree gets a resample of students and considers random features at each split. We average their class probabilities so no single tree decides the outcome.
]

== How deep should the trees grow?

#align(center, image("../assets/depth-comparison.svg", width: 88%, alt: "At maximum depth 5, 10 and unlimited, mean training macro-F1 is 0.617, 0.888 and 1.000, while mean validation macro-F1 is 0.572, 0.616 and 0.620. From depth 10 to unlimited, validation gains only 0.004."))
#align(center)[#text(size: 0.84em)[
  First-semester Random Forest · Five-fold cross-validation · Other settings fixed
]]

#speaker-note[
  *Fabian · 3:10–3:45 (0:35)*

  This illustrates the bias–variance trade-off. Shallow trees can miss patterns. Deep trees can pick up quirks of the particular students they trained on.

  _[Trace depth 10 to unlimited.]_ We chose unlimited depth because it had the highest mean validation macro-F1 in the search. It barely beat depth ten on validation despite fitting the training set much better.
]

== First-semester results add about 14 percentage points of accuracy

#align(center, image(visuals + "held_out_accuracy_comparison.svg", width: 98%, alt: "Held-out accuracy rises from 57.5% to 71.4% for Logistic Regression, and from 56.0% to 70.4% for Random Forest."))
#align(center)[#text(size: 0.85em)[*Macro-F1 also rises by about 0.15 for both models*]]

#speaker-note[
  *Fabian · 3:45–4:10 (0:25)*

  _[Point to the gain within each pair.]_ On the test set, semester results added about fourteen points of accuracy for both models. That's much more than the difference between models at either prediction time.
]

== Better information can matter more than more training data

#align(center, image("../assets/learning-curves.svg", width: 100%, alt: "Mean training and validation accuracy at five sample sizes for Logistic Regression and Random Forest. The highlighted first-semester validation points at 350 training students exceed the highlighted enrollment points at 2,800 in both panels. The training–validation gap narrows for Logistic Regression but stays large for Random Forest."))
#align(center)[#text(size: 0.85em)[
  Compare the ringed validation points in each panel: *350 students* with semester results and *2,800* with enrollment data alone.
]]

#speaker-note[
  *Fabian · 4:10–4:50 (0:40)*

  _[Compare the ringed dots.]_ With settings fixed, both models scored higher on validation with semester results from 350 students than with enrollment data from 2,800.

  _[Trace the training and validation curves in each panel.]_ With more students, training and validation accuracy move much closer for Logistic Regression. The forest keeps near-perfect training accuracy and a large validation gap.

  Mohamed will show which outcomes are still hard to predict.
]

== Which students does the forest miss?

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
  *Mohamed · 4:50–5:10 (0:20)*

  _[Follow the Enrolled row.]_ Recall is the share of a group we identify. The forest finds only about one in four Enrolled students. Its most common mistake is calling them Graduate.
]

== Does giving smaller classes more weight help?

#align(center)[*Enrolled recall*]
#align(center, image("../assets/class-weighting-recall.svg", width: 77%, alt: "With balanced training, mean Enrolled recall rises from 25.0% to 50.6% for Logistic Regression and from 25.0% to 25.5% for Random Forest."))
#align(center)[#text(size: 0.84em)[First-semester inputs · Exploratory five-fold cross-validation]]

#speaker-note[
  *Mohamed · 5:10–5:35 (0:25)*

  We tested both models to see if giving rarer classes more weight helps them recognize Enrolled students. Those examples count more in the Logistic Regression loss and in how the forest chooses splits.

  _[Compare the bar pairs.]_ Enrolled recall doubles in Logistic Regression and barely moves in the forest.
]

== Higher Enrolled recall comes with trade-offs

First-semester Logistic Regression · Exploratory five-fold cross-validation

#table(
  columns: (1.6fr, 1fr, 1fr),
  align: (left, right, right),
  inset: (x: 10pt, y: 7pt),
  stroke: (x, y) => if y == 0 { (bottom: 1pt + rgb("#164c42")) },
  fill: (x, y) => if y == 1 or y == 2 { rgb("#e7f2ef") },
  table.header([*Metric*], [*Unweighted*], [*Balanced*]),
  [Enrolled recall], [25.0%], [50.6%],
  [Enrolled precision], [48.2%], [37.9%],
  [Accuracy], [71.2%], [68.2%],
  [Macro-F1], [0.615], [*0.635*],
)

#text(size: 0.85em)[*Enrolled ROC-AUC* (ranking): 0.763 → 0.757]

#speaker-note[
  *Mohamed · 5:35–6:15 (0:40)*

  _[Read recall and precision together.]_ Weighting catches more Enrolled students and mislabels more students from other groups as Enrolled. Ranking barely changes and accuracy falls.

  Balanced Logistic Regression led all four configurations on macro-F1 at 0.635 in this later exploratory comparison. It's a credible alternative. The holdout used the unweighted models, including the forest we'll demo. A new choice needs independent evaluation, for example on a fresh cohort.
]

== At similar Dropout recall, how many students get flagged?

#align(center)[#text(size: 0.88em)[Random Forest · Illustrative 80% Dropout recall target]]
#align(center, image("../assets/fixed-recall-outreach.svg", width: 99%, alt: "Enrollment: 914 eventual dropouts and 1,248 other students flagged, 42.3% precision and 80.4% recall. First semester: 913 eventual dropouts and 501 other students flagged, 64.6% precision and 80.3% recall."))
#align(center)[#text(size: 0.77em)[
  Separate thresholds chosen and evaluated on pooled cross-validation predictions from 3,539 training students
]]

#speaker-note[
  *Mohamed · 6:15–6:55 (0:40)*

  Now suppose advisers want to identify eventual dropouts without contacting too many other students. We keep the fitted forests and flag students based on their Dropout score. A lower threshold flags more students.

  _[Compare the purple segments.]_ We chose a separate threshold at each time to catch about eighty percent. Semester results meant about sixty percent fewer false alarms in cross-validation. We haven't tested whether outreach would help.
]

== Conclusion and live demonstration

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.1em, fill: rgb("#164c42"))[*#link(demo-url)[See one student's prediction at both times]*]
]

#text(size: 0.91em)[
  *First-semester results gave the largest gains in our comparisons.* \
  More complex models can still struggle on new students. \
  Class weights and thresholds affect who gets correctly identified.
]

#text(size: 0.8em)[
  *Team contributions*
  #table(
    columns: (0.85fr, 4fr),
    inset: (x: 7pt, y: 4pt),
    stroke: (x, y) => if y < 2 { (bottom: 0.5pt + rgb("#cfdedb")) },
    [*Sahil*], [Data preparation, exploration, Logistic Regression and feature-subset analysis],
    [*Fabian*], [Train–test split, metrics, forest tuning, model comparison and model export],
    [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
  )
  #link(repo-url)[GitHub repository]
]

#speaker-note[
  *Mohamed · 6:55–8:20 (1:25)*

  _[Before the talk, preload Student Predictor with Compare prediction cutoffs, Random Forest and Held-out student \#591 – recorded Enrolled. Allow 35 seconds to switch to the app and click Predict outcome with the recorded inputs. If the app stalls, return to slide 15 and give the outputs below. Allow roughly 30 seconds for the example and 20 seconds to close.]_

  Here's one example of how the prediction can change. This student was still enrolled at the end of the normal program duration. With enrollment data, the forest picks Graduate with a score of 69 percent. With semester results, including four of seven units passed, it picks Enrolled at 50 percent. These percentages are uncalibrated scores.

  Semester results gave us the biggest gain. More complexity didn't guarantee better predictions on new students. Class weights and thresholds changed who we identified correctly. Enrolled remained hardest to identify. Thanks.

  *Buffer · 8:20–8:50 (0:30)* \
  *Q&A · 8:50–12:00 (3:10)*
]
