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

  How much does first-semester information improve our ability to predict student outcomes compared with enrollment information alone?
]

== Earlier prediction or better information?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment and semester-one prediction cutoffs. Later information is excluded."))
#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [*18 inputs* \ Program, admission grade, age \ Earliest prediction],
  [*24 inputs* \ Adds six measures of academic progress \ More information at a later cutoff],
)

#speaker-note[
  *Sahil · 0:10–0:45 (0:35)*

  _[Trace the two cutoffs.]_ At enrollment we know the program and admission grade. A semester later we can see grades and units passed. Waiting gives us more evidence but may leave less time to offer support. We excluded second-semester results and fields with unclear timing, like fee status, to avoid using information we wouldn't have when making a prediction.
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
  *Sahil · 0:45–1:30 (0:45)*

  UCI records whether each student dropped out, graduated or was still enrolled at the normal program duration. We checked for missing values and duplicates and kept meaningful zeros, like zero units passed.

  A course code identifies a category. Its number tells us nothing about order or distance between courses. One-hot encoding gives each course its own yes-or-no column.

  _[Point to the class counts.]_ Predicting Graduate for everyone gets about half the held-out labels right and misses both other groups. F1 balances precision and recall for each class. Macro-F1 averages those three scores equally.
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
  *Sahil · 1:30–2:00 (0:30)*

  _[Point to the medians and the overlapping boxes.]_ In the training data, students who dropped out typically passed fewer units. Around five or six units, we find both Enrolled and Graduate students. Keep that overlap in mind when we look at errors. We tested two measures together: how many units a student passed and their average grade.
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

  Logistic Regression learns a score for each class by adding up weighted inputs. It picks the highest score. We fixed the settings and the student folds and refit with different inputs.

  _[Trace the two gains.]_ After refitting, the pair recovers about 80 percent of the gain from all six new inputs. That share depends on which inputs we added together and what the model already had. Fabian, how did we check generalization?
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
  *Fabian · 2:40–3:12 (0:32)*

  _[Trace the two rows.]_ Stratifying preserves class proportions, and all four configurations face the same holdout. Inside development, we rotate which fold validates the model. Each fit learns its preprocessing from the other four folds. We kept Logistic Regression settings fixed and tuned the forest by mean validation macro-F1. Then we refit on all development students and scored on the frozen holdout.
]

== Deeper trees improve training fit much more

#align(center, image(visuals + "complexity_and_generalization.svg", width: 79%, alt: "First-semester Random Forest depth sweep. At depth 10, training macro-F1 is 0.888 and validation is 0.616. With unlimited depth, training rises to 1.000 and validation to 0.620."))
#align(center)[#text(size: 0.77em)[
  *Selected by mean validation macro-F1* · 100 trees · Unlimited depth
]]

#speaker-note[
  *Fabian · 3:12–4:01 (0:49)*

  We tried trees because successive splits can capture nonlinear patterns and interactions. For example, grade can matter differently depending on how many units a student passed. Trees train on resampled students and consider random features at each split. Averaging their probabilities reduces sensitivity to any one tree.

  _[Trace depth 10 to unlimited.]_ Deeper trees can overcome oversimplification but become more sensitive to the particular students they train on. That's the bias–variance trade-off. The score gap shows how much fit is lost on validation. Estimator variance concerns how predictions change across training samples. Unlimited depth won on validation by just 0.004, while training macro-F1 reached one.
]

== First-semester inputs add about 14 percentage points

#align(center, image(visuals + "held_out_accuracy_comparison.svg", width: 98%, alt: "Held-out accuracy rises from 57.5% to 71.4% for Logistic Regression, and from 56.0% to 70.4% for Random Forest."))
#align(center)[#text(size: 0.85em)[885 held-out students · *Macro-F1 also rises by about 0.15 for both models*]]

#speaker-note[
  *Fabian · 4:01–4:50 (0:49)*

  _[Point to each pair of bars.]_ Both models gain about fourteen accuracy points, and macro-F1 also improves. The small gaps between algorithms leave their ranking uncertain.

  Sahil measured the value of adding inputs and refitting. In a separate cross-validation experiment, we shuffled input groups across validation students and measured how much macro-F1 the fitted forests lost. Shuffling enrollment inputs cost 0.134 at enrollment and just 0.056 after semester one. Shuffling the new semester fields cost 0.262. With progress available, the forest relied less on enrollment information.
]

== First-semester inputs win with fewer training students

#align(center, image(visuals + "learning_curves.svg", width: 99%, alt: "Five-fold accuracy by training size. Both first-semester models at 350 training students beat both enrollment models at 2,800. The Logistic Regression training–validation gap shrinks as training size increases, while a large gap persists for Random Forest."))

#speaker-note[
  *Fabian · 4:50–5:20 (0:30)*

  _[Compare solid green at 350 with solid purple at 2,800.]_ Here we vary the number of training students with model settings fixed. In these five folds, both first-semester models trained on 350 students beat both enrollment models trained on 2,800. More students helped at enrollment. Knowing their semester results helped more here. Mohamed, which students are still being missed?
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
  *Mohamed · 5:20–5:48 (0:28)*

  _[Point across the Enrolled row.]_ Only 38 of 159 Enrolled students land on the diagonal. That's recall, the share of the actual group we identify. Most missed Enrolled students are labeled Graduate, consistent with the overlap Sahil showed. Could giving the smaller class more influence during training help?
]

== Class weighting doubles Enrolled recall for Logistic Regression

#grid(columns: (1.55fr, 1fr), gutter: 1em, align: horizon,
  [
    #align(center)[*Enrolled recall*]
    #image("../assets/class-weighting-recall.svg", width: 100%, alt: "Mean Enrolled recall under unweighted and balanced training. Logistic Regression goes from 25.0% to 50.6%. Random Forest goes from 25.0% to 25.5%.")
  ],
  [
    *Logistic Regression trade-offs*

    Enrolled precision · 48.2% → 37.9%

    Accuracy · 71.2% → 68.2% \
    Macro-F1 · 0.615 → 0.635
  ],
)

#align(center)[#text(size: 0.8em)[First-semester inputs · Mean validation scores · Five-fold CV on training students]]

#speaker-note[
  *Mohamed · 5:48–6:45 (0:57)*

  We refit on the training folds, giving rarer classes more weight. That increases their influence in Logistic Regression's loss. In the forest, weights affect how splits are chosen and how leaf probabilities are computed.

  _[Compare the pairs.]_ Enrolled recall doubles for Logistic Regression and barely moves for the forest. Logistic Regression predicts Enrolled more often, so it catches more but loses precision. Enrolled ROC-AUC measures ranking across cutoffs. It slips from 0.763 to 0.757.

  Accuracy falls while macro-F1 rises because the Enrolled F1 gain outweighs the other classes' declines. Balanced Logistic Regression leads this exploratory comparison on macro-F1. The original configurations already completed holdout evaluation. A fresh test cohort could assess a new choice.
]

== Better information means 60% fewer false alarms

#align(center)[#text(size: 0.86em)[Random Forest · Illustrative 80% dropout recall target]]
#align(center, image("../assets/fixed-recall-outreach.svg", width: 99%, alt: "Enrollment: 914 eventual dropouts and 1,248 other students flagged, 42.3% precision and 80.4% recall. First semester: 913 eventual dropouts and 501 other students flagged, 64.6% precision and 80.3% recall."))
#align(center)[#text(size: 0.75em)[
  Exploratory out-of-fold scores · 3,539 training students \
  Cutoffs chosen and evaluated on the same pooled scores
]]

#speaker-note[
  *Mohamed · 6:45–7:25 (0:40)*

  Weighting changes the fitted model. For hypothetical Dropout outreach, we keep the fitted scores and change the decision rule. We flag students at or above a Dropout cutoff, using a different cutoff in each scenario to reach about 80 percent recall.

  _[Compare the bars.]_ We catch about the same number of eventual dropouts while flagging far fewer other students. Precision rises from 42.3 to 64.6 percent. These counts are exploratory. We chose and assessed cutoffs on the same pooled scores from students left out of each fit.
]

== Live demonstration and conclusion

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.1em, fill: rgb("#164c42"))[*#link(demo-url)[Open the Streamlit app]*] \
  #text(size: 0.85em)[Student Predictor · Compare prediction cutoffs · Random Forest · Student \#591]
]

#text(size: 0.86em)[
  *First-semester inputs gave the largest gain in our comparisons.* \
  Enrolled remained hard to predict. For Dropout outreach, better scores reduced false alarms at similar recall.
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

  We use the exported forest pipelines for the demo. These scores are uncalibrated. The holdout gives us the overall comparison.

  Semester results gave us the biggest gain. Training priorities and decision rules also affect which students we identify. Thanks.

  *Q&A · 8:50–12:00 (3:10)*
]
