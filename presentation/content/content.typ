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
  *Sahil · 0:00–0:12 (0:12)*

  Hi, I'm Sahil. Fabian, Mohamed and I asked what we gain by waiting a semester to predict student outcomes.
]

== What changes after semester one?

How much better can we predict recorded degree outcomes if we wait for first-semester results?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment and semester-one prediction cutoffs."))
#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [*18 inputs* \ Program, admission grade, age \ Potentially earlier support],
  [*24 inputs* \ Adds six measures of academic progress \ More evidence, potentially less time to act],
)

#speaker-note[
  *Sahil · 0:12–0:52 (0:40)*

  At enrollment, advisers could reach out sooner. After a semester we have grades and passed units, but potentially less time to help. We can compare prediction performance. Without individual withdrawal dates, we can't tell who would still be reachable.

  Using grades from after the cutoff would leak future information. We also dropped fields with unclear timing, like fee status.
]

== The smallest class still counts equally

#grid(columns: (3fr, 2fr), gutter: 1em, align: horizon,
  image("/figures/eda/01_outcome_distribution.png", width: 100%, alt: "Training outcomes: 1,137 Dropout, 635 Enrolled, 1,767 Graduate."),
  [
    *4,424 students* from one higher education institution, labeled at the end of the normal program duration.

    *Macro-F1* averages the three class F1 scores equally. Each class F1 balances precision and recall.

    #text(size: 0.65em)[#link("https://doi.org/10.24432/C5MC89")[Realinho et al. (2021), UCI], CC BY 4.0.]
  ],
)

#speaker-note[
  *Sahil · 0:52–1:37 (0:45)*

  We got the data from UCI, cleaned up the column names and checked for missing values and duplicates. We found neither. We kept real zeros, like zero units passed.

  _[Point to the training counts.]_ Calling everyone Graduate would get about half the labels right while missing two whole groups. Macro-F1 gives each outcome an equal vote, so missing the smaller Enrolled group matters when we compare models.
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
  *Sahil · 1:37–2:12 (0:35)*

  _[Point to the medians, then the overlapping boxes.]_ Students who dropped out typically passed fewer units. Around five or six units, you can find both Enrolled and Graduate students, so one cutoff would mix those groups. We picked two measures up front: units for how much a student passed, and grade for how well they did.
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

Five-fold cross-validation · Rotate which group is scored, then average the scores

#speaker-note[
  *Sahil · 2:12–3:02 (0:50)*

  Logistic Regression gives each outcome a weighted sum. The highest score wins, with a linear boundary where top scores tie. One-hot encoding gives each program a flag so its code can't imply an order.

  We fit on four groups and score the fifth, rotating through the same five groups for each input set. _[Trace the gains.]_ The first jump tells us what the pair adds together. Fabian, how did we check how well the models generalize?
]

== Same students, two stages of evaluation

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
  *Fabian · 3:02–3:45 (0:43)*

  _[Trace both rows.]_ We match students so one model can't get an easier group. Stratifying keeps the class proportions similar.

  Scaling makes the Logistic Regression penalty comparable across numeric inputs. Each fit learns the scales from its training rows, so validation rows can't influence them. CV guides our choices. After refitting, the holdout checks the final pipelines on students we haven't used.
]

== Random Forest · More depth widens the gap

#align(center, image(visuals + "complexity_and_generalization.svg", width: 71%, alt: "Random Forest depth sweep. With the minimum leaf size and candidate feature fraction fixed, training macro-F1 reaches 1.000 at unlimited depth and validation improves by 0.004 over depth 10."))
#align(center)[#text(size: 0.8em)[
  *Selected* · 100 trees fixed before search · Unlimited depth · Min. leaf size 1 · 50% of encoded features per split
]]

#speaker-note[
  *Fabian · 3:45–4:41 (0:56)*

  A tree might split at two passed units, then split again on admission grade. Scaling preserves those splits. More depth makes finer partitions. That can reduce bias from oversimplifying, but a tree can also overfit by learning noise.

  _[Point to the two curves.]_ For this forest, the gap grows, but validation still edges up. We chose the settings with the best mean validation score. A smaller gap can still come with worse predictions. Now let's keep the trees deep and average more of them.
]

== More trees stabilize predictions

#align(center, image(visuals + "ensemble_stabilization.svg", width: 98%, alt: "On one validation fold, mean macro-F1 levels off around 0.60, while mean label disagreement with the full forest drops from 8.2 percent at 20 trees to 4.0 percent at 50 trees."))
#align(center)[One validation fold · 100 random orderings of the same fitted forest]

#speaker-note[
  *Fabian · 4:41–5:37 (0:56)*

  Bootstrap samples draw students with replacement. Each split also gets random candidate features. Those choices diversify the trees, so averaging their class probabilities reduces the influence of any one tree. That's the variance side of the trade-off. We keep flexible trees and average out some variability.

  _[Point left, then right.]_ We shuffled the same fitted trees and averaged progressively more. From twenty to fifty, macro-F1 is almost flat, while disagreement with the full forest roughly halves. At a hundred it must reach zero. Neither plot directly estimates variance across independently sampled training datasets.
]

== Semester-one data adds about 0.15 macro-F1

#align(center, image(visuals + "held_out_model_comparison.svg", width: 94%, alt: "Held-out macro-F1 rises from 0.455 to 0.604 for Logistic Regression, and from 0.447 to 0.602 for Random Forest."))
#align(center)[#text(size: 0.87em)[
  *First-semester CV macro-F1* · Logistic Regression 0.615 · Random Forest 0.620
]]

#speaker-note[
  *Fabian · 5:37–6:32 (0:55)*

  _[Pause on the paired bars.]_ Switching algorithms changes how the inputs are combined. Adding features changes what the model can see. Grades and passes may help because they show academic performance more directly than the enrollment fields. The gains were substantial for both models. Their tiny differences also reflect choices like tuning only the forest.

  The brief called for a Random Forest export. CV favored the first-semester forest, and its small lead over Logistic Regression may be optimistic because we tuned on those same folds. Mohamed, what do those similar test scores hide?
]

== Similar macro-F1, different errors

#grid(columns: (1.17fr, 1fr), gutter: 0.8em, align: horizon,
  [
    #image("../assets/forest-confusion.svg", width: 100%, alt: "Held-out first-semester Random Forest confusion matrix. Of 159 Enrolled students, 38 were predicted Enrolled, 66 Graduate, and 55 Dropout. Of 284 Dropout students, 188 were correctly identified.")
    #align(center)[#text(size: 0.8em)[Semester-one forest · *66 Enrolled → Graduate*]]
  ],
  [
    *Held-out dropout metrics*

    #text(size: 0.8em)[
      #table(
        columns: (1.55fr, auto, auto),
        inset: (x: 7pt, y: 5pt),
        table.header([*Inputs · Model*], [*Precision*], [*Recall*]),
        [Enrollment · LR], [0.560], [0.489],
        [Enrollment · RF], [0.525], [0.518],
        [Semester one · LR], [0.719], [*0.722*],
        [Semester one · RF], [0.699], [*0.662*],
      )
      LR = Logistic Regression · RF = Random Forest
    ]
  ],
)

#speaker-note[
  *Mohamed · 6:32–7:22 (0:50)*

  _[Point to the Enrolled row.]_ The forest got just 38 out of 159 right and most often mistook them for Graduates. The overlap in passed units could help explain that confusion. The matrix alone can't tell us.

  _[Point to the last two recall values.]_ At semester one, Logistic Regression caught 17 more of the 284 Dropout students when each model picked its top class. That's higher recall. Its precision was also slightly higher, so a greater share of its flags were correct. Whether acting on those flags would actually help is a separate question.
]

== Thank you & Live demo

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.15em, fill: rgb("#164c42"))[*Live demo · Open Streamlit*] \
  #text(size: 0.8em, link(demo-url)) \
  #text(size: 0.8em)[Predict the Enrolled example, then change approved units from 1 to 4 and predict again.]
]

#text(size: 0.88em)[
  *What we learned* \
  Semester-one inputs helped much more than switching models. \
  Deeper trees fit finer patterns. Averaging more trees stabilized predictions. \
  Similar macro-F1 scores hid differences in who was missed.
]

#table(
  columns: (1fr, 3fr),
  [*Sahil*], [Data preparation, EDA, Logistic Regression and feature-subset analysis],
  [*Fabian*], [Frozen split, metrics, tuning, model comparison and pipeline export],
  [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
)

#text(size: 0.8em)[*GitHub* #link(repo-url)]

#speaker-note[
  *Mohamed · 7:22–8:50 (1:28)*

  Semester results helped more than switching models. Deeper trees fit finer patterns. Averaging made predictions steadier. Similar scores still hid who got missed.

  _[Open Streamlit and load Enrolled. Submit and point to the result.]_ \
  The app runs the saved forest pipeline on raw inputs. Enrolled is this example's recorded outcome.

  Now I'll change approved units from one to four. \
  _[Submit again. Expected: Enrolled leads at 86% before the edit and Graduate at 49% after.]_

  Different tree paths flipped the prediction. These scores are uncalibrated. This shows one model response. The holdout measures performance. We can't infer what the change would do to a real student. Thanks. We're happy to take questions.

  *Q&A · 8:50–12:00 (3:10)*
]
