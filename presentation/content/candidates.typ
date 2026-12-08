#import "../layouts/metropolis.typ": diagram-arrow, diagram-step, feature-timeline, speaker-note, title-slide
#import "../layouts/candidate-figure.typ": candidate-figure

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

#candidate-figure("A1", "held-out-accuracy.svg",
  "Logistic Regression rises from 57.5% to 71.4% accuracy and Random Forest from 56.0% to 70.4%.",
  [885 held-out students · Accuracy],
)

#speaker-note[
  Both model families gain about 14 percentage points with semester inputs.
  The two families differ by 1.5 points or less at either prediction time on this holdout.
]

== Semester data from 350 beat enrollment data from 2,800

#candidate-figure("A2", "candidates/a2.svg",
  "With semester inputs and 350 students, validation accuracy is 67.7% for Logistic Regression and 68.4% for Random Forest. With enrollment inputs and 2,800 students, it is 60.0% and 57.8%.",
  [Five-fold cross-validation · Training students per fold · Model settings fixed],
)

#speaker-note[
  Both models score higher with first-semester inputs using an eighth as many training students.
  These endpoints come from the learning curves on the original training folds.
]

== The forest recognizes more of every outcome

#candidate-figure("A3", "candidates/a3.svg",
  "Side-by-side Random Forest confusion matrices. The share of actual Dropouts correctly predicted rises from 52% to 66%, Enrolled from 10% to 24%, and Graduate from 75% to 90%.",
  [Random Forest · 885 held-out students · Percent within each actual outcome],
)

#speaker-note[
  Recall rises for all three classes. Enrolled remains hardest to identify.
  The outlined diagonal shows correct predictions within each actual outcome.
]

== Semester results fix more predictions than they break

#candidate-figure("A4", "candidates/a4.svg",
  "Logistic Regression corrects 168 predictions and loses 45 correct predictions. Random Forest corrects 182 and loses 55.",
  [Enrollment → First semester · Same 885 held-out students],
)

#speaker-note[
  The gain in accuracy combines changes in both directions. The forest gains 182 correct predictions and loses 55 for a net gain of 127 students.
  The comparison pairs each student's two predictions.
]

== Beyond depth 10, validation barely improves

#candidate-figure("B1", "depth-comparison.svg",
  "From depth 5 to 10 to unlimited, mean training macro-F1 is 0.617, 0.888, and 1.000, while mean validation macro-F1 is 0.572, 0.616, and 0.620.",
  [First-semester Random Forest · Five-fold cross-validation · Other settings fixed],
  width: 85%,
)

#speaker-note[
  Removing the depth limit after depth 10 raises mean training macro-F1 by 0.112 and validation macro-F1 by 0.004.
  These validation scores were also used to choose the forest settings.
]

== The forest pulls ahead with more flexible trees

#candidate-figure("B2", "candidates/b2.svg",
  "The single tree scores .518 versus .510 for the restricted forest. With smaller leaves and more split candidates the forest leads .616 to .558 at depth 10 and .620 to .552 at unlimited depth.",
  [First-semester inputs · Five-fold cross-validation · Settings matched within each pair],
)

#speaker-note[
  The forest trails by 0.008 macro-F1 under the restrictive settings and leads by about 0.06–0.07 under the flexible settings.
  Minimum leaf size and candidate-feature count change together across the two depth-10 rows. Bootstrap fitting and probability averaging both differ between models.
]

== Scores level off while predictions keep stabilizing

#candidate-figure("B3", "candidates/b3.svg",
  "Mean macro-F1 rises from .534 at one tree to .598 at 20 and is .597 at 100. Disagreement with the full forest drops from 8.2% at 20 trees to 4.0% at 50.",
  [One forest · One validation fold · 100 tree orders · Bands span the 10th–90th percentiles],
)

#speaker-note[
  Additional trees mostly make predictions agree more closely with the full forest once mean macro-F1 levels off.
  Disagreement reaches zero by construction. The bands describe different orders of the same fitted trees on one validation fold.
]

== Same two inputs, different decision boundaries

#candidate-figure("B4", "candidates/b4.svg",
  "Three decision-region maps with units passed on the vertical axis and admission grade on the horizontal axis. Logistic Regression gives straight boundaries, the tree gives steps, and the forest gives finer steps.",
  [
    Background = prediction · Dots = actual outcome (#text(fill: rgb("#a63d22"))[*Dropout*] ·
    #text(fill: rgb("#6a45a0"))[*Enrolled*] ·
    #text(fill: rgb("#007267"))[*Graduate*])
  ],
)

#speaker-note[
  Logistic Regression produces straight boundaries. The tree and forest give stepped boundaries, with finer partitions for the forest.
  These supplementary models use only admission grade and units passed, with one cross-validation fold and depth 5 for the tree and forest. The dots are jittered vertically for display.
]

== The forest relies less on enrollment inputs after semester one

#candidate-figure("C1", "candidates/c1.svg",
  "Shuffling enrollment inputs reduces macro-F1 by .134 at enrollment and .056 after the first semester. Shuffling semester inputs after the first semester costs .262.",
  [Random Forest · Grouped permutation · Mean across five validation folds],
)

#speaker-note[
  The first-semester forest loses much more macro-F1 when academic inputs are shuffled than when enrollment inputs are shuffled.
  Each group is moved together. The two prediction times use separately fitted forests, and shuffling can break relationships across groups.
]

== Shuffling the academic pair together hurts more

#candidate-figure("C3", "candidates/c3.svg",
  "Shuffling units passed or grade separately yields a combined loss of .220 macro-F1. Shuffling them as a pair yields a loss of .257.",
  [First-semester Random Forest · Mean across five validation folds],
)

#speaker-note[
  The joint loss exceeds the sum of the individual losses. Shuffling either feature alone leaves a correlated measure of progress in place.
  The sum uses the unrounded individual losses.
  The paired shuffle preserves the relationship between the two features and can disrupt relationships with other inputs. These are model-reliance scores.
]

== Misclassified Enrolled students overlap other outcomes

#candidate-figure("D1", "candidates/d1.svg",
  "Each row shows the distribution of units passed for an actual or prediction-defined group. Enrolled students predicted Dropout pass a median of three units, compared with two for actual Dropouts. Enrolled students predicted Graduate and actual Graduates both have a median of six.",
  [First-semester Random Forest · Out-of-fold predictions · Percent within each row],
)

#speaker-note[
  Enrolled students predicted Graduate often have similar counts of units passed to actual Graduates. Those predicted Dropout cluster lower.
  The three arrows start at the actual Enrolled outcome and point to the predicted outcomes. Cells below 4.5% are shaded without labels.
  The groups are defined using model predictions that already depend on academic inputs. The overlap is descriptive and cannot establish why students were misclassified.
]

== Class weighting lifts Enrolled recall mainly for Logistic Regression

#candidate-figure("D2", "candidates/d2.svg",
  "With balanced weights, mean Enrolled recall rises by 30.2 and 25.5 percentage points for Logistic Regression at enrollment and first semester, and by 1.6 and 0.5 points for Random Forest.",
  [Five-fold cross-validation · Same settings and decision rule within each pair],
)

#speaker-note[
  Balanced class weights have a much larger effect on Enrolled recall for Logistic Regression at both prediction times.
  The experiment changes the training weights and retains the highest-score decision rule. It does not isolate what makes the forest less responsive.
]

== Better Enrolled recall comes with trade-offs

#candidate-figure("D3", "candidates/d3.svg",
  "Balanced Logistic Regression gains Enrolled recall and macro-F1 while losing Enrolled precision, accuracy, and a small amount of Enrolled ROC-AUC.",
  [First-semester Logistic Regression · Five-fold cross-validation],
)

#speaker-note[
  With balanced weights, Enrolled recall rises from 25.0% to 50.6%, and macro-F1 rises from .615 to .635. Precision and accuracy fall because the model assigns Enrolled more often and adds false positives.
  Enrolled one-vs-rest ROC-AUC, which measures ranking across cutoffs, falls slightly. The weighting comparison is exploratory.
]

== About 60% fewer false Dropout flags at similar recall

#candidate-figure("D5", "candidates/d5.svg",
  "At 80.4% and 80.3% Dropout recall, the enrollment and semester forests flag 1,248 and 501 other students, respectively.",
  [Random Forest · Thresholds chosen and evaluated on the same out-of-fold scores],
)

#speaker-note[
  The semester inputs reduce flags for students with other outcomes from 1,248 to 501 while reaching about 80% Dropout recall.
  The thresholds were selected and evaluated on the same pooled cross-validation predictions. This comparison illustrates workload on these data and does not measure outreach effects.
]

== Under the same cap, 209 more Dropouts flagged

#candidate-figure("D5-alt", "candidates/d5-alt.svg",
  "Under a 25% capacity cap, the enrollment forest flags 481 eventual Dropouts and 382 other students. The semester forest flags 690 eventual Dropouts and 179 other students.",
  [Random Forest · Pooled out-of-fold scores · 25% flagging cap],
)

#speaker-note[
  The semester forest identifies 690 eventual Dropouts compared with 481 within nearly equal flag volumes.
  Tied forest scores leave totals of 863 and 869 below the cap of 884. Thresholds were chosen and evaluated on the same pooled predictions.
]

== Enrolled students span the range of early progress

#candidate-figure("E1", "candidates/e1.svg",
  "Outcome shares by fraction of registered units passed. Among students who passed at least half but fell short of passing all, 29% dropped out, 28% were recorded as Enrolled, and 43% graduated. Among those who passed every unit, 80% graduated.",
  [First-semester units passed as a share of units registered · 3,539 training students],
)

#speaker-note[
  About 58% of students whose recorded outcome was Enrolled fall in the group that passed at least half but fell short of passing all. All three outcomes are common in this group.
  Students with zero registered units have a mixed outcome profile and form their own row. Percentages below 8% are shown without labels. These groups describe observed overlap in early progress.
]

== Both models separate Dropout from Graduate best

#candidate-figure("E2", "candidates/e2.svg",
  "At enrollment and after the first semester, both models rank Dropout against Graduate more reliably than either pair involving Enrolled. After the first semester, Dropout versus Graduate scores 92% for Logistic Regression and 91% for Random Forest. Pairs involving Enrolled score 76–83%.",
  [Pairwise ranking · Five-fold out-of-fold predictions · 50% is chance],
)

#speaker-note[
  For each outcome pair, compare the models' scores for students who actually had one of those two outcomes. We divide the first outcome's score by the sum of the two scores, then compute ROC-AUC. Ties count as half, including one pair of scores that were both zero in the export.
  The ordering holds for these two fitted model families. The results describe difficulty given the recorded inputs and models we tested.
]

== The dropout gap by age shrinks when students pass all units

#candidate-figure("E3", "candidates/e3.svg",
  "Overall dropout rates are 21% for ages 20 and under and 47% for ages 21 and above. Among students who pass some units, the rates are 24% and 49%. Among those who pass every unit, the rates are 8% and 11%.",
  [3,539 training students · Semester groups exclude zero registrations],
)

#speaker-note[
  At enrollment, age and program were the forest's two strongest individual predictors in the saved shuffle analysis. Age had a bigger drop in reliance after semester results became available. Program still contributed, and admission grade had a smaller measured contribution at both prediction times.
  Students with some passes still show a large age gap. The comparisons are descriptive and age may track other differences between student groups.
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
