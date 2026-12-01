#import "../layouts/metropolis.typ": speaker-note, title-slide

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

  Hi, I'm Sahil. Fabian, Mohamed and I asked how much a first semester of academic results changes what we can predict about student outcomes.
]

== What changes after semester one?

How much does waiting for first-semester results improve predictions of recorded degree outcomes?

#align(center, image("../assets/feature-timing.svg", width: 95%, alt: "Enrollment and semester-one prediction cutoffs."))
#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [*18 inputs* \ Program, admission grade, age, and other enrollment fields],
  [*24 inputs* \ Adds six academic measures, including units passed and grade],
)

#speaker-note[
  *Sahil · 0:12–0:50 (0:38)*

  Imagine scoring the same student twice. At enrollment we know their program and admission grade. After one semester we also know how many units they passed and how they performed. How much does that extra information buy us?

  Giving the enrollment model second-semester grades would let it peek into the future. That's temporal leakage. We excluded semester two from both input sets, along with fields like fee status whose recording date we couldn't establish.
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
  *Sahil · 0:50–1:34 (0:44)*

  We got the data from UCI. We cleaned up the column names and checked the rows for missing values and duplicates. We found neither and kept valid zeros, like zero units passed.

  Our labels describe each student's status at the end of the normal program duration. Look at the training counts. A model that called everyone Graduate would be right about half the time and miss every Dropout and Enrolled student. So we use macro-F1. We calculate F1 separately for each outcome and average all three with equal weight. That gives the small Enrolled group a say in model selection.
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
  *Sahil · 1:34–2:10 (0:36)*

  Focus on the middle lines of the boxes. Students who dropped out typically passed fewer units. Now look at the Enrolled and Graduate boxes. Around five or six units, you can easily find either outcome. So one cutoff on passed units couldn't reliably tell these groups apart. We chose two measures up front: approved units for how much a student passed, and grade for how well they did. Could those two measures capture most of what the semester adds?
]

== Two measures recover about 80% of the CV gain

#table(
  columns: (2.35fr, 0.65fr, 1.25fr),
  table.header([*Fixed Logistic Regression*], [*Inputs*], [*CV macro-F1*]),
  [Enrollment only], [18], [0.492],
  [Enrollment + approved units and grade], [20], [*0.591*],
  [Enrollment + all semester-one inputs], [24], [0.615],
)

Same five training folds · *0.099* of the full *0.123* gain

#speaker-note[
  *Sahil · 2:10–3:00 (0:50)*

  We used Logistic Regression as a simple baseline. It adds up weighted inputs to give each outcome a score. The highest score wins. Where two winning scores tie, the boundary is linear in the encoded features.

  We kept the model settings and the cross-validation folds fixed, so the planned change was which inputs the model could use. Approved units and grade recovered about four fifths of the cross-validation gain from adding the whole semester. That's evidence about the pair together, alongside the enrollment inputs. We haven't measured what either variable contributes on its own. Fabian, how did the two full input sets compare on students we held out?
]

== Same students, two stages of evaluation

#grid(columns: (1fr, 1fr), gutter: 1.5em,
  [
    *3,539 students for development*

    Five matched, stratified folds for the feature study and forest tuning.

    Fit one-hot encoding and Logistic Regression scaling within each fold's training data.
  ],
  [
    *885 held-out students*

    Same test students for both models and both input sets.

    Fit final pipelines on the development set before scoring the holdout.
  ],
)

#speaker-note[
  *Fabian · 3:00–3:47 (0:47)*

  Matching the students and folds keeps differences in who gets tested from driving the comparison. Stratification preserves roughly the same class proportions, so even the smaller Enrolled group is represented in each fold.

  A program code is an ID. One-hot encoding gives each program its own flag and avoids an artificial order. We scale numeric inputs for Logistic Regression so the penalty on coefficients acts on comparable units. Each fold learns its own scaling from training rows because even the mean and standard deviation would leak information if we included validation rows. The holdout gives us a separate check after making our choices.
]

== More depth widens the generalization gap

#align(center, image(visuals + "complexity_and_generalization.svg", width: 77%, alt: "With the minimum leaf size and candidate feature fraction fixed, training macro-F1 reaches 1.000 at unlimited depth and validation improves by 0.004 over depth 10."))

#speaker-note[
  *Fabian · 3:47–4:42 (0:55)*

  A tree picks a threshold, like “approved units at most two,” to make the outcomes within each branch more alike. Each branch can then split again, say on admission grade. Those thresholds carve the feature space into smaller regions. Scaling preserves the order of the values and the available splits, so we skip it for trees.

  We tuned depth, minimum leaf size and the number of candidate features. Here only depth changes. Deeper trees can fit more specific groups. With no depth limit, training macro-F1 reaches one. Validation still edges up by four thousandths from depth ten. The widening gap shows how little of the extra training fit carried over.
]

== More trees stabilize predictions

#align(center, image(visuals + "ensemble_stabilization.svg", width: 98%, alt: "On one validation fold, mean macro-F1 levels off around 0.60, while mean label disagreement with the full forest drops from 8.2 percent at 20 trees to 4.0 percent at 50 trees."))
#align(center)[One validation fold · 100 random orderings of the same fitted forest]

#speaker-note[
  *Fabian · 4:42–5:35 (0:53)*

  Each tree trains on a bootstrap sample, a draw of students with replacement. It considers a random subset of features at each split. That makes the trees more diverse. Averaging their class probabilities makes the final label less dependent on any one tree.

  We shuffled the same hundred fitted trees and averaged the first twenty, fifty, and so on. On the left, macro-F1 is near its plateau at twenty trees. On the right, disagreement with the full forest roughly halves between twenty and fifty. Predictions settle even as performance levels off. We're measuring sensitivity to which trees we include in this one fit. Agreement at a hundred trees is guaranteed.
]

== Semester-one data adds about 0.15 macro-F1

#align(center, image(visuals + "held_out_model_comparison.svg", width: 75%, alt: "Held-out macro-F1 rises from 0.455 to 0.604 for Logistic Regression, and from 0.447 to 0.602 for Random Forest."))
#align(center)[#text(size: 0.8em)[
  #table(
    columns: (1.36fr, 1.3fr, 1fr, 1fr),
    inset: (x: 7pt, y: 4pt),
    table.header([*Held-out inputs*], [*Model*], [*Dropout precision*], [*Dropout recall*]),
    [Enrollment], [Logistic Regression], [0.560], [0.489],
    [Enrollment], [Random Forest], [0.525], [0.518],
    [Enrollment + semester one], [Logistic Regression], [0.719], [0.722],
    [Enrollment + semester one], [Random Forest], [0.699], [0.662],
  )
]]

#speaker-note[
  *Fabian · 5:35–6:32 (0:57)*

  Compare the bars within each model. The extra semester-one inputs improved both scores by about fifteen hundredths. At either cutoff, the scores of the two models differed by less than one hundredth. What the model saw mattered much more than which pipeline we used. That comparison bundles model family with other choices, like tuning the forest while keeping Logistic Regression fixed.

  We exported the first-semester forest, which scored best in cross-validation. Its small lead over Logistic Regression could be optimistic because we tuned the forest on those same folds. The export includes preprocessing, so the app can take raw inputs. Mohamed, what do those similar test scores hide?
]

== Similar macro-F1, different errors

#grid(columns: (1.25fr, 1fr), gutter: 0.8em, align: horizon,
  image("../assets/forest-confusion.svg", width: 100%, alt: "Held-out first-semester Random Forest confusion matrix. Of 159 Enrolled students, 38 were predicted Enrolled, 66 Graduate, and 55 Dropout. Of 284 Dropout students, 188 were correctly identified."),
  [
    *Enrolled → Graduate* was the forest's most frequent error (66 students).

    *Dropout students missed* (out of 284) \
    79 by Logistic Regression \
    96 by Random Forest
  ],
)

#speaker-note[
  *Mohamed · 6:32–7:24 (0:52)*

  Start with the Enrolled row. The forest got just 38 out of 159 right and called 66 of them Graduate. Remember how much their passed-unit counts overlapped? That might help explain why they're hard to separate, although the matrix can't tell us what caused those errors.

  For outreach, recall asks what share of actual Dropout cases you'd catch. Logistic Regression caught 17 more when each model picked its highest-scored outcome. Its precision was also slightly higher, so a larger share of its flags were correct. We lack individual withdrawal dates, so we can't tell whether a semester-one prediction would leave time to act.
]

== Thank you & Live demo

#block(width: 100%, fill: rgb("#e7f2ef"), inset: 9pt, radius: 3pt)[
  #text(size: 1.15em, fill: rgb("#164c42"))[*Live demo · Open Streamlit*] \
  #text(size: 0.8em, link(demo-url)) \
  #text(size: 0.8em)[Predict the Enrolled example, then change approved units from 1 to 4 and predict again.]
]

#text(size: 0.88em)[*Takeaway* · Semester-one results helped both models. Check who each model still misses.]

#table(
  columns: (1fr, 3fr),
  [*Sahil*], [Data preparation, EDA, Logistic Regression and feature-subset analysis],
  [*Fabian*], [Frozen split, metrics, tuning, model comparison and pipeline export],
  [*Mohamed*], [Streamlit integration, deployment, prediction checks and error analysis],
)

#text(size: 0.8em)[*GitHub* #link(repo-url)]

#speaker-note[
  *Mohamed · 7:24–8:50 (1:26)*

  Let's open the Enrolled example. That's the recorded outcome. The app feeds only the input fields to the fitted pipeline we evaluated. \
  _[Submit the original profile. Point to the top class and probability.]_

  Now I'll change approved units from one to four. \
  _[Submit again. Local check: Enrolled leads at 86% before the edit and Graduate leads at 49% after it.]_

  The edit sends the profile down different paths in some trees, which changes the highest-scoring class. These probabilities are uncalibrated model scores. Editing the input shows how the model responds, and tells us nothing about what would happen to a real student. We measured performance on the 885 held-out students.

  Semester-one results helped both models much more than switching between them. To judge whether those predictions are useful, we also have to look at who gets missed. Thanks for listening. We're happy to take questions.

  *Q&A · 8:50–12:00 (3:10)*
]
