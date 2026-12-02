# Data dictionary and feature-timing audit

**Source:** UCI dataset 697, *Predict Students' Dropout and Academic Success*
([variable API](https://archive.ics.uci.edu/api/dataset?id=697), retrieved 2 December 2026),
CC BY 4.0. The documented data contain 4,424 anonymized student records, 36
features and `Target`. The processed CSV has no missing cells or duplicate rows.

`data/processed/category_labels.json` contains the complete UCI mappings for all
coded categorical fields. It is reusable by the Streamlit app: values stay as
original numeric codes for model input, while the UI can show `code - label`.
Where a mapping is long, this dictionary names the mapping key rather than
repeating it in the table. Do not interpret codes as ordered numbers.

## Timing decisions

- **Enrollment:** documented enrollment/application, demographic and prior-study
  variables judged available by the enrollment prediction cutoff.
- **End of first semester:** first-semester curricular-unit counts and grade.
- **Excluded / uncertain:** target, all second-semester outcomes, and fields for
  which the source does not establish a fixed observation time for each student.
  Finance/status and macroeconomic columns are deliberately not model inputs.
- `0` is a valid observed value in curricular-unit counts and is never treated as
  missing.

| Original column | Meaning / unit documented by UCI | Physical / semantic type | Earliest timing | Scenario use |
|---|---|---|---|---|
| Marital status | Marital-status category; see mapping | int / categorical | enrollment | both |
| Application mode | Application-route category; see mapping | int / categorical | enrollment | both |
| Application order | Choice order, 0 = first through 9 = last | int / numeric | enrollment | both |
| Course | Degree-programme category; see mapping | int / categorical | enrollment | both |
| Daytime/evening attendance | 1 = daytime, 0 = evening | int / categorical | enrollment | both |
| Previous qualification | Prior-qualification category; see mapping | int / categorical | enrollment | both |
| Previous qualification (grade) | Prior-qualification grade, 0–200 | float / numeric | enrollment | both |
| Nacionality | Nationality category; source spelling retained; see mapping | int / categorical | enrollment | both |
| Mother's qualification | Parent education category; see mapping | int / categorical | enrollment | both |
| Father's qualification | Parent education category; see mapping | int / categorical | enrollment | both |
| Mother's occupation | Parent occupation category; see mapping | int / categorical | enrollment | both |
| Father's occupation | Parent occupation category; see mapping | int / categorical | enrollment | both |
| Admission grade | Admission grade, 0–200 | float / numeric | enrollment | both |
| Displaced | 1 = yes, 0 = no | int / categorical | enrollment | both |
| Educational special needs | 1 = yes, 0 = no | int / categorical | enrollment | both |
| Debtor | 1 = yes, 0 = no | int / categorical | uncertain | exclude both; status may change |
| Tuition fees up to date | 1 = yes, 0 = no | int / categorical | uncertain | exclude both; status may change |
| Gender | 1 = male, 0 = female | int / categorical | enrollment | both |
| Scholarship holder | 1 = yes, 0 = no | int / categorical | uncertain | exclude both; status may change |
| Age at enrollment | Student age at enrollment, years | int / numeric | enrollment | both |
| International | 1 = yes, 0 = no | int / categorical | enrollment | both |
| Curricular units 1st sem (credited) | Number credited in semester one | int / numeric count | end first semester | first semester only |
| Curricular units 1st sem (enrolled) | Number enrolled in semester one | int / numeric count | end first semester | first semester only |
| Curricular units 1st sem (evaluations) | Number of semester-one curricular-unit evaluations | int / numeric count | end first semester | first semester only |
| Curricular units 1st sem (approved) | Number of semester-one curricular units approved | int / numeric count | end first semester | first semester only |
| Curricular units 1st sem (grade) | Semester-one average grade, 0–20 | float / numeric | end first semester | first semester only |
| Curricular units 1st sem (without evaluations) | Number of semester-one units without evaluations | int / numeric count | end first semester | first semester only |
| Curricular units 2nd sem (credited) | Number credited in semester two | int / numeric count | end second semester | exclude both; future information |
| Curricular units 2nd sem (enrolled) | Number enrolled in semester two | int / numeric count | end second semester | exclude both; future information |
| Curricular units 2nd sem (evaluations) | Number of semester-two evaluations | int / numeric count | end second semester | exclude both; future information |
| Curricular units 2nd sem (approved) | Number of semester-two units approved | int / numeric count | end second semester | exclude both; future information |
| Curricular units 2nd sem (grade) | Semester-two average grade, 0–20 | float / numeric | end second semester | exclude both; future information |
| Curricular units 2nd sem (without evaluations) | UCI describes this as number without evaluations; the source text appears to contain a semester typo | int / numeric count | end second semester | exclude both; future information |
| Unemployment rate | Unemployment rate, percent | float / numeric | uncertain | exclude both; per-student observation time not established |
| Inflation rate | Inflation rate, percent | float / numeric | uncertain | exclude both; per-student observation time not established |
| GDP | Gross domestic product; unit not specified by UCI | float / numeric | uncertain | exclude both; per-student observation time not established |
| Target | Recorded `Dropout`, `Enrolled` or `Graduate` status at the normal course duration | string / target | outcome | never an input |

## Categorical mapping keys

The JSON contains keys for `Marital status`, `Application mode`, `Course`,
`Daytime/evening attendance`, `Previous qualification`, `Nacionality`, parental
qualification and occupation, `Gender`, and all documented yes/no status fields.
The target labels are strings, not encoded values. The mappings are copied from
the UCI variable descriptions; unknown codes must be displayed as codes rather
than guessed labels.

## Scope and limitations

The data are from one Portuguese institution and several source systems, for
students enrolled from 2008/09 to 2018/19. They describe retrospective recorded
outcomes, not the date of dropout, intervention eligibility, or a causal effect
of any input. Sensitive attributes are included as documented variables; they
must not be interpreted as causes or used for punitive decisions.
