# Preregistration addendum A1: extended pipeline set and component ablation

**Status: RULES FROZEN** (commit message `FROZEN A1-rules`), before the methods of any A1 full text were read.
Result of the venue rule: 4 records enter A1 (S002, S016, S045, S080; `venue_ranks.csv`). A second freeze (`FROZEN A1-specs`) fixes the per-pipeline specification table before any extended pipeline is run.

**Timing, stated honestly.** This addendum was written **after** the primary results for P1–P8 were known (H1 supported for the
reference study only; H2 primary not supported, see `docs/RESULTS_VERDICT.md`). It was written **before** any extended pipeline
was specified, implemented or run, and before any of their full texts were read for methods. Nothing here changes the
preregistered H1–H6 or their verdicts: the extended analyses are a separate, secondary family.

## 1. Why
The primary audit covers 8 published pipelines. The systematic review (`systematic_review/`) found 30 eligible or possibly
eligible records, so 22 records are not yet audited. Auditing all eligible pipelines turns the study from a sample of the
literature into the whole of it, and allows literature-level statements (reported vs fair performance; which pipeline components
matter).

## 2. Which pipelines
**Population:** every record with final title/abstract decision *include*, *full text* or *uncertain* in
`screening_3way.csv` that is not already P1–P8 (22 records; list in `systematic_review/fulltext_inventory.csv`).

**Venue rule (set by the corresponding author before any extended full text was read for methods):** a record
enters A1 only if it appeared in
- a journal ranked **Q1 by SCImago (SJR)** in at least one of its subject categories, for its publication year (or the latest
  ranked year if that year is not yet ranked); or
- a conference ranked **A\* by CORE** (latest edition, CORE2023).

Records below the rule stay in the PRISMA flow as "excluded: venue below the A1 rule", with venue and rank recorded. The
primary set P1–P8 is preregistered and is not filtered by this rule. Its venue ranks are reported alongside, for comparison.
Venue ranks are looked up and recorded in `systematic_review/venue_ranks.csv` (source, year, category, rank)
before any A1 pipeline is specified.

**Full-text eligibility:** criteria 1–4 of `ELIGIBILITY.md`, applied to the full text. A record whose full text shows a different
dataset, imaging input, or features not in the TCGA table is excluded with the reason recorded (PRISMA full-text stage).

**Reproducibility grade**, assigned from the full text alone, before implementation:
- **R1, fully specified:** features, preprocessing, resampling, model, and hyper-parameters or the tuning procedure are stated.
- **R2, partly specified:** at least the feature set and the model family are stated, but some steps are missing. The gaps are
  filled by the library defaults of the stated software (or scikit-learn if none is stated), and each gap is listed. The
  pipeline is flagged *approximate* in every table.
- **R3, not reproducible:** the model family or feature set is not stated, the method cannot be run with open Python libraries
  within the Kaggle budget (for example quantum hardware), or it needs inputs we do not have. These are reported, not run.

The share of R1/R2/R3 is itself a reported result.

**One pipeline per paper:** the paper's own headline model (the one its abstract or conclusion reports). If the paper does
not name one, the model with its best reported test result is used. A second pipeline from the same paper is not added.

## 3. How each pipeline is evaluated
Same as P1–P8, unchanged:
- **Protocol:** frozen splits; nested cross-validation with 5 outer folds × 5 repeats (each repeat a different random split and
  seed, so 25 fits per pipeline) and 4 inner folds for tuning. Every fitted step stays inside training folds (fair mode).
- **Cohorts:** TCGA (primary), MSK and GLASS. CGGA is secondary, as before.
- **Reference:** LR(age + IDH).
- **Fingerprint:** a specification version `ext-A1` is stored with every unit, so results from different specifications are never
  mixed.
- **Tuning:** hyper-parameters as stated by the paper. If the paper states a grid or search, a grid of at most 12 configurations
  covering its stated ranges. Otherwise the stated values, or defaults (R2).

## 4. Extended hypotheses (secondary family A1)
- **H1-A1:** for each extended pipeline that reports a single-split accuracy, the reported value lies above the 95th
  percentile of its 1,000-split lottery (same procedure as H1).
  - Reported: the count and share of pipelines that pass.
  - Descriptive: the median percentile over all testable pipelines (P1–P8 and A1).
  - Caveat, stated with the result: a re-implementation that is weaker than the original pushes the reported value up the
    percentile scale, so a high percentile is not evidence of selective reporting by itself.
- **H2-A1:** the best pipeline of the combined set (P1–P8 and A1, by fair pooled out-of-fold TCGA AUC) is within ±0.02 AUC of
  LR(age + IDH). Uses the same estimator, TOST and margin as H2.
  - Reported with it: the number of pipelines that are individually equivalent.
  - The preregistered H2 verdict (P1–P8) is not changed by H2-A1.
- **L-A1, literature gap (descriptive):** for every pipeline, the reported metric minus our fair estimate of the same metric
  (accuracy or AUC). Reported as a median and range, by evaluation protocol (single split vs cross-validation), and by
  reproducibility grade.

## 5. Component ablation (secondary, descriptive)
For every implemented pipeline (P1–P8 and A1) with at least two components, we run one variant per component, each removing or
replacing exactly one component:

| Component | Ablation |
|---|---|
| Oversampling (SMOTE etc.) | removed |
| Feature selection | removed (all shared features) |
| Hyper-parameter tuning | removed (library defaults) |
| Ensemble | replaced by its best single member (chosen inside the inner folds) |
| Final model | replaced by logistic regression on the pipeline's own features |

- **Where:** TCGA, the same frozen 5 × 5 splits.
- **Outcome:** AUC of the variant minus AUC of the full pipeline. Fold-averaged, with a 90 % Nadeau–Bengio corrected interval.
- **Summary:** per component type across pipelines (median and range), with the components that change AUC by more than 0.01
  named.
- No hypothesis test is attached, and it is reported as descriptive.

## 6. Multiplicity and reporting
- **Multiplicity:** Holm correction within the A1 family (DeLong tests vs the reference). The equivalence decisions use the
  90 % interval, as in H2.
- **Reporting:** every result is reported whatever its direction, including pipelines that cannot be reproduced and
  ablations that change nothing.
- **Change control:** if anything in this addendum must change after `FROZEN A1-rules`, a dated deviation row is added to
  `docs/PREREGISTRATION.md`.

## 7. What does not change
H1–H6, their criteria, estimators and verdicts; the P1–P8 specifications (`fulltext`); and H3–H6 and their analyses.
