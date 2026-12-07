# Hypothesis verdicts (H1–H6)

Source: `results/full/S6/tables/` built from the validated runs (sync: 7 promoted, 0 quarantined; preflight GO).
Runs: S1–S3, S5 on 091bac7; S4 TCGA / MSK+GLASS CPU on 4c4bf45; S4 GPU on 203ad75. Rules: findings that fail are reported as failed
(plan §B decision rule); wording follows the frozen scope rules ("not reproduced under the documented implementation", no claim that a study is invalid).

| H | Preregistered criterion | Result | Verdict |
|---|---|---|---|
| H1 Reproduction | for each re-run pipeline, the reported headline accuracy lies above the 95th percentile of its random-split distribution (documented implementation) | Full-text specifications (D-FULLTEXT), 1,000 random stratified splits each, run aa6d00d. Percentile (splits reaching the reported accuracy; exact 95 % CI of that share): P1 (reference study) **99.8** (2/1,000; 0.02–0.72 %). P5 **93.6** (64/1,000; 5.0–8.1 %). P2 **92.3** (77/1,000; 6.1–9.5 %). P7 **89.9** (101/1,000). P4 **48.5** (515/1,000). P3, P6, P8 report no single-split accuracy → not testable. Earlier, with abstract-based approximations, P5 was at 99.5; its documented tuned settings move it to 93.6 | **Supported for the reference study only (1 of 5 testable)**; not supported as a general claim. P2–P7 reported accuracies are plausible favourable splits (top 5–10 %); P4's is typical. A tail value is not evidence of misconduct |
| H2 Shortcut | best published pipeline within ±0.02 AUC of LR(age+IDH) under the fair protocol (TOST) | **Primary** (TCGA, fair mode, pooled out-of-fold AUC, run aa6d00d): best published pipeline = **P2** (fair AUC 0.921), Δ **+0.012**, 90 % CI **0.000 to 0.024** → upper bound exceeds the margin → **not equivalent**. 7 of 8 published pipelines are individually equivalent (P1 Δ 0.000, P3 0.003, P4 0.001, P5 0.007, P6 0.006, P7 −0.005, P8 0.008). No pipeline is significantly better than LR(age+IDH) after Holm (all p = 1.0). **Sensitivity** (fold-averaged, corrected t, S-T16): 0/8 equivalent on TCGA (Δ 0.006–0.021). MSK pooled 0/8 equivalent (Δ up to +0.042); GLASS pooled 0/8 (fold-averaged 3/8: P3, P4, P5) | **Not supported under the preregistered rule** (the best pipeline misses the margin by 0.004). Earlier verdict ('supported, primary') was based on abstract-based P2–P8 and is superseded. Report: published pipelines gain at most ~0.01–0.02 AUC over age + IDH on TCGA and none significantly; the gap is larger in MSK |
| H3 Leakage optimism | at least one leakage practice inflates accuracy or AUC by > 0.01 | **Preregistered analysis** (TCGA, random forest, 1 seed): SMOTE before the split AUC **+0.021**, accuracy +0.022; scaling +0.000; feature selection −0.004. **Sensitivity** (D-H3-SENS, `tools/h3_sensitivity.py`, 3 cohorts × 3 models × 10 seeds): SMOTE before the split *as leaky papers score it* (CV over the resampled set, synthetic points in the test folds): mean Δ above 0.01 in 8 of 9 cohort-model cells, 95 % CI above 0.01 in 7 (TCGA RF +0.020, HistGB +0.020, LR +0.006; MSK +0.025 to +0.064; GLASS +0.012 to +0.019). Scored on **real patients only** (synthetic points from all data kept in training): Δ +0.003 to +0.018, above 0.01 only in MSK (RF +0.018, HistGB +0.010). Feature selection and scaling before the split: ≤ 0.005 everywhere | **Supported, mechanism qualified**: the reported optimism comes mostly from scoring on synthetic near-copies of test patients, and only partly from leakage into training (real-patient Δ ≈ +0.003 to +0.018). Feature selection and scaling before the split do not matter on this table |
| H4 Label validity | rule-based WHO CNS5 conflicts ≥ 10 % in TCGA and MSK; IDH-wt survival C-index of the historical label ≤ 0.60 in all cohorts | Type conflicts TCGA 92/820 (**11.2 %**), MSK 69/569 (**12.1 %**); grade TCGA 10.1 %, MSK 9.5 %; GLASS 4.6 % / 2.3 %. IDH-wt C-index of the label: TCGA **0.548** (95 % bootstrap CI 0.525–0.570; 248 events / 389), MSK **0.493** (0.461–0.525; 170 / 419), GLASS **0.523** (0.500–0.547; 154 / 173); every upper bound is below the 0.60 criterion. Age alone 0.64 / 0.62 / 0.62; label minus age is negative with the CI excluding 0 in all three. Wording: the label shows no useful additional prognostic discrimination in IDH-wildtype tumours (not 'no effect') | **Supported** (H4 is data-informed: reported as descriptive/replication) |
| H5 Explanation stability | for ≥ 3 non-IDH genes the attribution sign differs in ≥ 20 % of near-equally accurate models | TCGA (Kernel SHAP, 14 near-equally accurate fits = **3 model types** (GB, LR, reference-style stacking) × seeds): **8** sign-unstable genes (ATRX, EGFR, CIC, PIK3CA, FUBP1, RB1, BCOR, FAT4); averaging each model type over its seeds (stricter reading): **6** (ATRX, EGFR, CIC, FUBP1, BCOR, FAT4). MSK 2 (NF1, BCOR; 5 model types); GLASS **2** (NF1, NOTCH1; previously 4, see D-H5-NAN). Only TP53, PTEN (and IDH, SMARCA4, MUC16 where measured) keep one sign in all three cohorts. Rank agreement: median Kendall τ 0.71 (TCGA SHAP), 0.49 (permutation) | **Supported** under both readings (8 or 6 ≥ 3). Caveat: in TCGA only 3 model types are near-equally accurate, so 'models' are mostly seeds of 3 types |
| H6 Transport | genes beyond age+IDH add < 0.02 AUC externally | LR(all genes) − LR(age+IDH), 6 source→target pairs: 0.004, 0.000, 0.001, −0.007, 0.004, **0.021** (GLASS→MSK) | **Supported in 5/6 pairs**; the exception has MSK as target |

## Other key results
- **Site–label structure (TCGA):** 43/43 sites single-class; leave-site-out AUC 0.900 vs random patient CV 0.913 → small shortcut potential; no causal claim.
- **Best models (mean AUC over 5 repeats):** TCGA TabPFN v2 0.920; MSK EBM 0.865; GLASS MLP 0.965; most models within ~0.01 of the best.
- **Fair TCGA AUC of the reference pipeline:** 0.907 ± 0.006 (reported 0.96).

## Why MSK differs (EXPLORATORY, post hoc — `tools/explore_cohort_gap.py`, `results/full/EXPLORATORY/`)
- MSK `AGE` is cBioPortal "Diagnosis Age" (checked via the cBioPortal API), the same definition as TCGA → **not** an age-definition artefact.
- Within IDH-wildtype patients, age separates the historical GBM/LGG label poorly in MSK (AUC **0.561**) compared with TCGA (0.661) and GLASS (0.888); MSK also has more IDH-mutant tumours labelled GBM (12.6 % vs 5.9 % in TCGA).
- The extra signal comes from known IDH-wildtype glioblastoma genes: PTEN (+0.022 over age+IDH), RB1 (+0.016), TP53 (+0.014).
- Reading: the "mostly age + IDH" shortcut depends on case mix; where age is weak within IDH-wildtype tumours, biologically plausible genes add ~0.02–0.03 AUC. Labelled exploratory in the paper.

## Caveats to state in the paper
1. H2 primary vs sensitivity disagree; both are reported (D-H2-estimator, with its timing).
2. P2–P8 now follow their full texts (D-FULLTEXT, run aa6d00d); P2 (EBM in place of the authors' MATLAB GAM) and P4 (Boruta/SHAP selection approximated by L1) remain flagged approximate. F20 still skipped (published claims for < 2 pipelines encoded).
3. Labels: rule-based adjudication from measured markers only; no neuropathologist review was available (D-NO-NEUROPATH).
4. NAIM not run (third-party code not vendored); TabPFN v2 untuned by design.
5. The reference study's authors could not be contacted (D-NO-AUTHOR-CONTACT); the reproduction gap is reported without their explanation.

## Independent recheck
`tools/recheck_verdicts.py` recomputes H1–H6 from the raw saved folds, splits, transport predictions and explanation runs with its own AUC, bootstrap, Nadeau–Bengio interval and Harrell C (no `gaudit` code). Output: `results/full/RECHECK/recheck.md`. Integrity: 2,475 fold units, 99 cohort × model sets, no duplicates, one specification per model, 25 folds each, every stored label equals the S1 table, no patient tested twice within a repeat. H1, H2 (pooled and fold-averaged), H3, H4 and H6 reproduce to the third decimal. H5 exposed a bug (missing directions counted as negative), fixed as D-H5-NAN.

## Addendum A1 results (secondary family; runs 44 and 45 at 2e99d4a; `docs/PREREG_ADDENDUM_EXTENDED.md`)
Rules frozen in `63f8417` and specifications frozen in `1eeb863`, both before any A1 result. The four Q1-journal pipelines not in
P1–P8 (S045, S080, S002, S016) are all graded R2. Every number below is reproduced by the independent recheck
(`tools/recheck_verdicts.py`; 3,550 fold units, integrity issues: none).

| Item | Result | Verdict |
|---|---|---|
| **H1-A1** | No A1 pipeline reports a single split with stated size and seed | **Not testable** (reported as such) |
| **H2-A1** | Best of all 12 pipelines on TCGA = P2 (fair pooled AUC 0.919), Δ **+0.012**, 90 % CI 0.000 to 0.024 (M-T4b; the duplicate S-T21 computation gives 0.001 to 0.023 with other bootstrap draws) | **Not supported** (as H2). **10 of 12** pipelines individually equivalent to LR(age + IDH) |
| A1 on TCGA | S045 Δ +0.005, S080 +0.004, S002 +0.005 (all equivalent). S016 (simulated quantum classifier) Δ **−0.018**, CI −0.029 to −0.006, i.e. **worse** than age + IDH | – |
| A1 on MSK / GLASS | MSK Δ +0.018 to +0.043 (none equivalent); GLASS −0.002 to +0.033 (pooled) | Same pattern as P1–P8: genes help a little in MSK |
| **L-A1, literature gap** (reported − fair TCGA estimate, same metric) | **Single-split** reports: P1 acc **+0.069**, P5 +0.042, P2 +0.031, P7 +0.027, P3 AUC +0.020, P4 −0.005 (median accuracy gap +0.031). **Cross-validation** reports: P2 +0.001, P6 +0.009, P8 +0.005, S045 0.000, S002 +0.006, S080 MCC −0.002, S016 −0.020 (median ≈ +0.003) | **Inflation goes with the single-split protocol, not with model complexity.** No cross-validated claim exceeds our fair estimate by more than +0.009 (S016's CV claim is 0.020 below it); single-split claims exceed it by a median of +0.023 |
| **Component ablation** (31 variants, TCGA) | 29 of 31 change AUC by less than 0.01. Replacing the final model by logistic regression: median −0.0004 (11 pipelines; range −0.005 to +0.016). Removing feature selection: median +0.003. Removing SMOTE: 0.000. The exceptions are P6 without tuning (−0.017) and S016 with logistic regression in place of the quantum circuit (+0.016) | **The published pipelines' components (ensembles, oversampling, feature selection, complex final models) add essentially nothing** over logistic regression on the same features |

**What A1 adds to the paper:** across all 12 audited pipelines (10 from Q1 journals), no performance claim estimated by
cross-validation exceeds our fair estimate by more than +0.009, whereas claims from one train/test split exceed it by a median of +0.023
(up to +0.069 accuracy). The pipelines' design choices do not matter (29 of 31 ablations < 0.01 AUC; logistic regression as the final
model changes AUC by a median of −0.0004). On TCGA, 10 of 12 pipelines are equivalent to a two-variable age + IDH model within ±0.02 AUC
and none is significantly better; the best (P2) is +0.012 and the simulated quantum classifier (S016) is 0.018 worse.

