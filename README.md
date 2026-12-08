# Published accuracies in glioma grading reflect evaluation protocol more than model choice

Archived on Zenodo: https://doi.org/10.5281/zenodo.24967134

Code, results, review records and Additional analysis for the article **"Published accuracies in glioma grading reflect evaluation protocol more than model choice"** (Md Naimur Rahman, Sabbir Ahmed, Faiza Binte Zaman, Touhid Alam, Md Kishor Morol), submitted to *Patterns* (Cell Press).

The code re-runs our audit of machine-learning glioma grading from the public data (analysis plan locked in version control before the
main runs; every later analysis labelled post hoc), and the evaluation protocol can be reused on other clinical prediction tasks.

## What the study found

Twenty-seven studies trained classifiers on the same public TCGA glioma-grading table (839 patients; age, sex, race and 20 mutation
flags) and report accuracies from 0.74 to above 0.99. We re-implemented 12 published pipelines and evaluated them with 23 standard
models and two clinical comparators on identical frozen 5×5 nested cross-validation folds in three cohorts (TCGA, MSK, GLASS; 1,700
patients), with CGGA as a secondary cohort.

- **Evaluation protocol, not model choice, explains the spread.** Cross-validated headline claims matched our estimates within 0.009;
  single-split claims exceeded them by a median of +0.029 accuracy. No single claim met the pre-specified criterion for a selected
  split, but together the four confirmatory single-split claims sat higher than single random splits would (post hoc exact test,
  P = 0.018).
- **The full table adds about 0.01 AUC to age and IDH.** Averaged over the 12 pipelines the gain over logistic regression on age and
  *IDH1/2* was +0.012 AUC on TCGA (95% CI −0.001 to +0.024), the same as logistic regression on all predictors (+0.015); it was
  larger in MSK and absent in GLASS, and unchanged when TCGA folds were grouped by tissue-source site (median +0.010).
- **Leakage.** On this nearly balanced table, oversampling before the split inflated AUC mainly by scoring synthetic patients
  (+0.019 vs +0.006 on real patients), for SMOTE, SMOTE-NC and SMOTEN alike.
- **Labels.** 2.3–8.8% of historical LGG/GBM labels conflict biologically with rule-based WHO CNS5 diagnoses, depending on the markers
  each cohort measures.
- **Attributions.** The direction of 7 of 18 co-occurring genes changes across training samples and equally accurate models; a
  bootstrapped logistic regression reproduces most of this, so it reflects correlated predictors.

## Repository layout

| Path                              | Contents                                                                                                                                                                                                                                            |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/gaudit/`                   | the audit package: data fetch, cohorts, WHO CNS5 rules, frozen splits, models, the 12 published pipelines (`pipelines.py`, `pipelines_a1.py`), nested CV protocol, metrics, analyses, report                                                    |
| `src/gaudit/steps/`             | pipeline steps `s0_fetch` → `s1_prepare` → `s2_baselines` → `s3_external` / `s3b_cgga` → `s4_benchmark` → `s5_analyses` → `s6_report`, and `smoke`                                                                          |
| `configs/`                      | experiment settings, dataset sources, expected cohort counts (S1 stops on any mismatch), the frozen patient-level splits (`configs/splits/`), published claims                                                                                    |
| `results/full/`                 | **the raw results behind every number in the paper** (see below)                                                                                                                                                                              |
| `docs/`                         | the pre-specified analysis plan with hypotheses H1–H6 and the full deviation log (`PREREGISTRATION.md`), the plan addendum for the extended literature set, and the hypothesis verdicts                                                          |
| `systematic_review/`            | search summary, eligibility criteria, the blinded two-human screening (`blinded_human_screen_consensus.csv`, disagreements, summary), adjudication, full-text inventory, venue ranks, the extracted published metrics and the PROBAST+AI ratings  |
| `tools/`                        | independent recheck of every hypothesis verdict from the raw folds (`recheck_verdicts.py`, does not import `gaudit`), exact-id data check, H3 sensitivity analysis, exploratory cohort analysis, result sync, and the revision analyses (below) |
| `notebooks/`, `kaggle/`       | the Kaggle notebooks used for the full runs, and their generator                                                                                                                                                                                    |
| `independent_reimplementation/` | a co-author's independent code and results (see below)                                                                                                                                                                                              |
| `paper/`                        | the Additional analysis of the article (`Additional_analysis.pdf`)                                                                                                                                                                                      |
| `tests/`                        | unit, real-data and notebook tests                                                                                                                                                                                                                  |

## Results included (`results/full/`)

| Folder                                | What it holds                                                                                                                                                                                                                |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `S1/`                               | cohort construction checks, cross-cohort overlap check (0 shared patients), WHO CNS5 label summary                                                                                                                           |
| `S2/`                               | reproduction of the reference pipeline, 25-split reconstruction, per-fold metrics and predictions                                                                                                                            |
| `S3/`, `S3b/`                     | transport to MSK, GLASS and CGGA: patient-level predictions and metrics                                                                                                                                                      |
| `S4/`                               | the main benchmark: one JSON per model × repeat × fold unit (all 12 pipelines and 25 comparators, three cohorts) and per-patient out-of-fold predictions                                                                   |
| `S5/`                               | ablations, incremental value of genes, split lottery (1,000 splits), leakage experiments (files marked `LEAKY_BY_DESIGN` measure optimism and are never reported as performance), explanation stability, survival validity |
| `S6/`                               | every table (`tables/`, CSV and LaTeX) and figure (`figures/`, PDF) of the paper, built from S1–S5                                                                                                                      |
| `RECHECK/`                          | the independent recomputation of all verdicts (`recheck.md`)                                                                                                                                                               |
| `H3_SENSITIVITY/`, `EXPLORATORY/` | the H3 sensitivity analysis and the exploratory cohort-gap analysis                                                                                                                                                          |

Each stage folder has a `run_record.json` (code commit, package versions, config hashes) and, where written, `OUTPUT_HASHES.json`.
Re-running a step writes into the same folder and replaces these files; keep a copy if you want to compare.

## Install

Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

## Reproduce

**1. Data and quick check.** All cohorts are public and de-identified. The fetch step downloads them (UCI Machine Learning Repository
dataset 759; cBioPortal `lgggbm_tcga_pub`, `glioma_mskcc_2019`, `difg_glass`; CGGA from the published data file of the CGGA study
cited in the paper) and records the SHA-256 of every file.

```bash
python -m gaudit.steps.s0_fetch
python -m gaudit.steps.s1_prepare     # cohorts, WHO CNS5 rules, frozen splits; stops if any count differs from configs/expected_counts.json
python -m gaudit.steps.smoke          # end-to-end check on CPU in a few minutes
pytest -q
```

**2. Full benchmark.** Steps S2–S6 take many CPU/GPU hours. Each runs directly, for example `python -m gaudit.steps.s4_benchmark`,
and writes to `results/`. We ran them on Kaggle with the notebooks in `notebooks/`, which store results in a private Hugging Face
dataset: set your own repository, dataset and account names in `kaggle/project.json`, then run `python kaggle/make_notebooks.py`.

**3. Check our verdicts without re-running the benchmark.** The raw results are in `results/full/`, so a reviewer needs only the
data step (a few minutes on CPU) before the independent recheck:

```bash
python -m gaudit.steps.s0_fetch && python -m gaudit.steps.s1_prepare
python tools/recheck_verdicts.py      # recompute every hypothesis verdict from the raw folds, independently of the gaudit package
python tools/h3_sensitivity.py        # H3 sensitivity analysis
```

`recheck_verdicts.py` writes `results/full/RECHECK/recheck.md`, with each recomputed number next to the value in
`docs/RESULTS_VERDICT.md`. `python -m gaudit.steps.s6_report` rebuilds the paper's tables and figures in `results/full/S6/`.

**4. Check the literature screening.** `systematic_review/blinded_human_screen_consensus.csv` holds both blinded human decisions
(columns `A`, `B`, written as `decision/reason code`) for all 190 records. Cohen's κ is computed on the decision, the part before
the `/`; `blinded_human_screen_summary.json` gives the values reported in the paper:

```python
import pandas as pd
from sklearn.metrics import cohen_kappa_score
d = pd.read_csv("systematic_review/blinded_human_screen_consensus.csv")
print(round(cohen_kappa_score(d.A.str.split("/").str[0], d.B.str.split("/").str[0]), 3))   # 0.619
```

Abstracts and full texts are not included (third-party copyright); every record has its title and DOI.

## Revision analyses (peer review)

The scripts `tools/r1_*.py` add the analyses requested in peer review; their outputs are in `results/full/R1/`.

| Script                                             | What it does                                                                                                                                                                         |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `r1_stats.py`                                    | primary estimator (mean of 25 per-fold AUCs), Nadeau-Bengio corrected tests, Holm families, equivalence margins, precision, Bayesian correlated t-test, calibration                  |
| `r1_gap.py`                                      | reported vs standardised performance per metric, selection (expected best of k splits) model, all 27 studies against the split lottery                                               |
| `r1_data_integrity.py`                           | gene coverage per cohort, variant classes, duplicate-patient fingerprint check, MSK 1p/19q text check, data dictionary, cohort flow                                                  |
| `r1_transport.py`                                | cohort transport on the 17 genes measured in every cohort, with calibration intervals                                                                                                |
| `r1_clinical.py`                                 | Cox models (historical vs WHO CNS5 labels), conflict split, subgroup interaction tests                                                                                               |
| `r1_robustness.py`                               | noise, learning-curve and shuffled-label checks on the 25 outer folds                                                                                                                |
| `r1_leakage_sim.py`                              | leakage simulation over class imbalance and number of predictors                                                                                                                     |
| `r1_attribution.py`, `r1_rid.py`               | attribution stability with a within-model null and grouped explanations; Rashomon importance with finer age coding                                                                   |
| `r1_pipelines.py`                                | exact P2/P4 re-implementations and the 200-configuration tuning budget (needs xgboost/lightgbm/boruta/pygam)                                                                         |
| `r1_make_s002_notebook.py`                       | Kaggle notebook for the S002 tuning budget (PyTorch)                                                                                                                                 |
| `r1_benchmarks.py`                               | the same protocol on Pima, Wisconsin breast cancer and Cleveland heart disease                                                                                                       |
| `r1_selection_test.py`                           | exact test of single honest draws for single-split claims; correlated attempts                                                                                                       |
| `r1_gap_headline.py`                             | headline claims (one rule for all studies) against standardised estimates                                                                                                            |
| `r1_p1_split_grid.py`                            | 256 readings of P1's documented seed-42 split                                                                                                                                        |
| `r1_project_confound.py`                         | TCGA project as batch confounder: H2 within IDH-wildtype, mutation counts, flag agreement, leave-site-out                                                                            |
| `r1_cns5_common.py`                              | WHO CNS5 conflicts on the markers measured in every cohort                                                                                                                           |
| `r1_ph_check.py`                                 | proportional-hazards tests and restricted mean survival time                                                                                                                         |
| `r1_attr_decompose.py`                           | split, family and seed components of attribution instability                                                                                                                         |
| `r1_cgga.py`                                     | secondary CGGA cohort with the primary estimator                                                                                                                                     |
| `r1_numbers.py`                                  | writes every headline number of the manuscript from the result files (`--check` verifies)                                                                                          |
| `r2_reviewer_checks.py`                          | baseline specification, label-concordant evaluation, unadjusted P values (second review)                                                                                             |
| `r2_site_cv.py`, `r2_make_site_cv_notebook.py` | site-grouped cross-validation of all 12 pipelines (Kaggle notebook `notebooks/revision/R2_site_grouped_cv.ipynb`; `--compare` against random folds)                              |
| `r2_more_checks.py`                              | SMOTE-NC / SMOTEN and null-signal leakage arms, bootstrap logistic-regression attribution benchmark, max-T simultaneous intervals, paired transport intervals, age-adjusted survival |
| `r2_grid_table.py`                               | every tuning grid and search space, read from the code                                                                                                                               |
| `r3_variance_decomposition.py`                   | splits the variance of published headline values into the model part (standardised estimate) and the evaluation-and-reporting gap, with bootstrap intervals                          |

The three replication tables are public; put them in `data/raw/benchmarks/` before running `r1_benchmarks.py`:

```bash
mkdir -p data/raw/benchmarks && cd data/raw/benchmarks
curl -O https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data
curl -O https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
curl -L -o pima_openml37.arff https://api.openml.org/data/v1/download/37
```

Their SHA-256 checksums are in `results/full/R1/benchmarks_manifest.json`.

## Independent re-implementation

`independent_reimplementation/` holds the code a co-author wrote from the published descriptions and a written specification, without
access to this repository, together with their notes, per-fold results and the fold assignment used. Their mean AUCs agree with ours within
0.0006 (`results/full/R1/independent_SA_comparison.csv`).

## Additional analysis

The article has no supplement. `paper/Additional_analysis.pdf` holds the further tables and figures cited in the article as "Additional analysis".
Every table and figure of the article is generated from `results/full/` (`python -m gaudit.steps.s6_report` and the scripts above).

## Use the protocol on your own task

- frozen nested cross-validation with all resampling, scaling and selection inside the folds (`gaudit.protocol`, `gaudit.splits`);
- a minimal clinical baseline and TOST equivalence with a paired bootstrap (`gaudit.metrics`, `gaudit.analyses`);
- a split lottery to place a reported single-split result among many random splits;
- explanation-stability checks across near-equally accurate models.

## Citation

Please cite the article (details will be added on publication) and the archived version of this repository on Zenodo: https://doi.org/10.5281/zenodo.24967134 (DOI 10.5281/zenodo.24967134). Repository: https://github.com/EtherSphere01/glioma-grading-audit.

## Licence

MIT (see `LICENSE`). The data belong to their original providers and keep their own terms.
