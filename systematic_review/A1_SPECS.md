# A1 pipeline specifications (from full texts). STATUS: FROZEN (commit `FROZEN A1-specs`)

Rules: `docs/PREREG_ADDENDUM_EXTENDED.md` (frozen in `63f8417`). One pipeline per paper, which is the paper's headline model.
**Gaps** lists every step the paper does not state and the value we use (R2). Fair mode, as for P1–P8:
- every fitted step (scaling, feature selection, tuning) is fitted inside the training folds;
- the evaluation protocol is the unchanged 5 × 5 nested CV.

Features:
- **TCGA:** age, sex, race and the 20 genes, i.e. the table the papers used.
- **MSK and GLASS:** the shared features (no race).

Specification version stored with every unit: `ext-A1`.

| Id | Paper | Grade | H1-A1 testable |
|---|---|---|---|
| A1_S045 | S045 (Cancers 2023) | R2 | no (5-fold CV only) |
| A1_S080 | S080 (Scientific Reports 2026) | R2 | no (5-fold CV only) |
| A1_S002 | S002 (IEEE Access 2026) | R2 | no (5-fold CV only) |
| A1_S016 | S016 (Scientific Reports 2025) | R2 (gate types, optimiser and features stated; circuit layout from library defaults) | no (test-split size and seed not stated) |

H1-A1 therefore has no testable pipeline. The three CV papers report no single split, and S016's single test split has no stated
size or seed, so its split lottery cannot be defined. This is a result in itself.

---

## A1_S045: rank-weighted LASSO + mRMR feature selection, SVM
**Reported (TCGA, 5-fold CV, mean):** accuracy 0.87007 with 13 features; AUC 0.911 (SVM). On CGGA, accuracy 0.80412 with
5 features.

**As stated in the paper:**
1. z-score age.
2. Inside a 5-fold CV over the training data, in each fold:
   - LASSO with alpha chosen by 10-fold CV; selected = non-zero coefficients;
   - mRMR keeping ⌈log2(23)⌉ = 5 features.
3. Weights: +2 per fold for each LASSO pick and +1 per fold for each mRMR pick, so the maximum is 15.
4. For each minimum weight k = 15…1, the feature set is {weight ≥ k}. Pick the k with the highest CV accuracy and, on ties, the
   fewest features.
5. Classifier: SVM.

**Gaps (R2):**
- The LASSO is scikit-learn `LassoCV(cv=10)` on the 0/1 label; the paper says "LASSO" with alpha by 10-fold CV.
- The mRMR implementation is not stated, so we use the classic MID criterion (mutual information relevance minus mean mutual
  information redundancy), with age discretised into quintiles for the mutual information.
- The SVM settings are not stated, so we use scikit-learn `SVC` defaults (RBF, C = 1). AUC comes from the decision function.
- The inner CV for steps 2–4 uses 5 stratified folds inside the outer training fold, seed = unit seed.

## A1_S080: logistic regression (the paper's best baseline model; no bias mitigation)
**Reported (TCGA, 5-fold stratified CV):** MCC 0.742, recall 0.906, specificity 0.844. No accuracy or AUC is given. The fairness
work (reweighting, equalized odds) is the paper's topic, not its grading model, and is not part of this pipeline.

**As stated:** z-score age; categorical attributes as given; logistic regression tuned by random search.

**Gaps (R2):** the search space is not stated, so we use a grid over C ∈ {0.01, 0.1, 1, 10, 100} (L2 penalty, lbfgs,
max_iter 3000) chosen by inner 4-fold CV, as for every tuned model. Race is used as coded in the table (TCGA only).

## A1_S002: dynamic gated fusion network (clinical + mutation streams)
**Reported (UCI TCGA table, 5-fold stratified CV):** accuracy 0.864, F1 0.843, AUC 0.919, ECE 0.184.

**As stated:**
- Age standardised, race one-hot encoded, gender label-encoded.
- Mutual-information feature selection keeps the top 10 genes (`mutual_info_classif`, `discrete_features=True`,
  `n_neighbors=3`).
- **Clinical encoder:** 2-layer MLP → 16-dimensional representation.
- **Mutation encoder:** 2-layer MLP → 32-dimensional representation.
- Both encoders are followed by batch normalisation and dropout.
- **Gate:** a scalar g = σ(W[c; m] + b); fused representation f = g·c + (1 − g)·m.
- **Loss:** BCE with pos_weight, plus λ|g| with λ = 0.01.
- **Training:** Adam (lr 1e-3, weight decay 1e-5), up to 100 epochs, early stopping with patience 10 on an 80/20
  train/validation split inside the training fold.
- **Calibration:** temperature scaling on that validation split. It does not change AUC or the 0.5-threshold accuracy.

**Gaps (R2):**
- The hidden widths of the encoders' first layers are not stated: we use 32 for the clinical encoder and 64 for the mutation
  encoder.
- c (16-d) and m (32-d) cannot be added as written, so c is mapped to 32-d by a linear layer before fusion.
- Dropout rate: 0.3.
- Classifier head: linear → sigmoid.
- Batch size: 32.
- Prediction: the mean of 20 Monte Carlo dropout passes.
- Seed: the unit seed.
- Needs PyTorch, so it runs on Kaggle only, tested by the notebook's built-in smoke step (PyTorch is not installed locally).

## A1_S016: ensemble feature selection + 5-qubit variational quantum classifier
**Reported:**
- VQC-1 accuracy 0.74 on a held-out test set (split not stated in the main text).
- Separate 5-fold CV: accuracy 0.83.
- Classical comparison (5-fold CV): XGBoost 0.84.

**As stated:**
- Min–max scaling.
- An ensemble of 19 filter, wrapper and embedded feature-selection methods, each keeping its top 10, combined by multiple
  intersection. This was done on all data, and the final features are IDH1, age, PTEN, EGFR and ATRX.
- VQC in Qiskit:
  - feature map: rotation and CX gates;
  - ansatz: Rx/Ry/Rz with CY gates;
  - optimiser: AQGD;
  - training: about 60 epochs.

**Grade R2, by the frozen rule.** The feature set and model family (gate types and optimiser) are stated in the main text.
The circuit layout (repetitions, entanglement) is in Supplementary Figs. 1–3, which we do not have. The supplementary file was not
obtained; the user supplied the main-article PDF only. The gaps are filled with the Qiskit defaults of the named components.

**Gaps (R2):**
- **Selection in fair mode:** the 5-feature selection runs inside the training folds.
  - 19 methods, each keeping its top 10:
    - 13 filter: information gain, generic univariate, percentile, FDR, FPR, FWE, F-score, RFE, chi², mutual information, tree
      importance, ANOVA, Pearson;
    - 3 wrapper: sequential forward, exhaustive approximated by sequential floating, backward elimination;
    - 3 embedded: LASSO, ridge, elastic net.
  - Within each category, features are ranked by how many methods picked them, and the top 10 are kept.
  - The final features are those in all three category sets, ordered by total votes; the top 5 are kept. The exact
    intersection rule is not given.
- **Scaling:** min–max to [0, 1], fitted inside the training fold.
- **Feature map:** Rx(x_i) on each of 5 qubits, then a CX chain (linear), 1 repetition.
- **Ansatz:** TwoLocal with rotation blocks Ry, Rz and entanglement block CY, at Qiskit defaults (reps = 3, full entanglement),
  giving 40 parameters.
- **Output:** the Qiskit VQC default for 2 classes. Its 'parity' function is the measured integer mod 2, so the probability of
  class 1 = the probability that qubit 0 reads 1 (checked in the qiskit-machine-learning 0.9.1 source).
  Loss: cross-entropy averaged over samples (one-hot objective).
- **Optimiser:** AQGD at Qiskit defaults (eta 1.0, momentum 0.25; update m = 0.75·grad + 0.25·m_prev, θ −= eta·m; checked in qiskit-algorithms 0.4.0), 100 iterations (the paper's loss curve flattens at about 60).
  Initial parameters are uniform in [0, 2π), seeded by the unit seed.
- **Simulation:** exact statevector, no shot noise. It is implemented as a batched statevector simulation in PyTorch and checked
  against Qiskit on random circuits before use.
