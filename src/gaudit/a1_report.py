"""Addendum A1 tables for S6 (descriptive / secondary family; never changes H1-H6):
  S-T20  component ablation: AUC(variant) - AUC(full pipeline), fold-averaged over the 5 x 5 TCGA folds, 90 % Nadeau-Bengio interval
  S-T21  A1 pipelines vs LR(age + IDH): pooled out-of-fold AUC difference (repeat 0, paired bootstrap 90 % CI, TOST margin 0.02)
         and fold-averaged difference; plus H2-A1 (best of P1-P8 and A1)
  S-T22  literature gap L-A1: reported headline metric minus our fair TCGA estimate of the same metric (fold mean over 25 folds)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score

REF = "LR_age_IDH"
MARGIN = 0.02

# Headline metrics as reported (TCGA), with protocol: from pipelines.PIPELINES / pipelines_a1.A1_PIPELINES and the full texts.
REPORTED = [
    ("P1_stacking_GB_LR", "acc", 0.9405, "single split"), ("P1_stacking_GB_LR", "auc", 0.96, "single split"),
    ("P2_GAM", "acc", 0.9012, "single split"), ("P2_GAM", "acc", 0.871, "cross-validation"),
    ("P3_RFE_SMOTE_voting", "auc", 0.928, "single split"),
    ("P4_LASSO_XGBoost", "acc", 0.863, "single split"), ("P4_LASSO_XGBoost", "auc", 0.93, "single split"),
    ("P5_LightGBM", "acc", 0.8988, "single split"),
    ("P6_oversampling_ensemble", "acc", 0.882, "cross-validation"), ("P6_oversampling_ensemble", "auc", 0.923, "cross-validation"),
    ("P7_XGBoost", "acc", 0.88, "single split"), ("P7_XGBoost", "auc", 0.92, "single split"),
    ("P8_voting_FS_ensemble", "acc", 0.87606, "cross-validation"),
    ("A1_S045_weighted_FS_SVM", "acc", 0.87007, "cross-validation"), ("A1_S045_weighted_FS_SVM", "auc", 0.911, "cross-validation"),
    ("A1_S080_LR", "mcc", 0.742, "cross-validation"),
    ("A1_S002_gated_fusion", "acc", 0.864, "cross-validation"), ("A1_S002_gated_fusion", "auc", 0.919, "cross-validation"),
    ("A1_S016_VQC", "acc", 0.74, "single split (size not stated)"), ("A1_S016_VQC", "acc", 0.83, "cross-validation"),
]
VENUE_Q = {"P1_stacking_GB_LR": "Q1", "P2_GAM": "Q2", "P3_RFE_SMOTE_voting": "Q1", "P4_LASSO_XGBoost": "Q1", "P5_LightGBM": "not indexed",
           "P6_oversampling_ensemble": "Q1", "P7_XGBoost": "Q1", "P8_voting_FS_ensemble": "Q1", "A1_S045_weighted_FS_SVM": "Q1",
           "A1_S080_LR": "Q1", "A1_S002_gated_fusion": "Q1", "A1_S016_VQC": "Q1"}


def _metric(name, y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    if name == "auc":
        return roc_auc_score(y, p)
    yh = (p >= 0.5).astype(int)
    return accuracy_score(y, yh) if name == "acc" else matthews_corrcoef(y, yh)


def _folds(pr, cohort, model):
    g = pr[(pr.cohort == cohort) & (pr.model == model)]
    return {k: v for k, v in g.groupby(["repeat", "fold"])}


def _nb(d, n_test, n_train, level=0.90):
    J = len(d)
    if J < 2:
        return np.nan, np.nan
    se = np.sqrt((1 / J + n_test / n_train) * np.var(d, ddof=1))
    q = student_t.ppf(0.5 + level / 2, J - 1)
    return float(np.mean(d) - q * se), float(np.mean(d) + q * se)


def ablation_table(pr_main: pd.DataFrame, pr_abl: pd.DataFrame, cohort="TCGA") -> pd.DataFrame:
    rows = []
    for v in sorted(pr_abl.model.unique()):
        base, comp = v.split("__", 1)
        fb, fv = _folds(pr_main, cohort, base), _folds(pr_abl, cohort, v)
        keys = sorted(set(fb) & set(fv))
        if not keys:
            continue
        d = np.array([roc_auc_score(fv[k].y, fv[k].p) - roc_auc_score(fb[k].y, fb[k].p) for k in keys])
        n_te = np.mean([len(fb[k]) for k in keys])
        n_all = len(pr_main[(pr_main.cohort == cohort) & (pr_main.model == base) & (pr_main.repeat == keys[0][0])])
        lo, hi = _nb(d, n_te, n_all - n_te)
        rows.append(dict(pipeline=base, ablation=comp, n_folds=len(keys), delta_auc_mean=float(d.mean()), ci90_lo=lo, ci90_hi=hi,
                         folds_variant_better=int((d > 0).sum()), changes_more_than_0_01=bool(abs(d.mean()) > 0.01)))
    return pd.DataFrame(rows)


def ablation_summary(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    return (t.groupby("ablation").agg(n_pipelines=("pipeline", "size"), median_delta=("delta_auc_mean", "median"),
                                      min_delta=("delta_auc_mean", "min"), max_delta=("delta_auc_mean", "max"),
                                      n_beyond_0_01=("changes_more_than_0_01", "sum")).reset_index())


def a1_vs_reference(pr: pd.DataFrame, models: list[str], cohorts=("TCGA", "MSK", "GLASS"), n_boot=2000, seed=2026) -> pd.DataFrame:
    rs = np.random.RandomState(seed)
    rows = []
    for c in cohorts:
        r0 = pr[(pr.cohort == c) & (pr.repeat == 0)]
        ref = r0[r0.model == REF].set_index("patient_id")
        if ref.empty:
            continue
        idx = [rs.randint(0, len(ref), len(ref)) for _ in range(n_boot)]
        fr = _folds(pr, c, REF)
        for m in models:
            x = r0[r0.model == m].set_index("patient_id")
            if x.empty:
                continue
            x = x.loc[ref.index]
            y, pm, pref = ref.y.values, x.p.values, ref.p.values
            dlt = roc_auc_score(y, pm) - roc_auc_score(y, pref)
            bs = np.array([roc_auc_score(y[i], pm[i]) - roc_auc_score(y[i], pref[i]) for i in idx if 0 < y[i].sum() < len(i)])
            lo, hi = np.percentile(bs, [5, 95])
            fm = _folds(pr, c, m)
            keys = sorted(set(fm) & set(fr))
            d = np.array([roc_auc_score(fm[k].y, fm[k].p) - roc_auc_score(fr[k].y, fr[k].p) for k in keys])
            n_te = np.mean([len(fr[k]) for k in keys])
            flo, fhi = _nb(d, n_te, len(ref) - n_te)
            rows.append(dict(cohort=c, model=m, pooled_auc=roc_auc_score(y, pm), delta_pooled=dlt, ci90_lo=lo, ci90_hi=hi,
                             equivalent=bool(lo > -MARGIN and hi < MARGIN), delta_fold_mean=float(d.mean()), fold_ci90_lo=flo,
                             fold_ci90_hi=fhi, fold_equivalent=bool(flo > -MARGIN and fhi < MARGIN)))
    return pd.DataFrame(rows)


def literature_gap(pr: pd.DataFrame, cohort="TCGA") -> pd.DataFrame:
    rows = []
    for m, metric, rep, protocol in REPORTED:
        f = _folds(pr, cohort, m)
        if not f:
            continue
        fair = float(np.mean([_metric(metric, g.y, g.p) for g in f.values()]))
        rows.append(dict(pipeline=m, set="A1" if m.startswith("A1_") else "P1-P8", venue_quartile=VENUE_Q.get(m, ""), metric=metric,
                         reported=rep, protocol=protocol, fair_tcga_fold_mean=fair, gap_reported_minus_fair=rep - fair))
    return pd.DataFrame(rows)
