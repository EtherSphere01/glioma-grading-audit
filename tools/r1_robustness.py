"""Revision R1: robustness analyses on the frozen 5 x 5 splits instead of one 30 % hold-out (reviewer comment 18).

For each cohort and each of the 25 outer folds, LR(all) (the registry LR, same preprocessing as the benchmark) is fitted on the outer
training patients and scored on the outer test patients:
- mutation-call noise in the test patients: false-negative rate 0/5/10/20 % x false-positive rate 0/1/5 % (seeded per fold);
- learning curve: stratified training subsamples of 10/25/50/75/100 % (seeded per fold);
- shuffled-label sanity check: training labels permuted, AUC on the true test labels and the maximum absolute permutation importance.
Summary: mean, SD over folds and Nadeau-Bengio 95 % interval.
Usage: python tools/r1_robustness.py      Output: results/full/R1/robustness_folds.csv, robustness_summary.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from gaudit import config  # noqa: E402
from gaudit.models import predict_score, registry  # noqa: E402
from gaudit.splits import load_splits  # noqa: E402
from r1_stats import nb  # noqa: E402

PROC = ROOT / "data" / "processed" / "full"
OUT = ROOT / "results" / "full" / "R1"
GENES = config.GENES20


def noisy(X: pd.DataFrame, fn: float, fp: float, rs: np.random.RandomState) -> pd.DataFrame:
    X = X.copy()
    for g in [c for c in GENES if c in X]:
        v = X[g].values.astype(float)
        meas = ~np.isnan(v)
        off = meas & (v == 1) & (rs.rand(len(v)) < fn)
        on = meas & (v == 0) & (rs.rand(len(v)) < fp)
        X[g] = np.where(off, 0, np.where(on, 1, v))
    return X


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(PROC / "adjudication.csv")
    feats = config.SHARED_FEATURES
    lr = registry()["LR"]
    rows = []
    warnings.simplefilter("ignore")
    for cohort in config.COHORTS:
        D = A[A.cohort == cohort].set_index("patient_id")
        splits, _ = load_splits(PROC / f"splits_{cohort}.json")
        for s in splits:
            seed = 1000 * s["repeat"] + s["fold"]
            te_ids = [str(i) for i in s["test"]]
            tr_ids = [i for i in D.index.astype(str) if i not in set(te_ids)]
            tr, te = D.loc[tr_ids], D.loc[te_ids]
            base = dict(cohort=cohort, repeat=s["repeat"], fold=s["fold"])
            m = clone(lr.build(seed, feats)).fit(tr[feats], tr.y_hist)
            rs = np.random.RandomState(seed)
            for fn in (0.0, 0.05, 0.10, 0.20):
                for fp in (0.0, 0.01, 0.05):
                    rows.append(dict(base, kind="noise", fn=fn, fp=fp, auc=roc_auc_score(te.y_hist, predict_score(m, noisy(te[feats], fn, fp, rs)))))
            for f in (0.10, 0.25, 0.50, 0.75, 1.0):
                sub = tr if f == 1.0 else train_test_split(tr, train_size=f, stratify=tr.y_hist, random_state=seed)[0]
                mf = clone(lr.build(seed, feats)).fit(sub[feats], sub.y_hist)
                rows.append(dict(base, kind="learning curve", fraction=f, n_train=len(sub), auc=roc_auc_score(te.y_hist, predict_score(mf, te[feats]))))
            yp = np.random.RandomState(seed).permutation(tr.y_hist.values)
            mp = clone(lr.build(seed, feats)).fit(tr[feats], yp)
            pi = permutation_importance(mp, te[feats], te.y_hist, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1).importances_mean
            pi_true = permutation_importance(m, te[feats], te.y_hist, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1).importances_mean
            rows.append(dict(base, kind="shuffled labels", auc=roc_auc_score(te.y_hist, predict_score(mp, te[feats])),
                             max_abs_importance=float(np.abs(pi).max()), max_abs_importance_true_labels=float(np.abs(pi_true).max())))
        print(cohort, "done", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "robustness_folds.csv", index=False)
    summ = []
    for keys, g in f.groupby(["cohort", "kind", "fn", "fp", "fraction"], dropna=False):
        n_test = len(g) and A[A.cohort == keys[0]].shape[0] / 5
        n_all = A[A.cohort == keys[0]].shape[0]
        mean, lo, hi, _, _ = nb(g.auc.values, n_test, n_all - n_test, 0.95)
        row = dict(zip(["cohort", "kind", "fn", "fp", "fraction"], keys), n_folds=len(g), auc_mean=mean, auc_sd=float(g.auc.std(ddof=1)), auc_lo=lo, auc_hi=hi)
        if keys[1] == "shuffled labels":
            row.update(max_abs_importance_mean=float(g.max_abs_importance.mean()), max_abs_importance_true_mean=float(g.max_abs_importance_true_labels.mean()))
        if keys[1] == "learning curve":
            row["n_train_mean"] = float(g.n_train.mean())
        summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "robustness_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
