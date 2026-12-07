"""H3 sensitivity analysis (deviation D-H3-SENS; added after the H3 result was seen): does leakage optimism hold across seeds,
models and cohorts, and when the leaky arm is scored on real patients only?

The preregistered H3 analysis (S5 `leakage_optimism`) uses one model (random forest), one seed and TCGA. Here:
  cohorts  TCGA, MSK, GLASS            models  random forest, logistic regression, histogram gradient boosting
  seeds    10 (each: a new stratified 5-fold split of the real patients)
  practices, each paired with its leakage-safe twin on the SAME real-patient folds:
    smote_real      SMOTE fitted on all patients before the split; synthetic points always in training (some are built
                    from test patients: this is the leak); scored on real test patients only
    smote_resampled SMOTE on all patients, then CV over the resampled set, scored on every test point including synthetic
                    ones (what leaky papers report; the S5 version; not paired with the safe arm)
    fs              SelectKBest(mutual information, k = 8) on all patients before the split vs inside training folds
    scaling         StandardScaler on all patients before the split vs inside training folds (logistic regression only)
Output: results/full/H3_SENSITIVITY/h3_runs.csv (one row per cohort x model x practice x seed) and h3_summary.csv (mean delta AUC,
95 % t-interval over seeds, seeds with delta > 0.01). The interval reflects split-to-split variation only (same patients).
Usage: python tools/h3_sensitivity.py [--seeds 10] [--smoke]"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import t as t_dist
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gaudit import config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "full" / "H3_SENSITIVITY"
MODELS = {
    "RF": lambda s: RandomForestClassifier(300, random_state=s, n_jobs=2),
    "LR": lambda s: Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))]),
    "HistGB": lambda s: HistGradientBoostingClassifier(random_state=s),
}
FOLD_MEAN = False   # --fold-mean: mean of per-fold AUCs (the paper's primary estimator) instead of pooled out-of-fold AUC


def oof(make, X, y, folds, extra_X=None, extra_y=None, pre=None):
    """Out-of-fold scores for the real patients. extra_*: points always added to training (leaky SMOTE).
    pre: callable(Xtr, ytr) -> (fitted transformer) applied inside the fold (safe arms)."""
    p, per = np.zeros(len(y)), []
    for tr, te in folds:
        Xtr, ytr = X[tr], y[tr]
        if extra_X is not None:
            Xtr, ytr = np.vstack([Xtr, extra_X]), np.r_[ytr, extra_y]
        m = make()
        m.fit(Xtr, ytr)
        p[te] = m.predict_proba(X[te])[:, 1]
        per.append(roc_auc_score(y[te], p[te]))
    return float(np.mean(per)) if FOLD_MEAN else roc_auc_score(y, p)


def run_one(X, y, model, seed):
    rows = []
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    mk = lambda: MODELS[model](seed)
    # SMOTE, real-patient scoring (paired)
    safe = oof(lambda: ImbPipeline([("sm", SMOTE(random_state=seed)), ("clf", MODELS[model](seed))]), X, y, folds)
    Xs, ys = SMOTE(random_state=seed).fit_resample(X, y)
    assert np.array_equal(Xs[:len(X)], X) and np.array_equal(ys[:len(X)], y), "SMOTE output order changed"
    synth_X, synth_y = Xs[len(X):], ys[len(X):]                # imblearn appends the synthetic points after the originals
    leak = oof(mk, X, y, folds, synth_X, synth_y)
    rows.append(dict(practice="smote_real", auc_safe=safe, auc_leaky=leak))
    # SMOTE, resampled-set scoring (as reported by leaky papers; unpaired)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    if FOLD_MEAN:
        leak_rs = float(np.mean([roc_auc_score(ys[te], mk().fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]) for tr, te in cv.split(Xs, ys)]))
    else:
        leak_rs = roc_auc_score(ys, cross_val_predict(mk(), Xs, ys, cv=cv, method="predict_proba")[:, 1])
    rows.append(dict(practice="smote_resampled", auc_safe=safe, auc_leaky=leak_rs))
    # feature selection
    sel = lambda: SelectKBest(lambda a, b: mutual_info_classif(a, b, random_state=seed), k=8)
    safe = oof(lambda: Pipeline([("sel", sel()), ("clf", MODELS[model](seed))]), X, y, folds)
    Xk = sel().fit_transform(X, y)
    leak = oof(mk, Xk, y, folds)
    rows.append(dict(practice="fs", auc_safe=safe, auc_leaky=leak))
    # scaling (only meaningful for the linear model)
    if model == "LR":
        lr = lambda: LogisticRegression(max_iter=3000)
        safe = oof(lambda: Pipeline([("sc", StandardScaler()), ("clf", lr())]), X, y, folds)
        leak = oof(lr, StandardScaler().fit_transform(X), y, folds)
        rows.append(dict(practice="scaling", auc_safe=safe, auc_leaky=leak))
    for r in rows:
        r.update(model=model, seed=seed, delta_auc=r["auc_leaky"] - r["auc_safe"])
    return rows


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for k, g in runs.groupby(["cohort", "model", "practice"]):
        d = g.delta_auc.to_numpy()
        h = t_dist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        out.append(dict(zip(["cohort", "model", "practice"], k), n_seeds=len(d), delta_mean=d.mean(), ci95_lo=d.mean() - h,
                        ci95_hi=d.mean() + h, delta_min=d.min(), delta_max=d.max(), seeds_above_0_01=int((d > 0.01).sum())))
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="2 seeds, TCGA, RF only: code check, not a result")
    ap.add_argument("--fold-mean", action="store_true", help="fold-averaged AUC (outputs *_foldmean.csv)")
    a = ap.parse_args()
    global FOLD_MEAN
    FOLD_MEAN = a.fold_mean
    sfx = "_foldmean" if a.fold_mean else ""
    adj = pd.read_csv(config.PROCESSED / "full" / "adjudication.csv")
    feats = list(config.SHARED_FEATURES)
    out = OUT if not a.smoke else OUT.parent.parent / "smoke" / "H3_SENSITIVITY"
    out.mkdir(parents=True, exist_ok=True)
    cohorts = ["TCGA"] if a.smoke else ["TCGA", "MSK", "GLASS"]
    models = ["RF"] if a.smoke else list(MODELS)
    seeds = range(2 if a.smoke else a.seeds)
    rows, t0 = [], time.time()
    for c in cohorts:
        g = adj[adj.cohort == c]
        X, y = g[feats].fillna(0).to_numpy(float), g.y_hist.to_numpy(int)
        for m in models:
            for s in seeds:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for r in run_one(X, y, m, s):
                        rows.append(dict(cohort=c, n=len(y), **r))
            print(f"{c} {m}: done ({time.time() - t0:.0f} s)", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / f"h3_runs{sfx}.csv", index=False)
    summ = summarise(runs)
    summ.to_csv(out / f"h3_summary{sfx}.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
