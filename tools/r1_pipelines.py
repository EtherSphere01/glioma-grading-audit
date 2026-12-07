"""Revision R1: pipeline fidelity and tuning-budget runs (reviewer comments 16 and 17). Run in .venv-r1 (Kaggle library versions:
scikit-learn 1.6.1, xgboost 3.4.1, lightgbm 4.6.0, plus boruta 0.4.3 and pygam 0.12.0).

Modes
  --check          re-run P7 (v1 grid) on TCGA and compare every fold AUC with the Kaggle S4 units (environment validation)
  --exact          exact re-implementations of the two R3 pipelines:
                     P4_exact  Boruta (BorutaPy, RF) n LASSO (LogisticRegressionCV L1, 5-fold) n XGBoost-SHAP (mean |SHAP| > 0.02),
                               all inside training data, then XGBoost (the published selector; v1 used an L1-logistic approximation)
                     P2_pygam  spline GAM (pyGAM LogisticGAM: s(age) + linear terms for the binary predictors, BCOR dropped as in the
                               paper's mRMR step; smoothing chosen by pyGAM's internal grid search on training data)
                   each: nested CV on the frozen 5 x 5 TCGA splits (inner 4-fold grid as v1) and a 1,000-split stratified 80/20 lottery
  --budget N       random search with N configurations (default 200) instead of the v1 grid (<= 50) for the complex pipelines on
                   TCGA: per outer fold, RandomizedSearchCV(N, inner 4-fold, AUC) over wider ranges
Seeds as v1: model seed = 1000 * repeat + fold; inner CV seeded the same way.
Usage: .venv-r1/bin/python tools/r1_pipelines.py --check | --exact | --budget 200 [--jobs 8] [--pipelines P5_LightGBM,...]
Output: results/full/R1/pipelines_<mode>_folds.csv, pipelines_<mode>_lottery.csv, pipelines_<mode>_summary.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit import config  # noqa: E402
from gaudit.models import ColumnSelect, FillNA0, predict_score  # noqa: E402
from gaudit.pipelines import build, grid_for  # noqa: E402
from gaudit.splits import inner_cv, load_splits  # noqa: E402

from imblearn.pipeline import Pipeline as ImbPipeline  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
PROC = ROOT / "data" / "processed" / "full"
FEATS = config.SHARED_FEATURES


# ---------------- exact P4 selector ----------------
class BorutaLassoShap(SelectorMixin, BaseEstimator):
    """Intersection of BorutaPy (random forest), L1 logistic regression with 5-fold CV penalty, and XGBoost mean |SHAP| > thr."""

    def __init__(self, seed: int = 0, shap_thr: float = 0.02, boruta_iter: int = 100):
        self.seed, self.shap_thr, self.boruta_iter = seed, shap_thr, boruta_iter

    def fit(self, X, y):
        from boruta import BorutaPy
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        import shap
        X = np.asarray(X, float)
        y = np.asarray(y)
        rf = RandomForestClassifier(n_jobs=1, class_weight="balanced", max_depth=5, random_state=self.seed)
        b = BorutaPy(rf, n_estimators="auto", max_iter=self.boruta_iter, random_state=self.seed, verbose=0).fit(X, y)
        m_b = b.support_ | b.support_weak_
        lr = LogisticRegressionCV(Cs=10, cv=5, penalty="l1", solver="liblinear", max_iter=5000, random_state=self.seed)
        lr.fit(StandardScaler().fit_transform(X), y)
        m_l = np.abs(lr.coef_[0]) > 1e-8
        xg = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=self.seed, n_jobs=1, eval_metric="logloss").fit(X, y)
        sv = shap.TreeExplainer(xg).shap_values(X)
        m_s = np.abs(sv).mean(axis=0) > self.shap_thr
        m = m_b & m_l & m_s
        if not m.any():  # never return an empty set: fall back to the LASSO set (logged in support_source_)
            m, self.support_source_ = m_l, "lasso-only fallback"
        else:
            self.support_source_ = "intersection"
        self.support_ = m
        return self

    def _get_support_mask(self):
        return self.support_


def p4_exact(seed: int):
    from xgboost import XGBClassifier
    g = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=seed, n_jobs=1, eval_metric="logloss")
    return ImbPipeline([("select_cols", ColumnSelect(FEATS)), ("fill", FillNA0()), ("sel", BorutaLassoShap(seed)), ("clf", g)])


P4_GRID = {"clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1]}


class PyGAMClassifier(ClassifierMixin, BaseEstimator):
    """pyGAM LogisticGAM: spline on age, linear terms on the binary predictors; lam chosen by pyGAM gridsearch on the training data."""

    def __init__(self, n_splines: int = 10):
        self.n_splines = n_splines

    def fit(self, X, y):
        from pygam import LogisticGAM, l, s
        X = np.asarray(X, float)
        terms = s(0, n_splines=self.n_splines)
        for j in range(1, X.shape[1]):
            if np.unique(X[:, j]).size > 1:
                terms = terms + l(j)
        self.gam_ = LogisticGAM(terms).gridsearch(X, np.asarray(y), lam=np.logspace(-2, 3, 6), progress=False)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.gam_.predict_proba(np.asarray(X, float))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def p2_pygam(seed: int):
    keep = ["AGE"] + [c for c in FEATS if c not in ("AGE", "BCOR")]
    return ImbPipeline([("select_cols", ColumnSelect(keep)), ("fill", FillNA0()), ("clf", PyGAMClassifier())])


P2_GRID = {"clf__n_splines": [5, 10, 20]}

EXACT = {"P4_exact": (p4_exact, P4_GRID, 0.863), "P2_pygam": (p2_pygam, P2_GRID, 0.9012)}

# ---------------- random-search spaces (comment 16) ----------------
SPACES = {
    "P1_stacking_GB_LR": {"clf__gb__learning_rate": loguniform(0.005, 0.3), "clf__gb__n_estimators": randint(50, 600),
                          "clf__gb__max_depth": randint(1, 6), "clf__gb__subsample": uniform(0.5, 0.5), "clf__final_estimator__C": loguniform(1e-3, 1e2)},
    "P4_LASSO_XGBoost": {"lasso__estimator__C": loguniform(0.01, 10), "clf__max_depth": randint(1, 8), "clf__learning_rate": loguniform(0.005, 0.3),
                         "clf__n_estimators": randint(50, 800), "clf__subsample": uniform(0.5, 0.5), "clf__colsample_bytree": uniform(0.3, 0.7),
                         "clf__min_child_weight": loguniform(0.5, 20)},
    "P5_LightGBM": {"clf__max_depth": randint(2, 10), "clf__learning_rate": loguniform(0.005, 0.3), "clf__n_estimators": randint(50, 1000),
                    "clf__num_leaves": randint(4, 64), "clf__subsample": uniform(0.4, 0.6), "clf__colsample_bytree": uniform(0.2, 0.8),
                    "clf__min_child_samples": randint(5, 60)},
    "P6_oversampling_ensemble": {"clf__n_estimators": randint(100, 800), "clf__max_depth": [None, 3, 5, 8, 12, 20], "clf__min_samples_leaf": randint(1, 20),
                                 "clf__max_features": ["sqrt", "log2", 0.3, 0.5, 0.8]},
    "P7_XGBoost": {"clf__max_depth": randint(1, 8), "clf__learning_rate": loguniform(0.005, 0.3), "clf__n_estimators": randint(50, 800),
                   "clf__subsample": uniform(0.5, 0.5), "clf__colsample_bytree": uniform(0.3, 0.7), "clf__min_child_weight": loguniform(0.5, 20)},
    "P8_voting_FS_ensemble": {"vote_select__min_votes": [1, 2, 3, 4], "clf__svm__C": loguniform(0.01, 100), "clf__svm__gamma": ["scale", "auto"],
                              "clf__rf__n_estimators": randint(50, 500), "clf__rf__max_depth": [None, 3, 5, 10], "clf__ada__n_estimators": randint(20, 300),
                              "clf__ada__learning_rate": loguniform(0.01, 2)},
    "P3_RFE_SMOTE_voting": {"rfe__n_features": randint(6, 21), "clf__rf__n_estimators": randint(100, 600), "clf__rf__max_depth": [None, 5, 10],
                            "clf__knn__knn__n_neighbors": randint(3, 40), "clf__xgb__max_depth": randint(1, 7), "clf__xgb__learning_rate": loguniform(0.01, 0.3)},
}


def fold_unit(df, s, make, grid, n_iter, mode, name):
    warnings.simplefilter("ignore")
    seed = 1000 * s["repeat"] + s["fold"]
    idx = df.set_index("patient_id")
    tr, te = idx.loc[s["train"]], idx.loc[s["test"]]
    est = make(seed)
    if n_iter:
        cv = RandomizedSearchCV(est, grid, n_iter=n_iter, cv=inner_cv(4, seed), scoring="roc_auc", n_jobs=1, refit=True, random_state=seed,
                                error_score=np.nan)
    else:
        cv = GridSearchCV(est, grid, cv=inner_cv(4, seed), scoring="roc_auc", n_jobs=1, refit=True)
    cv.fit(tr[FEATS], tr.y_hist)
    p = predict_score(cv.best_estimator_, te[FEATS])
    y = te.y_hist.values
    return dict(mode=mode, model=name, repeat=s["repeat"], fold=s["fold"], auc=roc_auc_score(y, p), acc=accuracy_score(y, p >= 0.5),
                inner_best=float(cv.best_score_), best_params=json.dumps({k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in cv.best_params_.items()}),
                patient_id=list(te.index), y=y.tolist(), p=p.tolist())


def lottery_unit(df, k, make, seed0=0):
    warnings.simplefilter("ignore")
    rs = np.random.RandomState(seed0)
    rss = [rs.randint(0, 2**31 - 1) for _ in range(k + 1)][-1]
    tr, te = train_test_split(df, test_size=0.2, stratify=df.y_hist, random_state=rss)
    m = make(k).fit(tr[FEATS], tr.y_hist)
    p = predict_score(m, te[FEATS])
    return dict(split=k, acc=accuracy_score(te.y_hist, p >= 0.5), auc=roc_auc_score(te.y_hist, p))


def kaggle_fold_auc(name: str) -> dict:
    out = {}
    for f in glob.glob(str(ROOT / "results/full/S4/*/units/TCGA/*.json")):
        if ".prev" in f:
            continue
        d = json.loads(Path(f).read_text())
        if d.get("valid") and d["model"] == name:
            out[(d["repeat"], d["fold"])] = roc_auc_score(d["y"], d["p"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--exact", action="store_true")
    g.add_argument("--budget", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--pipelines", default="")
    ap.add_argument("--lottery", type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(PROC / "adjudication.csv")
    df = A[A.cohort == "TCGA"].reset_index(drop=True)
    splits, _ = load_splits(PROC / "splits_TCGA.json")
    if a.check:
        name = "P7_XGBoost"
        est, _ = build(name, 0, FEATS)
        res = Parallel(n_jobs=a.jobs)(delayed(fold_unit)(df, s, lambda sd: build(name, sd, FEATS)[0], grid_for(name, est), 0, "check", name) for s in splits)
        k = kaggle_fold_auc(name)
        d = np.array([r["auc"] - k[(r["repeat"], r["fold"])] for r in res])
        rep = dict(model=name, n_folds=len(d), max_abs_fold_diff=float(np.abs(d).max()), mean_local=float(np.mean([r["auc"] for r in res])),
                   mean_kaggle=float(np.mean(list(k.values()))))
        (OUT / "pipelines_check.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return 0
    if a.exact:
        names = [n for n in EXACT if not a.pipelines or n in a.pipelines.split(",")]
        folds, lots = [], []
        for name in names:
            make, grid, rep = EXACT[name]
            res = Parallel(n_jobs=a.jobs, verbose=2)(delayed(fold_unit)(df, s, make, grid, 0, "exact", name) for s in splits)
            folds += res
            pd.DataFrame(folds).drop(columns=["patient_id", "y", "p"]).to_csv(OUT / "pipelines_exact_folds.csv", index=False)
            pd.DataFrame(folds).to_json(OUT / "pipelines_exact_units.json", orient="records")
            lot = Parallel(n_jobs=a.jobs, verbose=2)(delayed(lottery_unit)(df, k, make) for k in range(a.lottery))
            L = pd.DataFrame(lot).assign(pipeline=name, reported=rep)
            lots.append(L)
            pd.concat(lots).to_csv(OUT / "pipelines_exact_lottery.csv", index=False)
            print(name, "fold-mean AUC", np.mean([r["auc"] for r in res]), "acc", np.mean([r["acc"] for r in res]),
                  "lottery percentile", 100 * float((L.acc < rep).mean()), flush=True)
        return 0
    names = a.pipelines.split(",") if a.pipelines else list(SPACES)  # run in the order given
    for name in names:
        res = Parallel(n_jobs=a.jobs, verbose=2)(delayed(fold_unit)(df, s, lambda sd, n=name: build(n, sd, FEATS)[0], SPACES[name], a.budget, f"budget{a.budget}", name)
                                                 for s in splits)
        path = OUT / f"pipelines_budget{a.budget}_folds.csv"
        prev = pd.read_csv(path) if path.exists() else pd.DataFrame()
        cur = pd.DataFrame(res).drop(columns=["patient_id", "y", "p"])
        pd.concat([prev[prev.model != name] if len(prev) else prev, cur]).to_csv(path, index=False)
        print(name, "fold-mean AUC", cur.auc.mean(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
