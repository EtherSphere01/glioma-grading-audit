"""Revision R1: the same audit protocol on three other heavily reused public clinical tabular benchmarks (reviewer comment 4).
Run in .venv-r1.

Benchmarks (files in data/raw/benchmarks, SHA-256 recorded in benchmarks_manifest.json):
  pima   Pima Indians Diabetes (OpenML 37; n = 768, 8 predictors, 268 positive); zeros in glucose, blood pressure, skin fold,
         insulin and BMI are physiologically impossible and treated as missing (median imputation inside training folds)
  wdbc   Wisconsin Diagnostic Breast Cancer (UCI 17; n = 569, 30 predictors, 212 malignant)
  heart  Cleveland Heart Disease (UCI 45, processed.cleveland; n = 303, 13 predictors, outcome = any disease, 139 positive);
         6 missing values in ca/thal imputed inside training folds
Protocol (identical to the glioma audit):
  1. frozen 5 x 5 stratified splits (seed 20261111), 4-fold inner grid search (<= 50 configurations) for 12 standard models plus a
     two-variable logistic regression whose two predictors are chosen inside each training fold by univariate AUC (the analogue of
     LR(age + IDH)); metric = mean of the 25 per-fold AUCs / accuracies; Nadeau-Bengio 90 % intervals of dAUC vs LR(all) and LR(2 var.)
  2. split lottery: 1,000 stratified 80/20 splits for LR(all), the best tree ensemble and the stacking GB + LR reference-style model
  3. leakage: pre-split SMOTE (scored on the resampled set and on real patients only) and pre-split SelectKBest(MI, k = half the
     predictors), 10 seeds, LR and RF (tools/h3_sensitivity.run_one)
Usage: .venv-r1/bin/python tools/r1_benchmarks.py [--jobs 8] [--lottery 1000]
Output: results/full/R1/bench_<name>_folds.csv, bench_<name>_lottery.csv, bench_<name>_leakage.csv, bench_summary.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as t_dist
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data" / "raw" / "benchmarks"
OUT = ROOT / "results" / "full" / "R1"
SEED = 20261111


def load(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    if name == "pima":
        rows = [l.strip() for l in (RAW / "pima_openml37.arff").read_text().splitlines() if l.strip() and not l.startswith(("@", "%"))]
        d = pd.DataFrame([r.split(",") for r in rows], columns=["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class"])
        y = (d.pop("class").str.strip() == "tested_positive").astype(int).values
        X = d.astype(float)
        for c in ("plas", "pres", "skin", "insu", "mass"):
            X.loc[X[c] == 0, c] = np.nan
        return X, y
    if name == "wdbc":
        d = pd.read_csv(RAW / "wdbc.data", header=None)
        y = (d[1] == "M").astype(int).values
        X = d.drop(columns=[0, 1])
        X.columns = [f"f{i}" for i in range(X.shape[1])]
        return X.astype(float), y
    if name == "heart":
        d = pd.read_csv(RAW / "processed.cleveland.data", header=None, na_values="?")
        d.columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
        y = (d.pop("num") > 0).astype(int).values
        return d.astype(float), y
    raise KeyError(name)


class TwoVarLR(ClassifierMixin, BaseEstimator):
    """Logistic regression on the two predictors with the highest univariate AUC (|AUC - 0.5|) in the training data."""

    def fit(self, X, y):
        X = np.asarray(X, float)
        s = [abs(roc_auc_score(y, X[:, j]) - 0.5) if np.unique(X[:, j]).size > 1 else 0 for j in range(X.shape[1])]
        self.cols_ = np.argsort(s)[-2:]
        self.m_ = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))]).fit(X[:, self.cols_], y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(np.asarray(X, float)[:, self.cols_])


def models(seed: int) -> dict:
    from interpret.glassbox import ExplainableBoostingClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    imp = ("imp", SimpleImputer(strategy="median"))
    sc = ("sc", StandardScaler())
    P = lambda *s: Pipeline([imp, *s])  # noqa: E731
    stack = StackingClassifier([("gb", GradientBoostingClassifier(learning_rate=0.01, n_estimators=200, max_depth=3, random_state=seed)),
                                ("lr", Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=10, max_iter=5000))]))],
                               final_estimator=LogisticRegression(max_iter=5000), cv=5)
    return {
        "LR_2var": (P(("clf", TwoVarLR())), {}),
        "LR": (P(sc, ("clf", LogisticRegression(max_iter=5000))), {"clf__C": [0.01, 0.1, 1, 10, 100]}),
        "LDA": (P(sc, ("clf", LinearDiscriminantAnalysis())), {}),
        "NB": (P(("clf", GaussianNB())), {}),
        "KNN": (P(sc, ("clf", KNeighborsClassifier())), {"clf__n_neighbors": [5, 11, 21, 41]}),
        "SVM_RBF": (P(sc, ("clf", SVC(probability=True, random_state=seed))), {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}),
        "RF": (P(("clf", RandomForestClassifier(300, random_state=seed, n_jobs=1))), {"clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 5]}),
        "ExtraTrees": (P(("clf", ExtraTreesClassifier(300, random_state=seed, n_jobs=1))), {"clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 5]}),
        "XGBoost": (P(("clf", XGBClassifier(n_estimators=300, random_state=seed, n_jobs=1, eval_metric="logloss"))),
                    {"clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1]}),
        "LightGBM": (P(("clf", LGBMClassifier(n_estimators=300, random_state=seed, n_jobs=1, verbose=-1))),
                     {"clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1]}),
        "HistGB": (Pipeline([("clf", HistGradientBoostingClassifier(random_state=seed))]), {"clf__max_leaf_nodes": [7, 15, 31], "clf__learning_rate": [0.03, 0.1]}),
        "EBM": (P(("clf", ExplainableBoostingClassifier(random_state=seed))), {"clf__interactions": [0, 10]}),
        "MLP": (P(sc, ("clf", MLPClassifier((64, 32), max_iter=2000, early_stopping=True, random_state=seed))), {"clf__alpha": [1e-4, 1e-2, 1]}),
        "Stacking_GB_LR": (P(("clf", stack)), {}),
    }


def frozen_splits(y: np.ndarray) -> list[dict]:
    out = []
    for r in range(5):
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(np.zeros(len(y)), y)):
            out.append(dict(repeat=r, fold=f, train=tr.tolist(), test=te.tolist()))
    return out


def fold_unit(X, y, s, name):
    warnings.simplefilter("ignore")
    seed = 1000 * s["repeat"] + s["fold"]
    est, grid = models(seed)[name]
    tr, te = np.array(s["train"]), np.array(s["test"])
    if grid:
        m = GridSearchCV(est, grid, cv=StratifiedKFold(4, shuffle=True, random_state=seed), scoring="roc_auc", n_jobs=1).fit(X.iloc[tr], y[tr]).best_estimator_
    else:
        m = clone(est).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    return dict(model=name, repeat=s["repeat"], fold=s["fold"], n_test=len(te), auc=roc_auc_score(y[te], p), acc=accuracy_score(y[te], p >= 0.5))


def lottery_unit(X, y, k, name):
    warnings.simplefilter("ignore")
    rs = np.random.RandomState(SEED + 7 * k)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=rs.randint(0, 2**31 - 1))
    est, _ = models(k)[name]
    m = clone(est).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    return dict(model=name, split=k, acc=accuracy_score(y[te], p >= 0.5), auc=roc_auc_score(y[te], p))


def nb(d, n_test, n_train, level=0.90):
    J = len(d)
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    q = t_dist.ppf(0.5 + level / 2, J - 1)
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se), float(2 * t_dist.sf(abs(d.mean() / se), J - 1)) if se > 0 else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--lottery", type=int, default=1000)
    ap.add_argument("--datasets", default="pima,wdbc,heart")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(RAW.glob("*")) if f.is_file()}
    (OUT / "benchmarks_manifest.json").write_text(json.dumps(man, indent=1))
    from h3_sensitivity import run_one
    summary = []
    for name in a.datasets.split(","):
        X, y = load(name)
        splits = frozen_splits(y)
        names = list(models(0))
        res = Parallel(n_jobs=a.jobs)(delayed(fold_unit)(X, y, s, m) for m in names for s in splits)
        F = pd.DataFrame(res)
        F.to_csv(OUT / f"bench_{name}_folds.csv", index=False)
        means = F.groupby("model")[["auc", "acc"]].mean()
        best_tree = means.loc[["RF", "ExtraTrees", "XGBoost", "LightGBM", "HistGB"]].auc.idxmax()
        lot = Parallel(n_jobs=a.jobs)(delayed(lottery_unit)(X, y, k, m) for m in ("LR", best_tree, "Stacking_GB_LR") for k in range(a.lottery))
        L = pd.DataFrame(lot)
        L.to_csv(OUT / f"bench_{name}_lottery.csv", index=False)
        Xi = SimpleImputer(strategy="median").fit_transform(X)  # leakage arms need complete data; imputation is not the practice tested
        leak = []
        for model in ("LR", "RF"):
            for seed in range(10):
                for r in run_one(Xi, y, model, seed) if model == "RF" else run_one(Xi, y, model, seed):
                    leak.append(dict(r, dataset=name))
        pd.DataFrame(leak).to_csv(OUT / f"bench_{name}_leakage.csv", index=False)
        n_test = len(y) / 5
        for ref in ("LR", "LR_2var"):
            for m in names:
                if m == ref:
                    continue
                a_ = F[F.model == m].sort_values(["repeat", "fold"]).auc.values
                b_ = F[F.model == ref].sort_values(["repeat", "fold"]).auc.values
                mean, lo, hi, p = nb(a_ - b_, n_test, len(y) - n_test)
                summary.append(dict(dataset=name, n=len(y), positives=int(y.sum()), p_features=X.shape[1], reference=ref, model=m,
                                    auc=float(a_.mean()), acc=float(F[F.model == m].acc.mean()), d_auc=mean, ci90_lo=lo, ci90_hi=hi, p_nb=p,
                                    equiv_002=bool(lo > -0.02 and hi < 0.02)))
        print(name, "done; best tree", best_tree, flush=True)
        print(means.sort_values("auc", ascending=False).round(4).to_string(), flush=True)
        pd.DataFrame(summary).to_csv(OUT / "bench_summary.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
