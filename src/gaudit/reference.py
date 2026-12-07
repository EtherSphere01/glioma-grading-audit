"""Reconstruction of the reference study (doi:10.1016/j.cmpbup.2026.100265)
under its documented implementation, plus the implementation-sensitivity grid and the seeded SHAP direction analysis.

Documented pipeline (paper §3.3-3.4, Tables 4/6, Algorithm 1): TCGA_InfoWithGrade.csv; drop duplicates; Number_of_mutations = % of the
20 genes mutated; stratified 80/20 split, random_state=42; z-score fitted on train; stacking GB(lr=0.01, depth=3, n=200) + LR(C=10,
liblinear) with LR meta-learner on 5-fold out-of-fold predictions; SHAP for P(GBM).
Reported (not reproduced here): accuracy 94.05 %, AUC 0.96, TN/FP/FN/TP 89/8/2/69 (n_test = 168)."""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import GENES20, RAW
from .metrics import clf_metrics

REPORTED = dict(acc=0.9405, prec=0.8846, rec=0.9718, f1=0.9324, mcc=0.88, auc=0.96, tn=89, fp=8, fn=2, tp=69, n_test=168)
RACE = {"white": 0, "black or african american": 1, "asian": 2, "american indian or alaska native": 3}

TUNED = {  # the reference study, Table 6 (best hyper-parameters)
    "LR": lambda s: LogisticRegression(C=10, solver="liblinear", random_state=s, max_iter=3000),
    "SVM": lambda s: SVC(C=1, gamma="scale", kernel="linear", probability=True, random_state=s),
    "DT": lambda s: DecisionTreeClassifier(criterion="entropy", max_depth=10, min_samples_split=2, random_state=s),
    "RF": lambda s: RandomForestClassifier(max_depth=10, min_samples_split=10, n_estimators=100, random_state=s, n_jobs=2),
    "GB": lambda s: GradientBoostingClassifier(learning_rate=0.01, max_depth=3, n_estimators=200, random_state=s),
    "AdaBoost": lambda s: AdaBoostClassifier(learning_rate=1, n_estimators=100, random_state=s),
    "Bagging": lambda s: BaggingClassifier(max_samples=0.5, n_estimators=100, random_state=s, n_jobs=2),
    "ET": lambda s: ExtraTreesClassifier(max_depth=10, min_samples_split=10, n_estimators=100, random_state=s, n_jobs=2),
    "KNN": lambda s: KNeighborsClassifier(metric="manhattan", n_neighbors=7, weights="uniform"),
    "NB": lambda s: GaussianNB(),
    "Ridge": lambda s: RidgeClassifier(alpha=10, solver="auto"),
    "LDA": lambda s: LinearDiscriminantAnalysis(solver="svd"),
    "QDA": lambda s: QuadraticDiscriminantAnalysis(reg_param=0.1),
    "MLP": lambda s: MLPClassifier(activation="relu", hidden_layer_sizes=(50,), learning_rate_init=0.001, max_iter=200, solver="adam", random_state=s),
}
STACK = [["SVM", "KNN"], ["Bagging", "Ridge"], ["GB", "LR"], ["RF", "SVM", "Ridge"], ["LR", "SVM", "LDA"], ["RF", "SVM", "Ridge", "LR"]]
VOTE = [["SVM", "KNN"], ["Bagging", "LR"], ["GB", "LR"], ["RF", "SVM", "LR"], ["LR", "SVM", "LDA"], ["RF", "SVM", "LR"]]


def load(source: str = "InfoWithGrade", raw=RAW) -> pd.DataFrame:
    if source == "InfoWithGrade":
        return pd.read_csv(raw / "uci" / "raw" / "TCGA_InfoWithGrade.csv")
    u = pd.read_csv(raw / "uci" / "raw" / "TCGA_GBM_LGG_Mutations_all.csv", encoding="utf-8-sig")
    u = u[~u.apply(lambda r: r.astype(str).str.contains("--|not reported").any(), axis=1)]
    age = u.Age_at_diagnosis.map(lambda s: float(s.split()[0]) + (float(s.split()[2]) / 365.25 if len(s.split()) > 2 else 0))
    d = pd.DataFrame({"Grade": (u.Grade == "GBM").astype(int), "Gender": (u.Gender == "Female").astype(int), "Age_at_diagnosis": age, "Race": u.Race.map(RACE)})
    for g in GENES20:
        d[g] = (u[g] == "MUTATED").astype(int).values
    return d.reset_index(drop=True)


def prepare(d: pd.DataFrame, dedup=True, nmut="percent", scale="age_nmut", split_seed=42):
    d = d.drop_duplicates().reset_index(drop=True) if dedup else d.copy()
    if nmut == "percent":
        d["Number_of_mutations"] = d[GENES20].sum(axis=1) / len(GENES20) * 100
    elif nmut == "count":
        d["Number_of_mutations"] = d[GENES20].sum(axis=1)
    X = [c for c in d.columns if c != "Grade"]
    tr, te = train_test_split(d, test_size=0.2, stratify=d.Grade, random_state=split_seed)
    cols = {"age_nmut": [c for c in ["Age_at_diagnosis", "Number_of_mutations"] if c in X], "all": X, "none": []}[scale.replace("_leaky", "")]
    tr, te = tr.copy(), te.copy()
    if cols:
        sc = StandardScaler().fit((d if scale.endswith("_leaky") else tr)[cols])
        tr[cols] = sc.transform(tr[cols]); te[cols] = sc.transform(te[cols])
    return tr, te, X


def stacking(names, seed, passthrough=False, cv=5, meta_C=1.0):
    return StackingClassifier([(n, TUNED[n](seed)) for n in names], final_estimator=LogisticRegression(C=meta_C, max_iter=3000), cv=cv, passthrough=passthrough)


def score(model, tr, te, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(tr[X], tr.Grade)
    p = model.predict_proba(te[X])[:, 1] if hasattr(model, "predict_proba") else model.decision_function(te[X])
    m = clf_metrics(te.Grade.values, (p - p.min()) / (p.max() - p.min() + 1e-12) if not hasattr(model, "predict_proba") else p)
    m["acc"] = float((model.predict(te[X]) == te.Grade.values).mean())
    return m, p


def reconstruct(raw=RAW, seed=42) -> dict:
    tr, te, X = prepare(load(raw=raw))
    m, _ = score(stacking(["GB", "LR"], seed), tr, te, X)
    return dict(reported=REPORTED, reconstructed=m, n_train=len(tr), n_test=len(te), test_class_counts=te.Grade.value_counts().to_dict())


def sensitivity_grid(raw=RAW) -> pd.DataFrame:
    base = dict(source="InfoWithGrade", dedup=True, nmut="percent", scale="age_nmut")
    rows = []

    def run(tag, cfg, mk, seeds=(42,)):
        tr, te, X = prepare(load(cfg["source"], raw), cfg["dedup"], cfg["nmut"], cfg["scale"])
        ms = [score(mk(s), tr, te, X)[0] for s in seeds]
        rows.append(dict(tag=tag, **cfg, n_train=len(tr), n_test=len(te), acc_mean=np.mean([m["acc"] for m in ms]), acc_max=np.max([m["acc"] for m in ms]),
                         auc_mean=np.mean([m["auc"] for m in ms]), n_seeds=len(seeds)))
    gl = lambda s: stacking(["GB", "LR"], s)
    run("baseline (documented)", base, gl)
    for k, vals in [("source", ["Mutations_all"]), ("dedup", [False]), ("nmut", ["count", "none"]), ("scale", ["all", "none", "age_nmut_leaky", "all_leaky"])]:
        for v in vals:
            run(f"{k}={v}", {**base, k: v}, gl)
    run("stack passthrough", base, lambda s: stacking(["GB", "LR"], s, passthrough=True))
    run("stack cv=10", base, lambda s: stacking(["GB", "LR"], s, cv=10))
    run("meta C=10", base, lambda s: stacking(["GB", "LR"], s, meta_C=10))
    run("training seeds 0-19 (split fixed 42)", base, gl, seeds=range(20))
    return pd.DataFrame(rows)


def all_models_on_split(raw=RAW) -> pd.DataFrame:
    """Selection-on-test upper bound: best test accuracy among all 26 documented models on the documented split."""
    tr, te, X = prepare(load(raw=raw))
    out = []
    for n, f in TUNED.items():
        out.append(("base:" + n, score(f(42), tr, te, X)[0]["acc"]))
    for c in STACK:
        out.append(("stack:" + "+".join(c), score(stacking(c, 42), tr, te, X)[0]["acc"]))
    for c in VOTE:
        est = [(n + str(i), TUNED[n](42)) for i, n in enumerate(c) if n != "Ridge"]
        out.append(("vote:" + "+".join(c), score(VotingClassifier(est, voting="soft"), tr, te, X)[0]["acc"]))
    return pd.DataFrame(out, columns=["model", "test_acc"]).sort_values("test_acc", ascending=False).reset_index(drop=True)


def shap_direction(model, tr, te, X, n_bg=15, nsamples=200, seed=0) -> dict:
    """Seeded KernelSHAP (Lundberg & Lee 2017) for P(GBM): mean SHAP(mutated) - mean SHAP(wild-type) per gene, and mean |SHAP|."""
    import shap
    np.random.seed(seed)  # KernelExplainer samples coalitions with the global numpy RNG
    f = lambda Z: model.predict_proba(pd.DataFrame(Z, columns=X))[:, 1]
    bg = shap.kmeans(tr[X].values, n_bg)
    with contextlib.redirect_stderr(io.StringIO()):
        sv = np.asarray(shap.KernelExplainer(f, bg).shap_values(te[X].values, nsamples=nsamples, silent=True))
    out = {}
    for j, c in enumerate(X):
        out[f"meanabs_{c}"] = float(np.mean(np.abs(sv[:, j])))
        if c in GENES20:
            xm = te[c].values > 0.5
            out[f"dir_{c}"] = float(sv[xm, j].mean() - sv[~xm, j].mean()) if xm.any() and (~xm).any() else np.nan
    return out


def resamples(raw=RAW, n=25, seed=2026, with_shap=True) -> pd.DataFrame:
    d = load(raw=raw).drop_duplicates().reset_index(drop=True)
    d["Number_of_mutations"] = d[GENES20].sum(axis=1) / len(GENES20) * 100
    X = [c for c in d.columns if c != "Grade"]
    rows = []
    for k, (a, b) in enumerate(StratifiedShuffleSplit(n_splits=n, test_size=0.2, random_state=seed).split(d, d.Grade)):
        tr, te = d.iloc[a].copy(), d.iloc[b].copy()
        sc = StandardScaler().fit(tr[["Age_at_diagnosis", "Number_of_mutations"]])
        for z in (tr, te):
            z[["Age_at_diagnosis", "Number_of_mutations"]] = sc.transform(z[["Age_at_diagnosis", "Number_of_mutations"]])
        model = stacking(["GB", "LR"], 42)
        m, _ = score(model, tr, te, X)
        rec = dict(split=k, **m)
        if with_shap:
            rec.update(shap_direction(model, tr, te, X, seed=k))
        rows.append(rec)
    return pd.DataFrame(rows)
