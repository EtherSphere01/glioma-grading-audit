"""Model registry for the fair benchmark (Plan v4, 25 models). No new model is proposed.

Each entry: factory(seed) -> sklearn-compatible estimator; grid (<= 50 configurations, equal budget); requires (python packages);
device ('cpu' | 'gpu'); feature set ('all' | 'age_idh' | 'idh'). Missing packages -> model marked unavailable (runs on Kaggle).
Every pipeline starts with ColumnSelect -> FillNA(0) (genes not assayed on a panel are treated as not mutated; shown to change AUC by <= 0.002
in feasibility, report §3) -> optional scaling. Fitted preprocessing lives inside the pipeline, so it is refitted inside every CV fold."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier, HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import GENES20


class ColumnSelect(TransformerMixin, BaseEstimator):
    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return X[list(self.cols)] if self.cols is not None else X


class FillNA0(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return (X.fillna(0) if isinstance(X, pd.DataFrame) else np.nan_to_num(np.asarray(X, float), nan=0.0))


class IDHRule(ClassifierMixin, BaseEstimator):
    """Shortcut probe: P(GBM) = 1 if IDH1 and IDH2 not mutated else 0 (no fitting)."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        p = 1.0 - ((X["IDH1"].fillna(0) + X["IDH2"].fillna(0)) > 0).astype(float).values
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def available(pkgs) -> bool:
    for p in pkgs:
        try:
            importlib.import_module(p)
        except Exception:  # noqa: BLE001
            return False
    return True


def _pipe(est, cols, scale: bool):
    steps = [("select", ColumnSelect(cols)), ("fill", FillNA0())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", est))
    return Pipeline(steps)


@dataclass
class Spec:
    name: str
    family: str
    factory: Callable[[int, list], object]
    grid: dict = field(default_factory=dict)
    requires: tuple = ()
    device: str = "cpu"
    features: str = "all"
    note: str = ""
    enabled: bool = True          # False = deliberately not run (reason in note); reported as "not run", never as failed
    proba: bool = True            # False = no calibrated probabilities (AUC only; calibration metrics not reported)

    def build(self, seed: int, feature_cols: list[str]):
        cols = {"all": feature_cols, "age_idh": ["AGE", "IDH1", "IDH2"], "idh": ["IDH1", "IDH2"]}[self.features]
        return self.factory(seed, cols)

    @property
    def is_available(self) -> bool:
        return self.enabled and available(self.requires)


def _sk(est_fn, scale):
    return lambda s, cols: _pipe(est_fn(s), cols, scale)


def _xgb(s):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9, colsample_bytree=0.9, random_state=s, n_jobs=2, eval_metric="logloss")


def _lgbm(s):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=s, n_jobs=2, verbose=-1)


def _cat(s):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=300, learning_rate=0.05, depth=4, random_seed=s, verbose=0, thread_count=2)


def _ebm(s):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(random_state=s, n_jobs=2)


def _tabpfn(s):
    """TabPFN v2 (Hollmann et al. 2025, Nature, doi:10.1038/s41586-024-08328-6), pinned as in the frozen plan.
    Newer tabpfn packages default to later, licence-gated weights (2.5+/3: token + non-commercial licence); v2 weights need no token."""
    from tabpfn import TabPFNClassifier
    try:
        from tabpfn.constants import ModelVersion
    except ImportError:  # older packages: v2 is the default
        return TabPFNClassifier(random_state=s)
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, random_state=s)


def _ftt(s):
    from .neural import FTTransformerClassifier  # Gorishniy et al. NeurIPS 2021 (rtdl_revisiting_models); Kaggle only
    return FTTransformerClassifier(seed=s)


def _naim(s):
    from .neural import NAIMClassifier  # Caruso et al. 2026, AI Open, doi:10.1016/j.aiopen.2026.02.005; Kaggle only
    return NAIMClassifier(seed=s)


def registry() -> dict[str, Spec]:
    LR = lambda s: LogisticRegression(C=1.0, solver="liblinear", max_iter=3000, random_state=s)
    specs = [
        # shortcut / reference
        Spec("IDH_rule", "shortcut", lambda s, c: IDHRule(), features="idh", note="no fitting"),
        Spec("LR_age_IDH", "reference", _sk(LR, True), {"clf__C": [0.01, 0.1, 1, 10, 100]}, features="age_idh"),
        # the 14 base models of the reference study (grids from their Table 4, capped at 50 configurations)
        Spec("LR", "linear", _sk(LR, True), {"clf__C": [0.01, 0.1, 1, 10], "clf__solver": ["liblinear", "saga"]}),
        Spec("SVM", "kernel", _sk(lambda s: SVC(probability=True, random_state=s), True), {"clf__C": [0.1, 1, 10], "clf__kernel": ["linear", "rbf", "poly"], "clf__gamma": ["scale", "auto"]}),
        Spec("DT", "tree", _sk(lambda s: DecisionTreeClassifier(random_state=s), False), {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [None, 10, 20, 30], "clf__min_samples_split": [2, 5, 10]}),
        Spec("RF", "tree_ensemble", _sk(lambda s: RandomForestClassifier(random_state=s, n_jobs=2), False), {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [None, 10, 20], "clf__min_samples_split": [2, 5, 10]}),
        Spec("GB", "boosting", _sk(lambda s: GradientBoostingClassifier(random_state=s), False), {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.01, 0.1, 0.2], "clf__max_depth": [3, 5, 7]}),
        Spec("AdaBoost", "boosting", _sk(lambda s: AdaBoostClassifier(random_state=s), False), {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.01, 0.1, 1]}),
        Spec("Bagging", "tree_ensemble", _sk(lambda s: BaggingClassifier(random_state=s, n_jobs=2), False), {"clf__n_estimators": [10, 50, 100], "clf__max_samples": [0.5, 0.7, 1.0]}),
        Spec("ExtraTrees", "tree_ensemble", _sk(lambda s: ExtraTreesClassifier(random_state=s, n_jobs=2), False), {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [None, 10, 20], "clf__min_samples_split": [2, 5, 10]}),
        Spec("KNN", "instance", _sk(lambda s: KNeighborsClassifier(), True), {"clf__n_neighbors": [3, 5, 7], "clf__weights": ["uniform", "distance"], "clf__metric": ["euclidean", "manhattan"]}),
        Spec("NB", "probabilistic", _sk(lambda s: GaussianNB(), False), {}),
        Spec("Ridge", "linear", _sk(lambda s: RidgeClassifier(), True), {"clf__alpha": [0.1, 1, 10], "clf__solver": ["auto", "sparse_cg", "saga"]}, note="no predict_proba: decision function min-max scaled per fold for AUC only", proba=False),
        Spec("LDA", "linear", _sk(lambda s: LinearDiscriminantAnalysis(), True), {"clf__solver": ["svd", "lsqr"]}),
        Spec("QDA", "probabilistic", _sk(lambda s: QuadraticDiscriminantAnalysis(), True), {"clf__reg_param": [0.01, 0.1, 0.5]},
             note="reg_param 0.0 replaced by 0.01: unregularised QDA is singular when a gene is constant within a class (deviation D-QDA-grid)"),
        Spec("MLP", "neural_sklearn", _sk(lambda s: MLPClassifier(max_iter=500, random_state=s), True),
             {"clf__hidden_layer_sizes": [(50,), (100,), (50, 50)], "clf__activation": ["relu", "tanh"], "clf__learning_rate_init": [0.001, 0.01]}),
        # boosting libraries and glass-box (Kaggle if not installed locally)
        Spec("XGBoost", "boosting", _sk(_xgb, False), {"clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1], "clf__n_estimators": [200, 400]}, ("xgboost",)),
        Spec("LightGBM", "boosting", _sk(_lgbm, False), {"clf__num_leaves": [7, 15, 31], "clf__learning_rate": [0.03, 0.1], "clf__n_estimators": [200, 400]}, ("lightgbm",)),
        Spec("CatBoost", "boosting", _sk(_cat, False), {"clf__depth": [3, 4, 6], "clf__learning_rate": [0.03, 0.1]}, ("catboost",)),
        Spec("HistGB", "boosting", _sk(lambda s: HistGradientBoostingClassifier(random_state=s), False), {"clf__max_leaf_nodes": [7, 15, 31], "clf__learning_rate": [0.03, 0.1]}, note="local stand-in for LightGBM-type GBDT"),
        Spec("EBM", "glassbox_GAM", _sk(_ebm, False), {}, ("interpret",), note="GAM family (cf. P2 GAM)"),
        # recent tabular SOTA (GPU, Kaggle only)
        Spec("TabPFNv2", "foundation", _sk(_tabpfn, False), {}, ("tabpfn", "torch"), "gpu", note="no tuning by design"),
        Spec("FT_Transformer", "transformer", _sk(_ftt, True), {"clf__lr": [1e-4, 3e-4, 1e-3], "clf__weight_decay": [1e-5, 1e-4]},
             ("torch", "rtdl_revisiting_models"), "gpu", note="AdamW lr x weight decay tuned (6 configs, inner 4-fold); architecture at the authors' defaults"),
        Spec("NAIM", "transformer_missing_aware", _sk(_naim, True), {}, ("torch",), "gpu", note="not run: authors' code must be vendored (authorisation pending)", enabled=False),
        # reference-study ensembles (documented hyper-parameters, Table 6)
        Spec("RS_stacking_GB_LR", "ensemble", lambda s, c: _pipe(rs_stacking(s), c, False), {}, note="reference study; see reference.py"),
        Spec("RS_voting_GB_LR", "ensemble", lambda s, c: _pipe(VotingClassifier([("gb", GradientBoostingClassifier(learning_rate=0.01, max_depth=3, n_estimators=200, random_state=s)),
                                                                                  ("lr", LogisticRegression(C=10, solver="liblinear", max_iter=3000, random_state=s))], voting="soft"), c, True), {}),
    ]
    return {s.name: s for s in specs}


def rs_stacking(seed: int):
    gb = GradientBoostingClassifier(learning_rate=0.01, max_depth=3, n_estimators=200, random_state=seed)
    lr = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=10, solver="liblinear", random_state=seed, max_iter=3000))])
    return StackingClassifier([("gb", gb), ("lr", lr)], final_estimator=LogisticRegression(max_iter=3000), cv=5, stack_method="predict_proba")


def predict_score(model, X) -> np.ndarray:
    """Probability of GBM; for classifiers without predict_proba, min-max scaled decision function (AUC-valid only; flagged)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:  # noqa: BLE001
            pass
    d = model.decision_function(X)
    return (d - d.min()) / (d.max() - d.min() + 1e-12)


NO_PROBA = {"Ridge", "IDH_rule"}  # AUC only (Ridge: decision scores; IDH rule: hard 0/1)
ESSENTIAL = ["IDH_rule", "LR_age_IDH", "LR", "RS_stacking_GB_LR", "HistGB"]
