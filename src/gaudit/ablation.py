"""Component ablation (preregistration addendum A1, section 5; descriptive).

For every implemented published pipeline (P1-P8 and A1) with at least two components, one variant per component, each removing or
replacing exactly one component:
  no_oversampling  SMOTE removed
  no_fs            feature selection removed (all features the pipeline receives)
  no_tuning        hyper-parameter tuning removed (the pipeline's own fixed settings / library defaults)
  best_member      ensemble replaced by its best single member, chosen by inner-CV AUC on the training data
  lr_final         final model replaced by logistic regression (standardised) on the pipeline's own features
TCGA only, the same frozen 5 x 5 splits; outcome = AUC(variant) - AUC(full pipeline) per fold (S6 / tools)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import ColumnSelect
from .pipelines import PIPELINES, build as build_p, grid_for
from .pipelines_a1 import A1_PIPELINES, build_a1, grid_a1

ABL_SPEC = "ablation-A1"


class BestMember(ClassifierMixin, BaseEstimator):
    """Fits each ensemble member, keeps the one with the best inner 5-fold CV AUC on the training data, refits it on all of it."""

    def __init__(self, members=None, seed=0):
        self.members, self.seed = members, seed

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        cv = StratifiedKFold(5, shuffle=True, random_state=self.seed)
        scores = {}
        for name, est in self.members:
            p = cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]
            scores[name] = roc_auc_score(y, p)
        self.scores_ = scores
        self.chosen_ = max(scores, key=lambda k: (scores[k], k))
        self.model_ = clone(dict(self.members)[self.chosen_]).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def _lr():
    return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=3000))])


# Components each pipeline has (from its specification); ablations listed in this order.
COMPONENTS = {
    "P1_stacking_GB_LR": ["no_tuning", "best_member", "lr_final"],
    "P2_GAM": ["no_fs", "no_tuning", "lr_final"],
    "P3_RFE_SMOTE_voting": ["no_fs", "no_oversampling", "no_tuning", "best_member", "lr_final"],
    "P4_LASSO_XGBoost": ["no_fs", "no_tuning", "lr_final"],
    "P5_LightGBM": ["no_tuning", "lr_final"],
    "P6_oversampling_ensemble": ["no_oversampling", "no_tuning", "lr_final"],
    "P7_XGBoost": ["no_fs", "no_tuning", "lr_final"],
    "P8_voting_FS_ensemble": ["no_fs", "no_tuning", "best_member", "lr_final"],
    "A1_S045_weighted_FS_SVM": ["no_fs", "lr_final"],
    "A1_S080_LR": [],                                   # one component (tuning only): fewer than two -> not ablated
    "A1_S002_gated_fusion": ["no_fs", "lr_final"],
    "A1_S016_VQC": ["lr_final"],                        # no_fs not applicable: a VQC on all 22 features needs 22 qubits (logged)
}
NOT_APPLICABLE = {"A1_S016_VQC": {"no_fs": "a variational circuit on all 22 features would need 22 qubits; not simulable within budget"},
                  "A1_S080_LR": {"*": "only one component (tuning); the addendum ablates pipelines with >= 2 components"}}


def _variant_p(name: str, comp: str, seed: int, cols: list[str]):
    est, _ = build_p(name, seed, cols)
    grid = grid_for(name, est)
    steps = list(est.steps)
    names = [n for n, _ in steps]
    if comp == "no_tuning":
        return est, {}
    if comp == "no_oversampling":
        steps = [(n, s) for n, s in steps if n != "smote"]
        grid = {k: v for k, v in grid.items() if not k.startswith("smote__")}
    elif comp == "no_fs":
        fs = {"rfe", "lasso", "vote_select"}
        steps = [(n, s) for n, s in steps if n not in fs]
        steps = [(n, ColumnSelect(cols)) if n == "select_cols" else (n, s) for n, s in steps]   # P2 (BCOR) / P7 (8 features) subsets
        grid = {k: v for k, v in grid.items() if k.split("__")[0] not in fs}
    elif comp == "best_member":
        clf = dict(steps)["clf"]
        members = clf.estimators if isinstance(clf, (VotingClassifier, StackingClassifier)) else None
        if members is None:
            raise ValueError(f"{name} has no ensemble")
        steps = [(n, BestMember(members, seed)) if n == "clf" else (n, s) for n, s in steps]
        grid = {k: v for k, v in grid.items() if not k.startswith("clf__")}   # other steps keep their tuning (one change only)
    elif comp == "lr_final":
        steps = [(n, _lr()) if n == "clf" else (n, s) for n, s in steps]
        grid = {k: v for k, v in grid.items() if not k.startswith("clf__")}
    else:
        raise KeyError(comp)
    assert "clf" in names
    return type(est)(steps), grid


def _variant_a1(name: str, comp: str, seed: int, cols: list[str]):
    est, _ = build_a1(name, seed, cols)
    if comp in ("no_fs", "lr_final") and hasattr(est, "ablate"):
        est.set_params(ablate=comp)
        return est, {}
    raise KeyError(f"{name}: {comp}")


def variants() -> list[tuple[str, str]]:
    return [(p, c) for p, comps in COMPONENTS.items() for c in comps]


def build_variant(name: str, comp: str, seed: int, cols: list[str]):
    """Returns (estimator, grid) for one ablation variant."""
    if name in PIPELINES:
        return _variant_p(name, comp, seed, cols)
    if name in A1_PIPELINES:
        return _variant_a1(name, comp, seed, cols)
    raise KeyError(name)


def variant_id(name: str, comp: str) -> str:
    return f"{name}__{comp}"
