"""The eight published pipelines re-implemented for the reproducibility audit (Plan v4 Workstream 1).

Each pipeline has two modes:
  as_documented: the steps/hyper-parameters stated by the authors, evaluated with their own split protocol where stated;
  fair:          the same steps inside the common leakage-safe nested protocol (all resampling/selection/scaling inside folds).
STATUS (deviation D-FULLTEXT): P1-P8 are all specified from full-text readings (plan_build/12_FULLTEXT_EXTRACTION.md). Every unstated choice is logged in ASSUMPTIONS. Nothing here is a new method."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectorMixin
from sklearn.linear_model import ElasticNet, LogisticRegression, LogisticRegressionCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .models import ColumnSelect, FillNA0, rs_stacking, available

PIPELINES = {
    "P1_stacking_GB_LR": dict(doi="10.1016/j.cmpbup.2026.100265", read="full text", reported={"acc": 0.9405, "auc": 0.96}, split="stratified 80/20, seed 42"),
    "P2_GAM": dict(doi="10.1016/j.jgeb.2026.100669", read="full text", reported={"acc": 0.9012, "f1": 0.8975, "cv_acc_own": 0.871}, split="80/20 held-out; Bayesian optimisation with 10-fold CV on training (MATLAB)"),
    "P3_RFE_SMOTE_voting": dict(doi="10.1371/journal.pone.0314831", read="full text + code", reported={"auc_tcga": 0.928, "auc_cgga": 0.794}, split="80/20, random_state=42, not stratified; CGGA external"),
    "P4_LASSO_XGBoost": dict(doi="10.3390/biomedinformatics5030034", read="full text", reported={"acc": 0.863, "auc": 0.93, "acc_lr": 0.8809}, split="stratified 80/20; selection in training only"),
    "P5_LightGBM": dict(doi="10.1016/j.infoh.2024.12.001", read="full text", reported={"acc": 0.8988, "acc_rf_same_split": 0.8690}, split="80/20, random_state=42, single split; random search 100 x 10-fold CV"),
    "P6_oversampling_ensemble": dict(doi="10.1038/s41598-024-68291-0", read="full text", reported={"cv_acc": 0.882, "auc": 0.923, "note": "ensembles significantly better than 3/4 single models"}, split="stratified 10-fold CV"),
    "P7_XGBoost": dict(doi="10.1109/ACCESS.2024.3370238", read="full text", reported={"acc": 0.88, "auc": 0.92}, split="shuffled 80/20, single split"),
    "P8_voting_FS_ensemble": dict(doi="10.3390/ijms232214155", read="full text", reported={"cv_acc_tcga": 0.87606, "cv_acc_cgga": 0.79668}, split="10-fold CV, selection inside folds"),
}

ASSUMPTIONS = {
    "P2_GAM": ["boosted GAM with pairwise interactions (MATLAB) implemented as Explainable Boosting Machine with interactions (interpret)",
               "documented mRMR step removed only BCOR -> BCOR dropped; Bayesian optimisation replaced by the common grid budget in fair mode"],
    "P3_RFE_SMOTE_voting": ["features = RFE(RF) intersect RFE(elastic net, l1_ratio 0.9) with n = 14 (as in the authors' code), refitted inside training folds in fair mode",
                            "SMOTE on training folds only; Voting25 = soft voting of KNN + XGBoost + RF (XGBoost -> HistGB if xgboost is unavailable, flagged)"],
    "P4_LASSO_XGBoost": ["Boruta n LASSO n SHAP selection approximated by L1-logistic SelectFromModel (Boruta / SHAP not reproduced)",
                         "XGBoost as final model (HistGradientBoosting fallback, flagged); reported XGBoost test accuracy 0.863 used for the split lottery"],
    "P5_LightGBM": ["documented tuned LightGBM: 450 trees, max_depth 5, learning_rate 0.028, subsample 0.46, colsample_bytree 0.26 (HistGB fallback, flagged)"],
    "P6_oversampling_ensemble": ["documented best model: z-scored age + SMOTE (training folds) + random forest; CatBoost variant not separately re-run"],
    "P7_XGBoost": ["documented 8 features (IDH1, age, PIK3CA, ATRX, PTEN, CIC, EGFR, TP53; selected by the authors on all data) + standard scaling + XGBoost",
                   "HistGradientBoosting fallback if xgboost is unavailable, flagged"],
    "P8_voting_FS_ensemble": ["feature vote over weight-of-evidence (information value), RFE(LR), RF importance and LASSO, kept if votes >= min_votes (documented 1), inside folds",
                              "soft voting of SVM + RF + AdaBoost with library defaults (documented best TCGA combination)"],
}
# Specification version per pipeline: part of each saved unit's fingerprint, so units of an earlier specification are never resumed.
SPEC_VERSION = {p: "fulltext" for p in ("P2_GAM", "P3_RFE_SMOTE_voting", "P5_LightGBM", "P6_oversampling_ensemble", "P7_XGBoost", "P8_voting_FS_ensemble")}
P7_FEATURES = ["IDH1", "AGE", "PIK3CA", "ATRX", "PTEN", "CIC", "EGFR", "TP53"]


def _gbdt(seed):
    if available(("xgboost",)):
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=seed, n_jobs=2, eval_metric="logloss"), "xgboost"
    return HistGradientBoostingClassifier(random_state=seed), "HistGB-fallback"


def _lgbm(seed):
    """P5's documented tuned LightGBM (full text)."""
    if available(("lightgbm",)):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=450, max_depth=5, learning_rate=0.028, subsample=0.46, colsample_bytree=0.26,
                              random_state=seed, n_jobs=2, verbose=-1), "lightgbm"
    return HistGradientBoostingClassifier(max_iter=450, max_depth=5, learning_rate=0.028, random_state=seed), "HistGB-fallback"


class RFEIntersect(SelectorMixin, BaseEstimator):
    """P3 selection: features chosen by both RFE(random forest) and RFE(elastic net) at n features (authors' code: n = 14)."""

    def __init__(self, n_features=14, seed=0):
        self.n_features, self.seed = n_features, seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        n = min(self.n_features, X.shape[1])
        a = RFE(RandomForestClassifier(200, random_state=self.seed, n_jobs=2), n_features_to_select=n).fit(X, y).support_
        b = RFE(ElasticNet(alpha=0.01, l1_ratio=0.9, max_iter=5000), n_features_to_select=n).fit(StandardScaler().fit_transform(X), y).support_
        self.support_ = a & b
        if not self.support_.any():
            self.support_ = a
        return self

    def _get_support_mask(self):
        return self.support_


def _information_value(x, y, bins=4):
    x = np.asarray(x, float)
    if len(np.unique(x)) > 2:
        x = np.digitize(x, np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])))
    iv, pos, neg = 0.0, max(y.sum(), 1), max((1 - y).sum(), 1)
    for v in np.unique(x):
        m = x == v
        p, q = (y[m].sum() + 0.5) / pos, ((1 - y[m]).sum() + 0.5) / neg
        iv += (p - q) * np.log(p / q)
    return iv


class FourWayVoteSelect(SelectorMixin, BaseEstimator):
    """P8 selection: one vote each from weight of evidence (IV > 0.02), RFE(LR) to half the features, RF importance above the mean and
    LASSO (L1-LR, CV) non-zero; keep features with >= min_votes votes (documented min_votes = 1)."""

    def __init__(self, min_votes=1, seed=0):
        self.min_votes, self.seed = min_votes, seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y).astype(int)
        Xs = StandardScaler().fit_transform(X)
        votes = np.zeros(X.shape[1])
        votes += np.array([_information_value(X[:, j], y) > 0.02 for j in range(X.shape[1])])
        votes += RFE(LogisticRegression(max_iter=3000), n_features_to_select=max(1, X.shape[1] // 2)).fit(Xs, y).support_
        imp = RandomForestClassifier(100, random_state=self.seed, n_jobs=2).fit(X, y).feature_importances_
        votes += imp > imp.mean()
        votes += np.abs(LogisticRegressionCV(Cs=10, penalty="l1", solver="liblinear", cv=5, max_iter=3000).fit(Xs, y).coef_[0]) > 1e-8
        self.votes_ = votes
        self.support_ = votes >= self.min_votes
        if not self.support_.any():
            self.support_[np.argmax(votes)] = True
        return self

    def _get_support_mask(self):
        return self.support_


def build(name: str, seed: int, cols: list[str]):
    """Return (estimator, notes) for the fair mode (sklearn/imblearn pipeline, all fitted steps inside the pipeline)."""
    head = [("select_cols", ColumnSelect(cols)), ("fill", FillNA0())]
    notes = list(ASSUMPTIONS.get(name, []))
    if name == "P1_stacking_GB_LR":
        return ImbPipeline(head + [("clf", rs_stacking(seed))]), notes
    if name == "P2_GAM":
        if available(("interpret",)):
            from interpret.glassbox import ExplainableBoostingClassifier
            clf = ExplainableBoostingClassifier(interactions=10, random_state=seed)
        else:
            clf, _ = HistGradientBoostingClassifier(random_state=seed), notes.append("interpret unavailable: HistGB fallback (NOT the documented GAM)")
        keep = [c for c in cols if c != "BCOR"]
        return ImbPipeline([("select_cols", ColumnSelect(keep)), ("fill", FillNA0()), ("clf", clf)]), notes
    if name == "P3_RFE_SMOTE_voting":
        g, tag = _gbdt(seed)
        notes.append(f"gbdt={tag}")
        vote = VotingClassifier([("knn", ImbPipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier())])), ("xgb", g),
                                 ("rf", RandomForestClassifier(300, random_state=seed, n_jobs=2))], voting="soft")
        return ImbPipeline(head + [("rfe", RFEIntersect(14, seed)), ("smote", SMOTE(random_state=seed)), ("clf", vote)]), notes
    if name == "P4_LASSO_XGBoost":
        g, tag = _gbdt(seed)
        notes.append(f"gbdt={tag}")
        sel = SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=3000))
        return ImbPipeline(head + [("sc", StandardScaler()), ("lasso", sel), ("clf", g)]), notes
    if name == "P5_LightGBM":
        g, tag = _lgbm(seed)
        notes.append(f"lgbm={tag}")
        return ImbPipeline(head + [("clf", g)]), notes
    if name == "P6_oversampling_ensemble":
        return ImbPipeline(head + [("sc", StandardScaler()), ("smote", SMOTE(random_state=seed)),
                                   ("clf", RandomForestClassifier(100, random_state=seed, n_jobs=2))]), notes
    if name == "P7_XGBoost":
        g, tag = _gbdt(seed)
        notes.append(f"gbdt={tag}")
        keep = [c for c in P7_FEATURES if c in cols]
        return ImbPipeline([("select_cols", ColumnSelect(keep)), ("fill", FillNA0()), ("sc", StandardScaler()), ("clf", g)]), notes
    if name == "P8_voting_FS_ensemble":
        vote = VotingClassifier([("svm", SVC(probability=True, random_state=seed)), ("rf", RandomForestClassifier(100, random_state=seed, n_jobs=2)),
                                 ("ada", AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=seed))], voting="soft")
        return ImbPipeline(head + [("sc", StandardScaler()), ("vote_select", FourWayVoteSelect(1, seed)), ("clf", vote)]), notes
    raise KeyError(name)


def grid_for(name: str, est) -> dict:
    """Fair-mode tuning grid for a published pipeline (equal-budget rule: <= 50 configurations, inner CV on training folds only).
    Parameter names follow the pipeline steps; boosting libraries share max_depth / learning_rate names (XGBoost, LightGBM, HistGB)."""
    steps = dict(est.steps)
    clf = steps.get("clf")
    if name == "P1_stacking_GB_LR":
        return {"clf__gb__learning_rate": [0.01, 0.1], "clf__gb__n_estimators": [100, 200], "clf__final_estimator__C": [0.1, 1, 10]}
    if name == "P2_GAM":
        if hasattr(clf, "interactions"):
            return {"clf__interactions": [0, 10], "clf__learning_rate": [0.01, 0.03]}
        return {"clf__max_leaf_nodes": [7, 15, 31], "clf__learning_rate": [0.03, 0.1]}
    if name == "P3_RFE_SMOTE_voting":
        return {"rfe__n_features": [11, 14, 17], "clf__rf__n_estimators": [200, 400]}
    if name == "P4_LASSO_XGBoost":
        return {"lasso__estimator__C": [0.1, 0.5, 1.0], "clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1]}
    if name in ("P5_LightGBM", "P7_XGBoost"):
        return {"clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1]}
    if name == "P6_oversampling_ensemble":
        return {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 10]}
    if name == "P8_voting_FS_ensemble":
        return {"vote_select__min_votes": [1, 2, 3]}
    raise KeyError(name)
