"""A1 pipelines (preregistration addendum A1): the Q1-venue pipelines from the systematic review not already in P1-P8.

Specifications are frozen in plan_build/13_PRISMA/A1_SPECS.md (commit `FROZEN A1-specs`). Every stated step follows the paper; every
gap uses the value listed there. Fair mode only: all fitted steps (scaling, selection, tuning, early stopping, calibration) are
fitted inside the training data passed to fit(). Nothing here is a new method.

Every estimator exposes predict_proba (probability of GBM) so accuracy at 0.5 and AUC are computed the same way as for P1-P8."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import (RFE, GenericUnivariateSelect, SelectFdr, SelectFpr, SelectFwe, SelectKBest, SelectPercentile,
                                       SequentialFeatureSelector, chi2, f_classif, mutual_info_classif)
from sklearn.linear_model import ElasticNetCV, LassoCV, LogisticRegression, RidgeCV
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from .models import ColumnSelect, FillNA0

A1_SPEC = "ext-A1"
CLINICAL = ("AGE", "SEX_M", "RACE")

A1_PIPELINES = {
    "A1_S045_weighted_FS_SVM": dict(doi="10.3390/cancers15184628", read="full text", venue="Cancers (SJR Q1)", grade="R2",
                                    reported={"cv_acc": 0.87007, "cv_auc": 0.911}, split="5-fold CV"),
    "A1_S080_LR": dict(doi="10.1038/s41598-026-40555-x", read="full text", venue="Scientific Reports (SJR Q1)", grade="R2",
                       reported={"cv_mcc": 0.742, "cv_recall": 0.906, "cv_specificity": 0.844}, split="5-fold stratified CV"),
    "A1_S002_gated_fusion": dict(doi="10.1109/access.2026.3701753", read="full text", venue="IEEE Access (SJR Q1)", grade="R2",
                                 reported={"cv_acc": 0.864, "cv_auc": 0.919, "cv_f1": 0.843}, split="5-fold stratified CV"),
    "A1_S016_VQC": dict(doi="10.1038/s41598-025-97067-3", read="full text (main article; supplement not obtained)", venue="Scientific Reports (SJR Q1)",
                        grade="R2", reported={"test_acc": 0.74, "cv_acc": 0.83}, split="held-out test (size not stated); separate 5-fold CV"),
}

A1_ASSUMPTIONS = {
    "A1_S045_weighted_FS_SVM": ["LASSO = LassoCV(cv=10) on the 0/1 label; mRMR = MID criterion, age in quintiles for MI; SVC defaults (RBF, C=1)",
                                "weighting inside a 5-fold CV of the training data: +2 per LASSO pick, +1 per mRMR pick; minimum weight k chosen by inner CV accuracy, ties -> fewer features",
                                "probability = logistic(decision function): same ranking (AUC) and same 0.5 decisions as SVC.predict"],
    "A1_S080_LR": ["random-search space not stated: C in {0.01, 0.1, 1, 10, 100} (L2) by the common inner 4-fold CV; age z-scored, other attributes as coded"],
    "A1_S002_gated_fusion": ["first-layer widths 32 (clinical) and 64 (mutation), dropout 0.3, clinical 16-d mapped to 32-d before fusion, linear head",
                             "batch 32; Adam lr 1e-3, weight decay 1e-5; <= 100 epochs, early stopping patience 10 on an inner 80/20 split; lambda 0.01",
                             "temperature fitted on the inner validation split (does not change AUC or 0.5 decisions); prediction = mean of 20 MC-dropout passes"],
    "A1_S016_VQC": ["19-method ensemble feature selection inside training folds; per category top-10 by votes; final = in all three categories, top 5 by total votes",
                    "wrapper methods use logistic regression (estimator not stated); exhaustive search approximated by sequential floating selection (mlxtend)",
                    "feature map Rx(x_i) + linear CX chain (1 rep); ansatz TwoLocal(ry, rz; cy; full; reps 3) = 40 parameters; class 1 = P(qubit 0 = 1)",
                    "AQGD at Qiskit defaults (eta 1.0, momentum 0.25), 100 iterations, mean cross-entropy, exact statevector simulation (torch)"],
}


def _cols_for(cols: list[str]) -> list[str]:
    return list(cols)


class ProbaFromDecision(BaseEstimator, ClassifierMixin):
    """Wraps a fitted-on-demand classifier with a decision function; probability = logistic(decision)."""

    def _proba(self, d):
        p = 1 / (1 + np.exp(-np.asarray(d, float)))
        return np.c_[1 - p, p]


# ---------------- A1_S045: rank-weighted LASSO + mRMR selection, SVM ----------------
def _mrmr(X: np.ndarray, y: np.ndarray, k: int, discrete: np.ndarray) -> list[int]:
    """MID mRMR: greedily add argmax MI(f; y) - mean_s MI(f; s). Continuous columns are discretised into quintiles."""
    Xd = X.copy()
    for j in np.where(~discrete)[0]:
        q = np.unique(np.quantile(X[:, j], [0.2, 0.4, 0.6, 0.8]))
        Xd[:, j] = np.digitize(X[:, j], q)
    rel = np.array([mutual_info_score(Xd[:, j], y) for j in range(X.shape[1])])
    chosen = [int(np.argmax(rel))]
    while len(chosen) < min(k, X.shape[1]):
        best, best_s = None, -np.inf
        for j in range(X.shape[1]):
            if j in chosen:
                continue
            red = np.mean([mutual_info_score(Xd[:, j], Xd[:, s]) for s in chosen])
            if rel[j] - red > best_s:
                best, best_s = j, rel[j] - red
        chosen.append(best)
    return chosen


class WeightedFSSVM(ProbaFromDecision):
    def __init__(self, cols=None, inner_folds=5, mrmr_k=5, seed=0, ablate=None):
        self.cols, self.inner_folds, self.mrmr_k, self.seed, self.ablate = cols, inner_folds, mrmr_k, seed, ablate

    def _prep(self, X):
        X = X[list(self.cols)].fillna(0).to_numpy(float).copy()
        if self.age_idx_ is not None:
            X[:, self.age_idx_] = (X[:, self.age_idx_] - self.age_mu_) / self.age_sd_
        return X

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.cols = list(self.cols or X.columns)
        self.age_idx_ = self.cols.index("AGE") if "AGE" in self.cols else None
        if self.age_idx_ is not None:
            a = X["AGE"].fillna(0).to_numpy(float)
            self.age_mu_, self.age_sd_ = a.mean(), a.std() + 1e-12
        Z = self._prep(X)
        self.classes_ = np.array([0, 1])
        if self.ablate == "no_fs":                                # ablation: all features, same SVM
            self.weights_, self.min_weight_, self.inner_acc_ = np.zeros(Z.shape[1]), 0, np.nan
            self.support_ = np.arange(Z.shape[1]); self.selected_ = list(self.cols)
            self.svm_ = SVC().fit(Z, y)
            return self
        discrete = np.array([len(np.unique(Z[:, j])) <= 4 for j in range(Z.shape[1])])
        w = np.zeros(Z.shape[1])
        for tr, _ in StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed).split(Z, y):
            las = LassoCV(cv=10, random_state=self.seed, max_iter=20000).fit(Z[tr], y[tr])
            w[np.abs(las.coef_) > 1e-10] += 2
            w[_mrmr(Z[tr], y[tr], self.mrmr_k, discrete)] += 1
        self.weights_ = w
        cv = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed)
        best = None
        for k in range(int(w.max()), 0, -1):                       # high k first: on ties the smaller feature set is kept
            sel = np.where(w >= k)[0]
            if len(sel) == 0:
                continue
            acc = cross_val_score(SVC(), Z[:, sel], y, cv=cv, scoring="accuracy").mean()
            if best is None or acc > best[0] + 1e-12:
                best = (acc, k, sel)
        if best is None:                                          # no feature was ever picked: fall back to all features
            best = (np.nan, 0, np.arange(Z.shape[1]))
        self.inner_acc_, self.min_weight_, self.support_ = best
        self.selected_ = [self.cols[j] for j in self.support_]
        self.svm_ = (Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=3000))]) if self.ablate == "lr_final" else SVC()).fit(Z[:, self.support_], y)
        return self

    def decision_function(self, X):
        return self.svm_.decision_function(self._prep(X)[:, self.support_])   # LR pipeline: logit, so logistic() = its probability

    def predict_proba(self, X):
        return self._proba(self.decision_function(X))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


# ---------------- A1_S080: logistic regression ----------------
def _s080(seed, cols):
    age = [c for c in cols if c == "AGE"]
    pre = ColumnTransformer([("age", StandardScaler(), age)], remainder="passthrough") if age else "passthrough"
    return Pipeline([("select_cols", ColumnSelect(cols)), ("fill", FillNA0()), ("pre", pre),
                     ("clf", LogisticRegression(max_iter=3000, random_state=seed))])


# ---------------- A1_S002: dynamic gated fusion network ----------------
class GatedFusionNet(BaseEstimator, ClassifierMixin):
    def __init__(self, cols=None, n_genes=10, seed=0, epochs=100, patience=10, lam=0.01, lr=1e-3, weight_decay=1e-5, batch=32,
                 dropout=0.3, mc_passes=20, ablate=None):
        self.ablate = ablate
        self.cols, self.n_genes, self.seed, self.epochs, self.patience, self.lam = cols, n_genes, seed, epochs, patience, lam
        self.lr, self.weight_decay, self.batch, self.dropout, self.mc_passes = lr, weight_decay, batch, dropout, mc_passes

    def _clinical(self, X):
        parts = []
        if "AGE" in self.cols:
            parts.append(((X["AGE"].fillna(0).to_numpy(float) - self.age_mu_) / self.age_sd_)[:, None])
        if "SEX_M" in self.cols:
            parts.append(X["SEX_M"].fillna(0).to_numpy(float)[:, None])
        if "RACE" in self.cols:
            r = X["RACE"].fillna(-1).to_numpy(float)
            parts.append(np.stack([(r == v).astype(float) for v in self.race_levels_], 1))
        return np.concatenate(parts, 1).astype(np.float32)

    def _genes(self, X):
        return X[self.genes_].fillna(0).to_numpy(np.float32)

    def _net(self, n_c, n_m):
        import torch
        from torch import nn

        class DGFN(nn.Module):
            def __init__(s, p):
                super().__init__()
                s.c = nn.Sequential(nn.Linear(n_c, 32), nn.ReLU(), nn.Linear(32, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(p))
                s.m = nn.Sequential(nn.Linear(n_m, 64), nn.ReLU(), nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(p))
                s.c_up = nn.Linear(16, 32)
                s.gate = nn.Linear(16 + 32, 1)
                s.head = nn.Linear(32, 1)

            def forward(s, xc, xm):
                c, m = s.c(xc), s.m(xm)
                g = torch.sigmoid(s.gate(torch.cat([c, m], 1)))
                f = g * s.c_up(c) + (1 - g) * m
                return s.head(f).squeeze(1), g

        return DGFN(self.dropout)

    def fit(self, X, y):
        import torch
        y = np.asarray(y).astype(np.float32)
        self.cols = list(self.cols or X.columns)
        genes = [c for c in self.cols if c not in CLINICAL]
        if "AGE" in self.cols:
            a = X["AGE"].fillna(0).to_numpy(float)
            self.age_mu_, self.age_sd_ = a.mean(), a.std() + 1e-12
        if "RACE" in self.cols:
            self.race_levels_ = sorted(X["RACE"].fillna(-1).unique().tolist())
        G = X[genes].fillna(0).to_numpy(float)
        mi = mutual_info_classif(G, y.astype(int), discrete_features=True, n_neighbors=3, random_state=self.seed)
        self.genes_ = [genes[j] for j in np.argsort(-mi, kind="stable")[: self.n_genes]]
        if self.ablate == "no_fs":                                # ablation: all genes into the mutation stream
            self.genes_ = list(genes)
        Xc, Xm = self._clinical(X), self._genes(X)
        self.classes_ = np.array([0, 1])
        if self.ablate == "lr_final":                             # ablation: logistic regression on the pipeline's own inputs
            self.lr_ = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=3000))]).fit(np.c_[Xc, Xm], y.astype(int))
            return self
        rs = np.random.RandomState(self.seed)
        idx = rs.permutation(len(y))
        n_val = max(1, int(round(0.2 * len(y))))
        va, tr = idx[:n_val], idx[n_val:]
        torch.manual_seed(self.seed)
        net = self._net(Xc.shape[1], Xm.shape[1])
        pos = y[tr].sum()
        pw = torch.tensor((len(tr) - pos) / max(pos, 1.0))
        bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        tc, tm, ty = (torch.tensor(a[tr]) for a in (Xc, Xm, y))
        vc, vm, vy = (torch.tensor(a[va]) for a in (Xc, Xm, y))
        best, best_state, wait = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(tr), generator=g)
            for b in range(0, len(tr), self.batch):
                i = perm[b:b + self.batch]
                if len(i) < 2:                                     # BatchNorm needs >= 2 samples
                    continue
                logit, gate = net(tc[i], tm[i])
                loss = bce(logit, ty[i]) + self.lam * gate.abs().mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                vl = (bce(net(vc, vm)[0], vy)).item()
            if vl < best - 1e-6:
                best, wait = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net_ = net
        # temperature scaling on the validation split (monotone: AUC and 0.5 decisions unchanged)
        with torch.no_grad():
            vlog = self._mc_logits(vc, vm)
        T = torch.ones(1, requires_grad=True)
        o = torch.optim.LBFGS([T], lr=0.1, max_iter=50)
        lab = torch.tensor(y[va])

        def closure():
            o.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(vlog / T.clamp(min=0.05), lab)
            l.backward()
            return l
        o.step(closure)
        self.temperature_ = float(T.clamp(min=0.05).item())
        self.classes_ = np.array([0, 1])
        return self

    def _mc_logits(self, xc, xm):
        import torch
        self.net_.eval()
        for mod in self.net_.modules():                            # MC dropout: dropout active, batch norm in eval mode
            if isinstance(mod, torch.nn.Dropout):
                mod.train()
        torch.manual_seed(self.seed + 1)
        with torch.no_grad():
            p = torch.stack([torch.sigmoid(self.net_(xc, xm)[0]) for _ in range(self.mc_passes)]).mean(0)
        p = p.clamp(1e-6, 1 - 1e-6)
        return torch.log(p / (1 - p))

    def predict_proba(self, X):
        import torch
        if self.ablate == "lr_final":
            return self.lr_.predict_proba(np.c_[self._clinical(X), self._genes(X)])
        lg = self._mc_logits(torch.tensor(self._clinical(X)), torch.tensor(self._genes(X)))
        p = torch.sigmoid(lg / self.temperature_).numpy().astype(float)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------- A1_S016: ensemble feature selection + simulated VQC ----------------
def _ensemble_select(X: np.ndarray, y: np.ndarray, names: list[str], seed: int, top=10, final=5) -> list[str]:
    """19 methods (13 filter, 3 wrapper, 3 embedded), each top-10; per category top-10 by votes; final = in all three category
    sets, top `final` by total votes (A1_SPECS gap list)."""
    from mlxtend.feature_selection import SequentialFeatureSelector as MSFS
    n = X.shape[1]
    k = min(top, n)
    Xmm = MinMaxScaler().fit_transform(X)
    Xs = StandardScaler().fit_transform(X)

    def topk(scores):
        s = np.nan_to_num(np.asarray(scores, float), nan=-np.inf)
        return set(np.argsort(-s, kind="stable")[:k].tolist())

    def from_selector(sel, Xu):
        sel.fit(Xu, y)
        sc = getattr(sel, "scores_", None)
        mask = sel.get_support()
        if sc is not None:                                       # rank the selected ones by score, fill with the next best
            s = np.where(mask, np.nan_to_num(sc, nan=0) + 1e6, np.nan_to_num(sc, nan=0))
            return topk(s)
        return set(np.where(mask)[0][:k].tolist())

    lr = LogisticRegression(max_iter=3000)
    mi = mutual_info_classif(X, y, random_state=seed)
    filt = [
        topk(mi),                                                                        # information gain
        from_selector(GenericUnivariateSelect(f_classif, mode="k_best", param=k), X),
        from_selector(SelectPercentile(f_classif, percentile=100 * k / n), X),
        from_selector(SelectFdr(f_classif, alpha=0.05), X),
        from_selector(SelectFpr(f_classif, alpha=0.05), X),
        from_selector(SelectFwe(f_classif, alpha=0.05), X),
        topk(f_classif(X, y)[0]),                                                        # F-score
        set(np.where(RFE(lr, n_features_to_select=k).fit(Xs, y).support_)[0].tolist()),  # RFE
        from_selector(SelectKBest(chi2, k=k), Xmm),                                      # chi-squared
        from_selector(SelectKBest(lambda a, b: mutual_info_classif(a, b, random_state=seed), k=k), X),
        topk(__import__("sklearn.ensemble", fromlist=["ExtraTreesClassifier"]).ExtraTreesClassifier(200, random_state=seed, n_jobs=2).fit(X, y).feature_importances_),
        topk(f_classif(X, y)[0]),                                                        # ANOVA
        topk(np.abs([np.corrcoef(X[:, j], y)[0, 1] if X[:, j].std() > 0 else 0 for j in range(n)])),  # Pearson
    ]
    wrap = [
        set(SequentialFeatureSelector(lr, n_features_to_select=k, direction="forward", cv=3).fit(Xs, y).get_support(indices=True).tolist()),
        set(MSFS(lr, k_features=k, forward=True, floating=True, cv=3, n_jobs=1).fit(Xs, y).k_feature_idx_),
        set(SequentialFeatureSelector(lr, n_features_to_select=k, direction="backward", cv=3).fit(Xs, y).get_support(indices=True).tolist()),
    ]
    emb = [
        topk(np.abs(LassoCV(cv=5, random_state=seed, max_iter=20000).fit(Xs, y).coef_)),
        topk(np.abs(RidgeCV().fit(Xs, y).coef_)),
        topk(np.abs(ElasticNetCV(cv=5, random_state=seed, max_iter=20000).fit(Xs, y).coef_)),
    ]
    votes = np.zeros(n)
    cat_sets = []
    for cat in (filt, wrap, emb):
        v = np.zeros(n)
        for s in cat:
            v[list(s)] += 1
        votes += v
        cat_sets.append(topk(v + 1e-3 * votes))                   # top-10 by votes within the category
    inter = set.intersection(*cat_sets)
    pool = sorted(inter, key=lambda j: (-votes[j], j))
    if len(pool) < final:                                         # too few in all three: fill by total votes (logged)
        pool += [j for j in np.argsort(-votes, kind="stable") if j not in pool]
    return [names[j] for j in pool[:final]]


def _qiskit_gate_list(n_qubits=5):
    """Feature map (Rx(x_i), then a linear CX chain) + TwoLocal(ry, rz; cy; full; reps=3), decomposed by Qiskit into
    (name, qubits, ('x', i) | ('w', i) | None). Building it from Qiskit guarantees the same layout and parameter order."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import TwoLocal
    x = ParameterVector("x", n_qubits)
    fm = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        fm.rx(x[i], i)
    for i in range(n_qubits - 1):
        fm.cx(i, i + 1)
    an = TwoLocal(n_qubits, ["ry", "rz"], "cy", entanglement="full", reps=3).decompose()
    w = list(an.parameters)                                      # Qiskit's parameter order
    gates = []
    for circ, kind in ((fm, "x"), (an, "w")):
        for ins in circ.data:
            q = [circ.find_bit(b).index for b in ins.qubits]
            p = None
            if ins.operation.params:
                par = ins.operation.params[0]
                p = ("x", x.params.index(par)) if kind == "x" else ("w", w.index(par))
            gates.append((ins.operation.name, tuple(q), p))
    return gates, len(w)


class _StatevectorVQC:
    """Batched exact statevector simulation in torch. Qiskit ordering: basis index bit q = qubit q."""

    def __init__(self, gates, n_qubits):
        import torch
        self.gates, self.n, self.torch = gates, n_qubits, torch

    def _apply1(self, psi, U, q):
        """U: (B, 2, 2) per-sample or (2, 2) shared."""
        t = self.torch
        B = psi.shape[0]
        ax = self.n - q                                            # tensor axis of qubit q (axis 1 = most significant bit)
        x = t.movedim(psi.reshape(B, *([2] * self.n)), ax, -1)
        shp = x.shape
        x = x.reshape(B, -1, 2)
        x = t.einsum("brj,bij->bri", x, U) if U.dim() == 3 else t.einsum("brj,ij->bri", x, U)
        return t.movedim(x.reshape(shp), -1, ax).reshape(B, -1)

    def _apply_ctrl(self, psi, U, c, tq):
        t = self.torch
        B = psi.shape[0]
        ac, at = self.n - c, self.n - tq
        x = t.movedim(psi.reshape(B, *([2] * self.n)), (ac, at), (-2, -1))
        shp = x.shape
        x = x.reshape(B, -1, 2, 2)
        one = t.einsum("brj,ij->bri", x[:, :, 1, :], U)
        x = t.stack([x[:, :, 0, :], one], 2)
        return t.movedim(x.reshape(shp), (-2, -1), (ac, at)).reshape(B, -1)

    def prob_q0(self, X, w):
        t = self.torch
        B = X.shape[0]
        psi = t.zeros(B, 2 ** self.n, dtype=t.complex128)
        psi[:, 0] = 1
        X = X.to(t.float64)
        I = t.tensor(1j, dtype=t.complex128)
        for name, q, p in self.gates:
            if name in ("rx", "ry", "rz"):
                th = X[:, p[1]] if p[0] == "x" else w[p[1]].expand(B)
                c, s = t.cos(th / 2).to(t.complex128), t.sin(th / 2).to(t.complex128)
                if name == "rx":
                    U = t.stack([t.stack([c, -I * s], -1), t.stack([-I * s, c], -1)], -2)
                elif name == "ry":
                    U = t.stack([t.stack([c, -s], -1), t.stack([s, c], -1)], -2)
                else:
                    e = t.exp(-I * th.to(t.complex128) / 2)
                    z = t.zeros_like(e)
                    U = t.stack([t.stack([e, z], -1), t.stack([z, e.conj()], -1)], -2)
                psi = self._apply1(psi, U, q[0])
            elif name in ("cx", "cy", "cz"):
                M = {"cx": [[0, 1], [1, 0]], "cy": [[0, -1j], [1j, 0]], "cz": [[1, 0], [0, -1]]}[name]
                psi = self._apply_ctrl(psi, t.tensor(M, dtype=t.complex128), q[0], q[1])
            else:
                raise ValueError(f"unsupported gate {name}")
        prob = (psi.abs() ** 2)
        idx = t.arange(2 ** self.n)
        return prob[:, (idx % 2) == 1].sum(1)                     # Qiskit VQC 'parity' = integer mod 2 = qubit 0


class EnsembleFSVQC(BaseEstimator, ClassifierMixin):
    def __init__(self, cols=None, seed=0, maxiter=100, eta=1.0, momentum=0.25, n_features=5, ablate=None):
        self.ablate = ablate
        self.cols, self.seed, self.maxiter, self.eta, self.momentum, self.n_features = cols, seed, maxiter, eta, momentum, n_features

    def fit(self, X, y):
        import torch
        y = np.asarray(y).astype(int)
        self.cols = list(self.cols or X.columns)
        Xa = X[self.cols].fillna(0).to_numpy(float)
        self.features_ = _ensemble_select(Xa, y, self.cols, self.seed, final=self.n_features)
        self.scaler_ = MinMaxScaler().fit(X[self.features_].fillna(0).to_numpy(float))
        Z = torch.tensor(self.scaler_.transform(X[self.features_].fillna(0).to_numpy(float)))
        self.classes_ = np.array([0, 1])
        if self.ablate == "lr_final":                             # ablation: logistic regression on the selected, scaled features
            self.lr_ = LogisticRegression(max_iter=3000).fit(Z.numpy(), y)
            return self
        gates, n_w = _qiskit_gate_list(self.n_features)
        self.sim_ = _StatevectorVQC(gates, self.n_features)
        rs = np.random.RandomState(self.seed)
        w = torch.tensor(rs.uniform(0, 2 * np.pi, n_w), dtype=torch.float64, requires_grad=True)
        yt = torch.tensor(y, dtype=torch.float64)
        m = torch.zeros(n_w, dtype=torch.float64)
        self.loss_ = []
        for _ in range(self.maxiter):
            p = self.sim_.prob_q0(Z, w).clamp(1e-10, 1 - 1e-10)
            loss = -(yt * torch.log(p) + (1 - yt) * torch.log(1 - p)).mean()
            g, = torch.autograd.grad(loss, w)
            with torch.no_grad():
                m = (1 - self.momentum) * g + self.momentum * m       # AQGD update (qiskit-algorithms 0.4.0)
                w -= self.eta * m
            self.loss_.append(float(loss.detach()))
        self.w_ = w.detach()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        import torch
        if self.ablate == "lr_final":
            return self.lr_.predict_proba(self.scaler_.transform(X[self.features_].fillna(0).to_numpy(float)))
        Z = torch.tensor(self.scaler_.transform(X[self.features_].fillna(0).to_numpy(float)))
        with torch.no_grad():
            p = self.sim_.prob_q0(Z, self.w_).numpy().astype(float)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------- registry ----------------
def build_a1(name: str, seed: int, cols: list[str]):
    notes = list(A1_ASSUMPTIONS.get(name, []))
    cols = _cols_for(cols)
    if name == "A1_S045_weighted_FS_SVM":
        return WeightedFSSVM(cols=cols, seed=seed), notes
    if name == "A1_S080_LR":
        return _s080(seed, cols), notes
    if name == "A1_S002_gated_fusion":
        return GatedFusionNet(cols=cols, seed=seed), notes
    if name == "A1_S016_VQC":
        return EnsembleFSVQC(cols=cols, seed=seed), notes
    raise KeyError(name)


def grid_a1(name: str) -> dict:
    """Only S080 states a tuning procedure (random search, space not stated -> the common C grid). The others state fixed settings."""
    return {"clf__C": [0.01, 0.1, 1, 10, 100]} if name == "A1_S080_LR" else {}


def a1_features(cohort: str, shared: list[str]) -> list[str]:
    """The papers used the TCGA table with race; race exists only in TCGA."""
    return list(shared) + (["RACE"] if cohort == "TCGA" else [])
