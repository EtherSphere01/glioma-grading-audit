"""Audit analyses (established methods only).

transport(): train on one cohort, test on another (no tuning on target); logistic recalibration on 20 % of target (labelled sensitivity analysis).
explanations(): seeded KernelSHAP / permutation importance for many near-equally accurate models; sign agreement, Kendall tau, IDH-stratified
                attributions, label-permutation sanity check (Adebayo et al. 2018 idea applied to tabular models). RID (Donnelly et al., NeurIPS 2023)
                is the established reference for importance over near-optimal models; run on Kaggle via treefarms if available.
site_confounding(): TCGA tissue-source-site x label structure, leave-site-out CV, batch-sensitive genes inside IDH strata (no causal claim).
survival_validity(): Harrell C of historical label, age and model scores (all / IDH-wt).
leakage_optimism(): leaky-by-design variants vs the leakage-safe pipeline (numbers never reported as performance).
split_lottery(): distribution of single-split accuracy across many random 80/20 splits.
robustness(): mutation-call noise and data-fraction learning curves."""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

from .config import GENES20
from .metrics import clf_metrics, harrell_c, bootstrap_ci
from .models import predict_score


# ---------------- transport ----------------
def recalibrate(p_cal, y_cal, p_apply):
    lp = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = LogisticRegression(C=1e6, max_iter=2000).fit(lp(np.asarray(p_cal)).reshape(-1, 1), y_cal)
    return m.predict_proba(lp(np.asarray(p_apply)).reshape(-1, 1))[:, 1]


def transport_metrics(y, p, seed=0, recal_frac=0.2) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    out = {f"raw_{k}": v for k, v in clf_metrics(y, p).items()}
    est, lo, hi = bootstrap_ci(y, p, roc_auc_score, seed=seed)
    out.update(raw_auc_ci=(lo, hi))
    i_cal, i_ev = train_test_split(np.arange(len(y)), test_size=1 - recal_frac, stratify=y, random_state=seed)
    pr = recalibrate(p[i_cal], y[i_cal], p[i_ev])
    out.update({f"recal_{k}": v for k, v in clf_metrics(y[i_ev], pr).items() if k in ("auc", "brier", "ece", "cal_slope", "cal_intercept", "acc")})
    out["recal_note"] = f"logistic recalibration fitted on {recal_frac:.0%} of target, evaluated on the remaining {1 - recal_frac:.0%}"
    return out


# ---------------- explanations ----------------
def kernel_shap(model, X_bg: pd.DataFrame, X_explain: pd.DataFrame, seed: int, n_bg: int = 15, nsamples: int = 200) -> np.ndarray:
    import shap
    np.random.seed(seed)
    cols = list(X_explain.columns)
    f = lambda Z: predict_score(model, pd.DataFrame(Z, columns=cols))
    bg = shap.kmeans(X_bg.fillna(0).values, n_bg)
    with contextlib.redirect_stderr(io.StringIO()):
        return np.asarray(shap.KernelExplainer(f, bg).shap_values(X_explain.fillna(0).values, nsamples=nsamples, silent=True))


def directions(sv: np.ndarray, X: pd.DataFrame, genes=GENES20) -> dict:
    out = {}
    for j, c in enumerate(X.columns):
        out[f"imp_{c}"] = float(np.mean(np.abs(sv[:, j])))
        if c in genes:
            m = X[c].fillna(0).values > 0.5
            out[f"dir_{c}"] = float(sv[m, j].mean() - sv[~m, j].mean()) if m.any() and (~m).any() else np.nan
    return out


def stability_summary(rows: pd.DataFrame, exclude_from_rank=("IDH1", "IDH2", "AGE"), min_coverage: float = 0.5) -> dict:
    """Missing directions (gene not mutated, or mutated in everyone, in the explained sample) are left out of the sign share;
    counting them as negative (as in the first version) inflated instability in GLASS. A gene is judged only if its direction is
    defined in >= min_coverage of the runs; otherwise it is listed under sign_too_little_data (D-H5-NAN)."""
    imp = rows[[c for c in rows if c.startswith("imp_")]]
    taus = [kendalltau(imp.iloc[i], imp.iloc[j])[0] for i in range(len(imp)) for j in range(i + 1, len(imp))]
    sub = imp[[c for c in imp if c[4:] not in exclude_from_rank]]
    taus2 = [kendalltau(sub.iloc[i], sub.iloc[j])[0] for i in range(len(sub)) for j in range(i + 1, len(sub))]
    d = rows[[c for c in rows if c.startswith("dir_")]]
    return dict(n_models=len(rows), n_model_types=int(rows["model"].nunique()) if "model" in rows else None, kendall_median=float(np.median(taus)) if taus else np.nan, kendall_min=float(np.min(taus)) if taus else np.nan,
                kendall_median_excl=float(np.median(taus2)) if taus2 else np.nan, kendall_min_excl=float(np.min(taus2)) if taus2 else np.nan,
                share_positive={c[4:]: float((d[c].dropna() > 0).mean()) for c in d if d[c].notna().any()},
                sign_unstable_genes=[c[4:] for c in d if d[c].notna().mean() >= min_coverage and 0.2 <= (d[c].dropna() > 0).mean() <= 0.8],
                sign_too_little_data=[c[4:] for c in d if 0 < d[c].notna().mean() < min_coverage],
                sign_unstable_by_model_type=_unstable_by_type(rows, d))


def _unstable_by_type(rows: pd.DataFrame, d: pd.DataFrame) -> list[str]:
    """Stricter reading of H5: average each model type over its seeds; a gene is unstable if model types disagree in sign."""
    if "model" not in rows:
        return []
    t = d.groupby(rows["model"]).mean()
    return [c[4:] for c in t if c[4:] not in ("IDH1", "IDH2") and t[c].notna().sum() >= 2 and 0 < (t[c].dropna() > 0).mean() < 1]


def permutation_dirs(model, X: pd.DataFrame, y, seed: int) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pi = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1).importances_mean
    out = {f"imp_{c}": float(v) for c, v in zip(X.columns, pi)}
    for g in GENES20:
        if g in X:
            a1, a0 = X.copy(), X.copy(); a1[g] = 1; a0[g] = 0
            out[f"dir_{g}"] = float(np.mean(predict_score(model, a1) - predict_score(model, a0)))
    return out


def label_permutation_sanity(make, X: pd.DataFrame, y, seed: int) -> dict:
    """Refit on permuted labels: a faithful explanation should lose its structure (importance near zero, AUC ~0.5)."""
    rs = np.random.RandomState(seed)
    yp = rs.permutation(np.asarray(y))
    Xtr, Xte, ytr, yte = train_test_split(X, yp, test_size=0.3, stratify=yp, random_state=seed)
    m = clone(make(seed)).fit(Xtr, ytr)
    r = permutation_dirs(m, Xte, yte, seed)
    return dict(auc_permuted=float(roc_auc_score(yte, predict_score(m, Xte))), max_abs_importance=float(max(abs(v) for k, v in r.items() if k.startswith("imp_"))))


# ---------------- site confounding ----------------
def site_confounding(tcga: pd.DataFrame, make, features, seed=0) -> dict:
    tab = tcga.groupby("site").y_hist.agg(["size", "mean"])
    mixed = tab[(tab["mean"] > 0) & (tab["mean"] < 1)]
    out = dict(n_sites=len(tab), sites_with_both_classes=len(mixed), patients_in_mixed_sites=int(mixed["size"].sum()),
               site_label_auc_insample=float(roc_auc_score(tcga.y_hist, tcga.site.map(tab["mean"]))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = cross_val_predict(make(seed), tcga[features], tcga.y_hist, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        pg = cross_val_predict(make(seed), tcga[features], tcga.y_hist, cv=GroupKFold(5), groups=tcga.site, method="predict_proba")[:, 1]
    out.update(auc_random_patient_cv=float(roc_auc_score(tcga.y_hist, pr)), auc_leave_site_out=float(roc_auc_score(tcga.y_hist, pg)))
    iw = tcga[(tcga.IDH1 + tcga.IDH2) == 0]
    out["idh_wt_gene_rates_by_label"] = {g: dict(GBM=float(iw.loc[iw.y_hist == 1, g].mean()), LGG=float(iw.loc[iw.y_hist == 0, g].mean())) for g in GENES20 if g not in ("IDH1", "IDH2")}
    out["note"] = "site and label are inseparable in TCGA; differences are shortcut potential, not evidence of a causal batch effect"
    return out


# ---------------- survival ----------------
def _c_boot(s: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Patient-level bootstrap 95 % CIs for the label and age C-index and their paired difference (label - age)."""
    rs = np.random.RandomState(seed)
    t, e, lab, age = (s[c].to_numpy() for c in ("OS_T", "OS_E", "y_hist", "AGE"))
    cl, ca = [], []
    for _ in range(n_boot):
        i = rs.randint(0, len(s), len(s))
        if e[i].sum() < 2:
            continue
        cl.append(harrell_c(t[i], e[i], lab[i])); ca.append(harrell_c(t[i], e[i], age[i]))
    cl, ca = np.asarray(cl), np.asarray(ca)
    q = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))
    (l_lo, l_hi), (a_lo, a_hi), (d_lo, d_hi) = q(cl), q(ca), q(cl - ca)
    return dict(C_label_lo=l_lo, C_label_hi=l_hi, C_age_lo=a_lo, C_age_hi=a_hi, C_label_minus_age_lo=d_lo, C_label_minus_age_hi=d_hi, n_boot=len(cl))


def survival_validity(df: pd.DataFrame, score_col: str | None = None, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Harrell C of the historical label and of age, overall and in IDH-wildtype, with bootstrap CIs, event counts and censoring.
    A C-index near 0.5 with a CI is reported as 'no additional association shown', never as 'no effect'."""
    rows = []
    d = df[df.OS_T.notna() & (df.OS_T > 0) & df.OS_E.notna()]
    for cohort, g in d.groupby("cohort"):
        for subset, s in [("all", g), ("IDH-wt", g[g.idh_cns5 == "wildtype"])]:
            if len(s) < 20 or s.OS_E.sum() < 5:
                continue
            r = dict(cohort=cohort, subset=subset, n=len(s), events=int(s.OS_E.sum()), censored_share=float(1 - s.OS_E.mean()),
                     median_followup=float(s.OS_T.median()), C_label=harrell_c(s.OS_T, s.OS_E, s.y_hist), C_age=harrell_c(s.OS_T, s.OS_E, s.AGE))
            if n_boot:
                r.update(_c_boot(s, n_boot, seed))
            if score_col and score_col in s:
                r["C_model"] = harrell_c(s.OS_T, s.OS_E, s[score_col])
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------- leakage optimism ----------------
def leakage_optimism(df: pd.DataFrame, features, seed=0, n_splits=5) -> pd.DataFrame:
    """Leaky-by-design (SMOTE / feature selection / scaling fitted on all data before CV; model chosen on test) vs leakage-safe."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    X, y = df[features].fillna(0).values, df.y_hist.values
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    rf = lambda: RandomForestClassifier(300, random_state=seed, n_jobs=2)
    rows = []

    def cvauc(Xu, yu, est):
        p = cross_val_predict(est, Xu, yu, cv=cv, method="predict_proba")[:, 1]
        return roc_auc_score(yu, p), accuracy_score(yu, p >= 0.5)
    safe = cvauc(X, y, ImbPipeline([("sm", SMOTE(random_state=seed)), ("clf", rf())]))
    Xs, ys = SMOTE(random_state=seed).fit_resample(X, y)
    leak = cvauc(Xs, ys, rf())
    rows.append(dict(practice="SMOTE before split", auc_safe=safe[0], auc_leaky=leak[0], acc_safe=safe[1], acc_leaky=leak[1]))
    safe = cvauc(X, y, ImbPipeline([("sel", SelectKBest(mutual_info_classif, k=8)), ("clf", rf())]))
    Xk = SelectKBest(mutual_info_classif, k=8).fit_transform(X, y)
    leak = cvauc(Xk, y, rf())
    rows.append(dict(practice="feature selection before split", auc_safe=safe[0], auc_leaky=leak[0], acc_safe=safe[1], acc_leaky=leak[1]))
    safe = cvauc(X, y, ImbPipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))]))
    leak = cvauc(StandardScaler().fit_transform(X), y, LogisticRegression(max_iter=3000))
    rows.append(dict(practice="scaling before split", auc_safe=safe[0], auc_leaky=leak[0], acc_safe=safe[1], acc_leaky=leak[1]))
    out = pd.DataFrame(rows)
    out["delta_auc"] = out.auc_leaky - out.auc_safe
    out["delta_acc"] = out.acc_leaky - out.acc_safe
    out["label"] = "LEAKY BY DESIGN - not a performance estimate"
    return out


# ---------------- split lottery ----------------
def split_lottery(df: pd.DataFrame, make, features, n=1000, seed=0, y="y_hist", reported_acc=None) -> dict:
    from .splits import random_splits
    accs, aucs = [], []
    for k, (tr, te) in enumerate(random_splits(df, y, n, seed)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make(k).fit(df.iloc[tr][features], df.iloc[tr][y])
        p = predict_score(m, df.iloc[te][features])
        accs.append(accuracy_score(df.iloc[te][y], p >= 0.5)); aucs.append(roc_auc_score(df.iloc[te][y], p))
    a = np.asarray(accs)
    out = dict(n=n, acc_mean=float(a.mean()), acc_sd=float(a.std()), acc_p2_5=float(np.percentile(a, 2.5)), acc_p97_5=float(np.percentile(a, 97.5)),
               acc_max=float(a.max()), auc_mean=float(np.mean(aucs)), accs=a.tolist())
    if reported_acc is not None:
        out["reported_acc"] = reported_acc
        out["reported_percentile"] = float((a < reported_acc).mean() * 100)
        out["share_at_or_above_reported"] = float((a >= reported_acc - 1e-9).mean())
    return out


# ---------------- robustness ----------------
def robustness(df: pd.DataFrame, make, features, seed=0, fn_rates=(0.05, 0.1, 0.2), fp_rates=(0.01, 0.05), fractions=(0.1, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    rs = np.random.RandomState(seed)
    tr, te = train_test_split(df, test_size=0.3, stratify=df.y_hist, random_state=seed)
    rows = []
    base = make(seed).fit(tr[features], tr.y_hist)
    for fn in (0,) + tuple(fn_rates):
        for fp in (0,) + tuple(fp_rates):
            X = te[features].copy()
            for g in [c for c in GENES20 if c in X]:
                v = X[g].fillna(0).values
                flip_off = (v == 1) & (rs.rand(len(v)) < fn)
                flip_on = (v == 0) & (rs.rand(len(v)) < fp)
                v = np.where(flip_off, 0, np.where(flip_on, 1, v)); X[g] = v
            rows.append(dict(kind="mutation-call noise", fn_rate=fn, fp_rate=fp, auc=roc_auc_score(te.y_hist, predict_score(base, X))))
    for f in fractions:
        sub = tr if f == 1.0 else train_test_split(tr, train_size=f, stratify=tr.y_hist, random_state=seed)[0]
        m = make(seed).fit(sub[features], sub.y_hist)
        rows.append(dict(kind="data fraction", fraction=f, n_train=len(sub), auc=roc_auc_score(te.y_hist, predict_score(m, te[features]))))
    return pd.DataFrame(rows)


# ---------------- RID-style importance distribution (Donnelly et al., NeurIPS 2023: "The Rashomon Importance Distribution") ----------------
def _silence_fd():
    """TreeFARMS prints from C++ to file descriptor 1; redirect it while fitting."""
    import os
    class _S:
        def __enter__(self):
            self.saved = os.dup(1); self.null = os.open(os.devnull, os.O_WRONLY); os.dup2(self.null, 1); return self
        def __exit__(self, *a):
            os.dup2(self.saved, 1); os.close(self.null); os.close(self.saved)
    return _S()


def binarise_for_trees(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """TreeFARMS needs binary inputs: genes/sex are already 0/1 (NaN -> 0); age -> AGE_ge40, AGE_ge60."""
    X = pd.DataFrame(index=df.index)
    for f in features:
        if f == "AGE":
            X["AGE_ge40"] = (df.AGE >= 40).astype(int); X["AGE_ge60"] = (df.AGE >= 60).astype(int)
        else:
            X[f] = df[f].fillna(0).astype(int)
    return X


def rid_importance(df: pd.DataFrame, features: list[str], n_boot: int = 20, seed: int = 0, max_trees: int = 200,
                   regularization: float = 0.02, rashomon_multiplier: float = 0.05, depth: int = 3) -> pd.DataFrame:
    """For each bootstrap sample: TreeFARMS Rashomon set of sparse trees (all trees within (1+multiplier) of the optimal objective);
    for every tree (up to max_trees, sampled), model reliance of each feature = 0-1 loss with the feature permuted minus original loss.
    Each bootstrap is weighted equally and trees equally within a bootstrap. Returns per-feature distribution summaries."""
    from treefarms import TREEFARMS
    rs = np.random.RandomState(seed)
    X = binarise_for_trees(df, features); y = df.y_hist.astype(int).reset_index(drop=True); X = X.reset_index(drop=True)
    rows = []
    for b in range(n_boot):
        idx = rs.randint(0, len(X), len(X))
        Xb, yb = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
        cfg = {"regularization": regularization, "rashomon_bound_multiplier": rashomon_multiplier, "depth_budget": depth, "verbose": False}
        with _silence_fd(), contextlib.redirect_stdout(io.StringIO()):
            m = TREEFARMS(cfg); m.fit(Xb, yb); n = m.get_tree_count()
        pick = rs.choice(n, size=min(n, max_trees), replace=False)
        w = 1.0 / len(pick)
        for t_i in pick:
            t = m[int(t_i)]
            base = float(np.mean(np.asarray(t.predict(Xb)) != yb.values))
            for j, f in enumerate(Xb.columns):
                Xp = Xb.copy(); Xp[f] = rs.permutation(Xp[f].values)
                mr = float(np.mean(np.asarray(t.predict(Xp)) != yb.values)) - base
                rows.append(dict(boot=b, tree=int(t_i), n_trees=n, weight=w, feature=f, model_reliance=mr))
    r = pd.DataFrame(rows)
    out = []
    for f, g in r.groupby("feature"):
        v, wt = g.model_reliance.values, g.weight.values / g.weight.values.sum()
        o = np.argsort(v); cdf = np.cumsum(wt[o])
        q = lambda a: float(v[o][np.searchsorted(cdf, a)])
        out.append(dict(feature=f, rid_mean=float(np.sum(v * wt)), rid_median=q(0.5), rid_p2_5=q(0.025), rid_p97_5=q(0.975),
                        prob_positive=float(np.sum(wt[v > 0])), n_boot=n_boot, median_rashomon_size=float(g.groupby("boot").n_trees.first().median())))
    return pd.DataFrame(out).sort_values("rid_mean", ascending=False).reset_index(drop=True)


# ---------------- feature-set ablation / incremental value (frozen splits, nested CV) ----------------
FEATURE_SETS = {
    "IDH_only": ["IDH1", "IDH2"], "age_only": ["AGE"], "age+IDH": ["AGE", "IDH1", "IDH2"], "age+IDH+sex": ["AGE", "SEX_M", "IDH1", "IDH2"],
    "all": None, "all_minus_IDH": "drop:IDH1,IDH2", "all_minus_age": "drop:AGE", "all_plus_Nmut": "add:NMUT", "all_plus_race": "add:RACE",
}


def feature_set(name: str, shared: list[str]) -> list[str]:
    v = FEATURE_SETS[name]
    if v is None:
        return list(shared)
    if isinstance(v, list):
        return v
    kind, cols = v.split(":")
    cols = cols.split(",")
    return [c for c in shared if c not in cols] if kind == "drop" else list(shared) + cols


# ---------------- measured efficiency ----------------
def measure_efficiency(make, X: pd.DataFrame, y, repeats: int = 3) -> dict:
    """Fit time on the full cohort and prediction latency per patient (median of `repeats`), model size (pickle bytes). Hardware recorded by the caller."""
    import pickle, time as _t
    fits, preds = [], []
    for r in range(repeats):
        m = make(r)
        t0 = _t.perf_counter(); m.fit(X, y); fits.append(_t.perf_counter() - t0)
        t0 = _t.perf_counter(); predict_score(m, X); preds.append((_t.perf_counter() - t0) / len(X))
    try:
        size = len(pickle.dumps(m))
    except Exception:  # noqa: BLE001
        size = np.nan
    return dict(fit_s_median=float(np.median(fits)), predict_ms_per_patient=float(np.median(preds) * 1000), model_bytes=size, n=len(X), repeats=repeats)
