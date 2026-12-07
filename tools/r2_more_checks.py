"""Post hoc analyses for the second review that run locally from the frozen data and saved predictions (comments 10, 15, 20, 22, 23).

  leakage   (comment 23) oversampling variants for binary predictors: SMOTE (as before), SMOTE-NC (age continuous, sex and the 20 gene
            flags categorical) and SMOTEN (every feature categorical; age in quintiles for this arm only, in both the safe and the leaky
            fit). Each scored on real held-out patients and on the resampled set, as in tools/h3_sensitivity.py; fold-averaged AUC
            (the paper's primary estimator), 5-fold CV, 10 seeds, LR / RF / HistGB, three cohorts. Pre-split feature selection
            (mutual information) with k = 2, 4 and 8. Null-signal arms in TCGA: (i) labels permuted (no signal at all), (ii) age, IDH1 and
            IDH2 removed (weak signal), to show whether the design detects pure leakage.
  attrboot  (comment 10) collinearity benchmark for the attribution result: on the five 75/25 attribution splits, 200 bootstrap
            resamples of each training set, unpenalised logistic regression on all predictors (age standardised); share of positive
            gene coefficients, overall and within IDH-mutant and IDH-wildtype tumours (separate fits). A gene is unstable when the
            share is between 0.2 and 0.8 (the rule used for the model families).
  maxt      (comment 15) simultaneous inference over the 12 audited pipelines: matrix of per-fold AUC differences (pipeline minus
            LR(age + IDH)), whole fold rows sign-flipped jointly 10,000 times, Nadeau-Bengio corrected t per pipeline, 95% quantile of
            max |t| of the ordinary t statistics, applied to the corrected SE -> simultaneous 95% intervals and family-wise adjusted
            P values that respect the correlation between pipelines.
  h6        (comment 22) paired intervals for the transport hypothesis: per transfer, AUC(LR, 17 common genes + age + sex) minus
            AUC(LR age + IDH), 2,000 bootstrap resamples of the target patients (same resample for both models).
  surv      (comment 20) age-adjusted survival contrasts within CNS5 grade 4: jackknife pseudo-observations of 5-year RMST regressed on
            the historical label + natural spline of age (GEE, independence, robust SE); Cox models with a spline for age and Cox
            models stratified by age quartile.
Output: results/full/R2/leak_variants_runs.csv, leak_variants_summary.csv, attr_boot_lr.csv, attr_boot_lr_summary.json, maxt.csv,
        h6_paired.csv, surv_age_adjusted.csv
Usage: python tools/r2_more_checks.py [leakage|attrboot|maxt|h6|surv|all] [--seeds 10] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from gaudit import config  # noqa: E402

OUT = ROOT / "results" / "full" / "R2"
DATA = ROOT / "data" / "processed" / "full"
FEATS = list(config.SHARED_FEATURES)


def adj() -> pd.DataFrame:
    return pd.read_csv(DATA / "adjudication.csv", dtype={"site": str})


# ------------------------------------------------------------------ leakage variants
def leakage(seeds: int, smoke: bool) -> None:
    import h3_sensitivity as H
    from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    H.FOLD_MEAN = True
    cat_idx = [j for j, c in enumerate(FEATS) if c != "AGE"]
    samplers = {"SMOTE": lambda s: SMOTE(random_state=s), "SMOTE-NC": lambda s: SMOTENC(categorical_features=cat_idx, random_state=s),
                "SMOTEN": lambda s: SMOTEN(random_state=s)}

    def design(g, arm):
        X = g[FEATS].fillna(0).to_numpy(float)
        y = g.y_hist.to_numpy(int)
        if arm == "permuted":
            y = np.random.RandomState(12345).permutation(y)
        if arm == "no_age_idh":
            keep = [j for j, c in enumerate(FEATS) if c not in ("AGE", "IDH1", "IDH2")]
            X = X[:, keep]
        return X, y

    def smote_arms(X, y, model, seed, name):
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
        if name == "SMOTEN":
            j = FEATS.index("AGE") if X.shape[1] == len(FEATS) else None
            if j is not None:
                X = X.copy()
                X[:, j] = np.digitize(X[:, j], np.quantile(X[:, j], [0.2, 0.4, 0.6, 0.8]))
            X = X.astype(int)
        if name == "SMOTE-NC" and X.shape[1] != len(FEATS):
            return []          # no continuous feature left: SMOTE-NC undefined
        mk = lambda: H.MODELS[model](seed)  # noqa: E731
        safe = H.oof(lambda: ImbPipeline([("sm", samplers[name](seed)), ("clf", H.MODELS[model](seed))]), X, y, folds)
        Xs, ys = samplers[name](seed).fit_resample(X, y)
        assert np.array_equal(Xs[:len(X)], X) and np.array_equal(ys[:len(X)], y), "oversampler output order changed"
        leak = H.oof(mk, X, y, folds, Xs[len(X):], ys[len(X):])
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        rs = float(np.mean([roc_auc_score(ys[te], mk().fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]) for tr, te in cv.split(Xs, ys)]))
        return [dict(practice=f"{name} real", auc_safe=safe, auc_leaky=leak), dict(practice=f"{name} resampled", auc_safe=safe, auc_leaky=rs)]

    def fs_arms(X, y, model, seed):
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
        out = []
        for k in (2, 4, 8):
            sel = lambda: SelectKBest(lambda a, b: mutual_info_classif(a, b, random_state=seed), k=k)  # noqa: E731
            safe = H.oof(lambda: Pipeline([("sel", sel()), ("clf", H.MODELS[model](seed))]), X, y, folds)
            leak = H.oof(lambda: H.MODELS[model](seed), sel().fit_transform(X, y), y, folds)
            out.append(dict(practice=f"selection k={k}", auc_safe=safe, auc_leaky=leak))
        return out

    A = adj()
    cohorts = ["TCGA"] if smoke else ["TCGA", "MSK", "GLASS"]
    models = ["LR"] if smoke else ["LR", "RF", "HistGB"]
    rows, t0 = [], time.time()
    for c in cohorts:
        g = A[A.cohort == c]
        for arm in (("real",) if c != "TCGA" else ("real", "permuted", "no_age_idh")):
            X, y = design(g, arm)
            for m in models:
                for s in range(2 if smoke else seeds):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rr = []
                        for name in samplers:
                            rr += smote_arms(X, y, m, s, name)
                        rr += fs_arms(X, y, m, s)
                    for r in rr:
                        rows.append(dict(cohort=c, signal=arm, model=m, seed=s, n=len(y), delta_auc=r["auc_leaky"] - r["auc_safe"], **r))
                print(f"leakage {c} {arm} {m}: {time.time() - t0:.0f} s", flush=True)
    R = pd.DataFrame(rows)
    out = OUT if not smoke else ROOT / "results" / "smoke" / "R2"
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "leak_variants_runs.csv", index=False)
    from scipy.stats import t as tdist
    S = []
    for k, d in R.groupby(["cohort", "signal", "practice", "model"]):
        v = d.delta_auc.to_numpy()
        h = tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        S.append(dict(zip(["cohort", "signal", "practice", "model"], k), n_seeds=len(v), auc_safe=d.auc_safe.mean(), delta_mean=v.mean(),
                      ci95_lo=v.mean() - h, ci95_hi=v.mean() + h, seeds_above_0_01=int((v > 0.01).sum())))
    S = pd.DataFrame(S)
    S.to_csv(out / "leak_variants_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(4).to_string(index=False))


# ------------------------------------------------------------------ bootstrap logistic regression attribution benchmark
def attrboot(n_boot: int = 200) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    A = adj()
    dec = json.loads((ROOT / "results" / "full" / "R1" / "attr_decomposition_summary.json").read_text())
    rows = []
    for c in ("TCGA", "MSK", "GLASS"):
        df = A[A.cohort == c].reset_index(drop=True)
        mut = {g: int((df[g] == 1).sum()) for g in config.GENES20}
        for s in range(5):
            tr, _ = train_test_split(df, test_size=0.25, stratify=df.y_hist, random_state=s)
            rng = np.random.default_rng(1000 + s)
            for b in range(n_boot):
                bt = tr.iloc[rng.integers(0, len(tr), len(tr))]
                for stratum, sub in (("all", bt), ("IDH-mutant", bt[bt.idh_cns5 == "mutant"]), ("IDH-wildtype", bt[bt.idh_cns5 == "wildtype"])):
                    if sub.y_hist.nunique() < 2:
                        continue
                    cols = [f for f in FEATS if not (stratum != "all" and f in ("IDH1", "IDH2"))]
                    X = sub[cols].fillna(0).copy()
                    X["AGE"] = (X.AGE - X.AGE.mean()) / X.AGE.std()
                    var = X.std() > 0
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = LogisticRegression(penalty=None, max_iter=5000).fit(X.loc[:, var], sub.y_hist)
                    coef = dict(zip(X.columns[var], m.coef_[0]))
                    for g in config.GENES20:
                        if g in cols:
                            rows.append(dict(cohort=c, stratum=stratum, split=s, boot=b, gene=g, n_mutated=mut[g],
                                             coef=coef.get(g, np.nan)))
        print("attrboot", c, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "attr_boot_lr.csv.gz", index=False, compression="gzip")
    S = (R.dropna(subset=["coef"]).groupby(["cohort", "stratum", "gene", "n_mutated"])
         .agg(n_fits=("coef", "size"), share_pos=("coef", lambda v: float((v > 0).mean())), median_coef=("coef", "median")).reset_index())
    S["unstable20"] = S.share_pos.between(0.2, 0.8, inclusive="neither")
    S = S[S.n_mutated >= 15]
    S.to_csv(OUT / "attr_boot_lr.csv", index=False)
    summ = {}
    for c in ("TCGA", "MSK", "GLASS"):
        fam = set(dec[f"{c}_shap"]["unstable_genes"])
        a = S[(S.cohort == c) & (S.stratum == "all") & ~S.gene.isin(["IDH1", "IDH2"])]
        boot = set(a[a.unstable20].gene)
        summ[c] = dict(n_genes=len(a), unstable_bootstrap_lr=sorted(boot), unstable_families=sorted(fam),
                       both=sorted(boot & fam), families_only=sorted(fam - boot), bootstrap_only=sorted(boot - fam),
                       unstable_within_idh_mut=sorted(S[(S.cohort == c) & (S.stratum == "IDH-mutant") & S.unstable20].gene),
                       unstable_within_idh_wt=sorted(S[(S.cohort == c) & (S.stratum == "IDH-wildtype") & S.unstable20].gene))
    (OUT / "attr_boot_lr_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ max-T simultaneous intervals
def maxt(n_perm: int = 10000) -> None:
    from recheck_verdicts import A1, PUBLISHED, REF, auc, load_units
    from scipy.stats import t as tdist
    aud = PUBLISHED + A1
    u = load_units()
    rows = []
    for c in ("TCGA", "MSK", "GLASS"):
        uc = u[(u.cohort == c) & u.model.isin(aud + [REF])]
        fa = {(r.model, r.repeat, r.fold): auc(r.y, r.p) for r in uc.itertuples()}
        nt = {(r.repeat, r.fold): len(r.y) for r in uc[uc.model == REF].itertuples()}
        keys = sorted(nt)
        D = np.array([[fa[(m, *k)] - fa[(REF, *k)] for m in aud] for k in keys])        # folds x pipelines
        n_test = float(np.mean(list(nt.values())))
        n_all = float(sum(v for (r, f), v in nt.items() if r == 0))
        J = D.shape[0]
        corr = 1 / J + n_test / (n_all - n_test)

        def traw(M):
            return M.mean(0) / np.sqrt(M.var(0, ddof=1) / M.shape[0])
        # Sign-flipping whole fold rows gives the joint null of the ordinary (uncorrected) t statistics across the 12 correlated
        # pipelines; its 95% max-|t| quantile replaces the marginal t quantile, and is applied to the Nadeau-Bengio corrected SE.
        # (Sign-flipping the corrected t itself would treat folds as independent while dividing by the inflated SE: too narrow.)
        rng = np.random.default_rng(0)
        mx = np.empty(n_perm)
        for i in range(n_perm):
            s = rng.choice([-1.0, 1.0], size=(J, 1))
            mx[i] = np.abs(traw(D * s)).max()
        q = float(np.quantile(mx, 0.95))
        se = np.sqrt(corr * D.var(0, ddof=1))
        t_obs = D.mean(0) / se
        qt = tdist.ppf(0.975, J - 1)
        cc = np.corrcoef(D.T)[np.triu_indices(len(aud), 1)]
        for j, m in enumerate(aud):
            rows.append(dict(cohort=c, model=m, delta=float(D[:, j].mean()), se_nb=float(se[j]), t_nb=float(t_obs[j]),
                             ci95_lo_marginal=float(D[:, j].mean() - qt * se[j]), ci95_hi_marginal=float(D[:, j].mean() + qt * se[j]),
                             t_crit_marginal=float(qt), t_crit_maxt=q,
                             ci95_lo_simult=float(D[:, j].mean() - q * se[j]), ci95_hi_simult=float(D[:, j].mean() + q * se[j]),
                             p_unadj=float(2 * tdist.sf(abs(t_obs[j]), J - 1)), p_fwer_maxt=float((mx >= abs(t_obs[j])).mean()),
                             mean_corr_between_pipelines=float(np.nanmean(cc))))
    M = pd.DataFrame(rows)
    M.to_csv(OUT / "maxt.csv", index=False)
    print(M.round(4).to_string(index=False))


# ------------------------------------------------------------------ H6 paired bootstrap
def h6(n_boot: int = 2000) -> None:
    from sklearn.metrics import roc_auc_score
    P = pd.read_csv(ROOT / "results" / "full" / "R1" / "transport_r1_predictions.csv")
    rows = []
    for fs, g in P.groupby("feature_set"):
        for (src, tgt), h in g.groupby(["source", "target"]):
            a = h[h.model == "LR"].set_index("patient_id")
            b = h[h.model == "LR_age_IDH"].set_index("patient_id").loc[a.index]
            y, pa, pb = a.y.values, a.p.values, b.p.values
            d0 = roc_auc_score(y, pa) - roc_auc_score(y, pb)
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(n_boot):
                i = rng.integers(0, len(y), len(y))
                if y[i].min() != y[i].max():
                    bs.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
            bs = np.asarray(bs)
            rows.append(dict(feature_set=fs, source=src, target=tgt, n=len(y), auc_lr_all=roc_auc_score(y, pa), auc_lr_age_idh=roc_auc_score(y, pb),
                             delta=d0, ci95_lo=float(np.percentile(bs, 2.5)), ci95_hi=float(np.percentile(bs, 97.5)),
                             p_boot_le0=float((bs <= 0).mean()), below_0_02=bool(np.percentile(bs, 97.5) < 0.02)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "h6_paired.csv", index=False)
    print(R.round(4).to_string(index=False))


# ------------------------------------------------------------------ age-adjusted survival
def surv() -> None:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.utils import restricted_mean_survival_time
    from patsy import dmatrix
    from r1_clinical import surv_frame
    TAU = 60.0

    def rmst(t, e):
        return float(restricted_mean_survival_time(KaplanMeierFitter().fit(t, e), t=TAU))

    d = surv_frame(adj())
    rows = []
    for c, g in d.groupby("cohort"):
        s = g[g.cns5_resolvable & (g.cns5_grade4 == 1)].reset_index(drop=True)
        n1, n0 = int(s.hist_gbm.sum()), int((s.hist_gbm == 0).sum())
        base = dict(cohort=c, stratum="CNS5 grade 4", n=len(s), n_hist_gbm=n1, n_hist_lgg=n0, events=int(s.OS_E.sum()))
        if min(n1, n0) < 10:
            rows.append(dict(base, method="all", note="fewer than 10 in a group: not estimated"))
            continue
        # pseudo-observations of 5-year RMST
        t, e = s.OS_T.values, s.OS_E.values
        full = rmst(t, e)
        n = len(s)
        po = np.array([n * full - (n - 1) * rmst(np.delete(t, i), np.delete(e, i)) for i in range(n)])
        s = s.assign(po=po, age=s.AGE, pid=np.arange(n))
        for lab, f in (("RMST pseudo-obs, age linear", "po ~ hist_gbm + age"), ("RMST pseudo-obs, age spline", "po ~ hist_gbm + cr(age, df=3, constraints='center')")):
            r = smf.gee(f, groups="pid", data=s, cov_struct=sm.cov_struct.Independence(), family=sm.families.Gaussian()).fit()
            ci = r.conf_int().loc["hist_gbm"]
            rows.append(dict(base, method=lab, estimate=float(r.params["hist_gbm"]), ci95_lo=float(ci[0]), ci95_hi=float(ci[1]),
                             p=float(r.pvalues["hist_gbm"]), unit="months (5-year RMST, GBM minus LGG label)"))
        # Cox: spline for age; stratified by age quartile
        sp = dmatrix("cr(AGE, df=3) - 1", s, return_type="dataframe")
        sp.columns = [f"age_s{i}" for i in range(sp.shape[1])]
        X = pd.concat([s[["OS_T", "OS_E", "hist_gbm"]], sp], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = CoxPHFitter(penalizer=1e-6).fit(X, "OS_T", "OS_E")
            r = m.summary.loc["hist_gbm"]
            rows.append(dict(base, method="Cox, age spline (3 df)", estimate=float(r["exp(coef)"]), ci95_lo=float(r["exp(coef) lower 95%"]),
                             ci95_hi=float(r["exp(coef) upper 95%"]), p=float(r["p"]), unit="hazard ratio, GBM vs LGG label"))
            Xq = s[["OS_T", "OS_E", "hist_gbm"]].assign(ageq=pd.qcut(s.AGE, 4, labels=False), age10=s.AGE / 10)
            m = CoxPHFitter(penalizer=1e-6).fit(Xq, "OS_T", "OS_E", strata=["ageq"])
            r = m.summary.loc["hist_gbm"]
            rows.append(dict(base, method="Cox, stratified by age quartile (+ age linear)", estimate=float(r["exp(coef)"]),
                             ci95_lo=float(r["exp(coef) lower 95%"]), ci95_hi=float(r["exp(coef) upper 95%"]), p=float(r["p"]),
                             unit="hazard ratio, GBM vs LGG label"))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "surv_age_adjusted.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.drop(columns=["unit"], errors="ignore").round(3).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = ["maxt", "h6", "surv", "attrboot", "leakage"] if a.what == "all" else a.what.split(",")
    for w in todo:
        t0 = time.time()
        {"leakage": lambda: leakage(a.seeds, a.smoke), "attrboot": attrboot, "maxt": maxt, "h6": h6, "surv": surv}[w]()
        print(f"[{w}] {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
