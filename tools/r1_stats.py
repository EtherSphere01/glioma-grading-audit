"""Revision R1: statistical re-analysis of the saved per-fold results (reviewer comments 9-14, 19, 21).

Reads only the raw S4 units (one JSON per model x repeat x fold with patient-level y and p) and the S5 split-lottery accuracies.
No model is refitted. Writes results/full/R1/*.csv and r1_stats.json.

What it computes
- H2 on all 25 outer folds (5 repeats x 5 folds): mean per-fold dAUC vs LR(age+IDH), Nadeau-Bengio corrected 90 % interval and
  corrected resampled t-test (two-sided), equivalence at margins 0.01 / 0.02 / 0.03, Holm within two families: the 12 audited
  pipelines (confirmatory) and the standard models (exploratory). Pooled estimators (repeat 0 = pre-specified; pooled within each
  repeat and averaged; pooled after within-fold rank normalisation) as sensitivity analyses.
- Precision: half-width of the corrected interval per model; the probability of establishing equivalence when the true difference is 0.
- Margin justification: split-to-split SD of AUC (between-fold SD within repeats) of LR(age+IDH).
- Why pooled OOF AUC can fall below fold-averaged AUC: per-fold calibration intercept/slope of each model (score-scale drift).
- IDH-only LR vs the IDH rule (comment 19): fold-level and pooled AUC of both, IDH2 coefficient sign is not stored, so ranking is
  inspected directly from the per-fold scores.
- Model ranking over cohorts (comment 14): mean AUC per cohort -> ranks over the 3 cohorts, Friedman test; Bayesian correlated
  t-test (Benavoli et al. 2017) per cohort vs LR(age+IDH) with ROPE +-0.02 (and 0.01).
- Calibration (comment 21): Brier score, calibration intercept and slope per fold, mean with Nadeau-Bengio 95 % interval.
Usage: python tools/r1_stats.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, norm, rankdata, t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recheck_verdicts import A1, FULL, PUBLISHED, REF, auc, load_units  # noqa: E402

OUT = FULL / "R1"
AUDITED = PUBLISHED + A1
MARGINS = (0.01, 0.02, 0.03)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def nb(d: np.ndarray, n_test: float, n_train: float, level: float):
    """Nadeau-Bengio corrected resampled t: mean, interval, two-sided p for mean = 0, corrected SE."""
    J = len(d)
    se = float(np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1)))
    q = t_dist.ppf(0.5 + level / 2, J - 1)
    tval = d.mean() / se if se > 0 else np.inf
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se), float(2 * t_dist.sf(abs(tval), J - 1)), se


def bayes_corr_t(d: np.ndarray, rho: float, rope: float):
    """Bayesian correlated t-test (Corani & Benavoli 2015; Benavoli et al. 2017): posterior of the mean difference is Student t with
    J-1 df, location mean(d), scale sqrt((1/J + rho/(1-rho)) var(d)). Returns P(left of ROPE), P(in ROPE), P(right of ROPE)."""
    J = len(d)
    sc = float(np.sqrt((1 / J + rho / (1 - rho)) * d.var(ddof=1)))
    cdf = lambda x: t_dist.cdf((x - d.mean()) / sc, J - 1)  # noqa: E731
    left, rope_p = cdf(-rope), cdf(rope) - cdf(-rope)
    return float(left), float(rope_p), float(1 - left - rope_p)


def fold_table(u: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in u.itertuples():
        y, p = np.asarray(r.y, int), np.asarray(r.p, float)
        rows.append(dict(cohort=r.cohort, model=r.model, repeat=r.repeat, fold=r.fold, n_test=len(y), auc=auc(y, p),
                         brier=float(np.mean((p - y) ** 2))))
    return pd.DataFrame(rows)


def cal_int_slope(y: np.ndarray, p: np.ndarray):
    """Logistic recalibration: slope from logit(y) ~ a + b*lp; intercept (calibration-in-the-large) with lp as offset. Newton steps."""
    from scipy.special import expit
    if np.unique(np.round(p, 9)).size <= 2:
        return np.nan, np.nan
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.column_stack([np.ones_like(lp), lp])
    w = np.zeros(2)
    for _ in range(100):
        q = expit(X @ w)
        H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - q))
        w += np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-9:
            break
    a = 0.0
    for _ in range(100):
        q = expit(a + lp)
        h = (q * (1 - q)).sum()
        if h < 1e-12:
            break
        s = float(np.clip((y - q).sum() / h, -5, 5))
        a += s
        if abs(s) < 1e-10:
            break
    return float(a), float(w[1])


def pooled_auc(g: pd.DataFrame, rank_norm: bool = False) -> float:
    ys, ps = [], []
    for r in g.itertuples():
        p = np.asarray(r.p, float)
        ps.append((rankdata(p) - 0.5) / len(p) if rank_norm else p)
        ys.append(np.asarray(r.y, int))
    return auc(np.concatenate(ys), np.concatenate(ps))


def h2_all(u: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    out = []
    for cohort, gc in u.groupby("cohort"):
        if REF not in set(gc.model):
            continue
        fa = ft[ft.cohort == cohort].set_index(["model", "repeat", "fold"]).auc
        ref_keys = sorted(k[1:] for k in fa.index if k[0] == REF)
        n_test = float(ft[(ft.cohort == cohort) & (ft.model == REF)].n_test.mean())
        n_all = float(ft[(ft.cohort == cohort) & (ft.model == REF) & (ft.repeat == 0)].n_test.sum())
        pooled = {(m, rep): pooled_auc(g) for (m, rep), g in gc.groupby(["model", "repeat"])}
        pooled_rn = {(m, rep): pooled_auc(g, True) for (m, rep), g in gc.groupby(["model", "repeat"])}
        rho = n_test / n_all
        for m in sorted(set(gc.model) - {REF}):
            keys = [k for k in ref_keys if (m, *k) in fa.index]
            if len(keys) < 25:
                continue
            d = np.array([fa[(m, *k)] - fa[(REF, *k)] for k in keys])
            mean, lo90, hi90, p_two, se = nb(d, n_test, n_all - n_test, 0.90)
            row = dict(cohort=cohort, model=m, family="audited" if m in AUDITED else "standard", n_folds=len(d),
                       auc_fold_mean=float(np.mean([fa[(m, *k)] for k in keys])), d_fold_mean=mean, ci90_lo=lo90, ci90_hi=hi90,
                       se_nb=se, p_nb=p_two, folds_better=int((d > 0).sum()),
                       d_pooled_r0=pooled[(m, 0)] - pooled[(REF, 0)],
                       d_pooled_mean5=float(np.mean([pooled[(m, r)] - pooled[(REF, r)] for r in range(5)])),
                       d_pooled_ranknorm_mean5=float(np.mean([pooled_rn[(m, r)] - pooled_rn[(REF, r)] for r in range(5)])))
            for mg in MARGINS:
                row[f"equiv_{mg:.2f}"] = bool(lo90 > -mg and hi90 < mg)
                # probability of showing equivalence if the true difference were 0, at this SE (two one-sided tests, df = 24)
                q = t_dist.ppf(0.95, len(d) - 1)
                row[f"power0_{mg:.2f}"] = float(max(0.0, 2 * t_dist.cdf(mg / se - q, len(d) - 1) - 1)) if se > 0 else np.nan
            for rope in (0.01, 0.02):
                l_, r_, g_ = bayes_corr_t(d, rho, rope)
                row[f"bayes_left_{rope:.2f}"], row[f"bayes_rope_{rope:.2f}"], row[f"bayes_right_{rope:.2f}"] = l_, r_, g_
            out.append(row)
    df = pd.DataFrame(out)
    df["p_holm_family"] = np.nan
    for (c, fam), g in df.groupby(["cohort", "family"]):
        df.loc[g.index, "p_holm_family"] = holm(g.p_nb.values)
    return df


def margin_basis(ft: pd.DataFrame) -> pd.DataFrame:
    """Between-fold SD of AUC within a repeat for LR(age+IDH), i.e. how much one test fold of ~n/5 patients moves AUC."""
    r = ft[ft.model == REF]
    return (r.groupby(["cohort", "repeat"]).auc.std(ddof=1).groupby("cohort").mean().rename("sd_auc_between_folds").reset_index()
            .merge(r.groupby("cohort").n_test.mean().rename("n_test").reset_index()))


def calibration(u: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for r in u[u.model.isin(models)].itertuples():
        y, p = np.asarray(r.y, int), np.asarray(r.p, float)
        a, b = cal_int_slope(y, p)
        rows.append(dict(cohort=r.cohort, model=r.model, repeat=r.repeat, fold=r.fold, n_test=len(y), brier=float(np.mean((p - y) ** 2)),
                         cal_intercept=a, cal_slope=b))
    f = pd.DataFrame(rows)
    out = []
    for (c, m), g in f.groupby(["cohort", "model"]):
        n_test = g.n_test.mean()
        n_all = g[g.repeat == 0].n_test.sum()
        row = dict(cohort=c, model=m)
        for k in ("brier", "cal_intercept", "cal_slope"):
            v = g[k].dropna().values
            if len(v) >= 5:
                mean, lo, hi, _, _ = nb(v, n_test, n_all - n_test, 0.95)
                row.update({k: mean, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_sd_folds": float(v.std(ddof=1))})
        out.append(row)
    return pd.DataFrame(out), f


def idh_check(u: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in sorted(set(u.cohort)):
        for m in ("IDH_rule", "LR_IDH", "LR_idh", "LR_age_IDH"):
            g = u[(u.cohort == c) & (u.model == m)]
            if g.empty:
                continue
            rows.append(dict(cohort=c, model=m, auc_fold_mean=float(ft[(ft.cohort == c) & (ft.model == m)].auc.mean()),
                             auc_pooled_r0=pooled_auc(g[g.repeat == 0]),
                             auc_pooled_ranknorm_r0=pooled_auc(g[g.repeat == 0], True),
                             n_distinct_scores_r0=int(len(np.unique(np.round(np.concatenate([np.asarray(x) for x in g[g.repeat == 0].p]), 9))))))
    return pd.DataFrame(rows)


def ranks_over_cohorts(ft: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    m = ft.groupby(["cohort", "model"]).auc.mean().unstack("model")
    m = m.dropna(axis=1)
    r = m.rank(axis=1, ascending=False)
    stat, p = friedmanchisquare(*[m[c].values for c in m.columns])
    k, n = m.shape[1], m.shape[0]
    cd = None
    try:
        from scipy.stats import studentized_range
        cd = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n)))
    except Exception:  # noqa: BLE001
        pass
    tab = pd.DataFrame(dict(mean_rank=r.mean(), **{f"auc_{c}": m.loc[c] for c in m.index})).sort_values("mean_rank")
    return tab.reset_index(names="model"), dict(friedman_chi2=float(stat), friedman_p=float(p), k_models=int(k), n_cohorts=int(n), nemenyi_cd=cd)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    u = load_units()
    u = u[~u.model.str.contains("__")]  # ablation variants are analysed elsewhere
    ft = fold_table(u)
    ft.to_csv(OUT / "fold_auc_brier.csv", index=False)
    h2 = h2_all(u, ft)
    h2.to_csv(OUT / "h2_all_repeats.csv", index=False)
    mb = margin_basis(ft)
    mb.to_csv(OUT / "margin_basis.csv", index=False)
    cal, calf = calibration(u, sorted(set(u.model)))
    cal.to_csv(OUT / "calibration_summary.csv", index=False)
    calf.to_csv(OUT / "calibration_per_fold.csv", index=False)
    idh = idh_check(u, ft)
    idh.to_csv(OUT / "idh_only_check.csv", index=False)
    rk, fr = ranks_over_cohorts(ft)
    rk.to_csv(OUT / "ranks_over_cohorts.csv", index=False)
    aud = h2[h2.family == "audited"]
    summ = {
        "n_units": int(len(u)), "models": int(u.model.nunique()),
        "friedman_over_cohorts": fr,
        "audited": {c: dict(n=int(len(g)), equiv_0_01=int(g["equiv_0.01"].sum()), equiv_0_02=int(g["equiv_0.02"].sum()),
                            equiv_0_03=int(g["equiv_0.03"].sum()), superior_holm=int(((g.p_holm_family < 0.05) & (g.d_fold_mean > 0)).sum()),
                            inferior_holm=int(((g.p_holm_family < 0.05) & (g.d_fold_mean < 0)).sum()),
                            median_d=float(g.d_fold_mean.median()), median_se=float(g.se_nb.median()))
                    for c, g in aud.groupby("cohort")},
    }
    (OUT / "r1_stats.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
