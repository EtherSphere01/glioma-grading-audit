"""Revision analysis (second review, comment 3): a test for selective reporting of single-split accuracies.

Null hypothesis (one honest draw): a published single-split accuracy is one random draw from its own split lottery, so its
mid-rank percentile u = P(acc < reported) + 0.5 P(acc = reported) is uniform on (0, 1).
Alternative (best of k independent splits): u has density k u^(k-1). The family is exponential in log u, so the most powerful
test of k = 1 against any k > 1 rejects for small T = -sum(log u); under the null T ~ Gamma(n, 1) (exact p-value).
k is estimated by maximum likelihood, k_hat = n / T (truncated at 1), with a profile-likelihood 95% interval.

Sets tested:
  A. pipelines with their own 1,000-split lottery (P1, P2, P4, P5, P7), with and without P1 (not reproducible);
  B. all single-split / not-stated headline accuracies placed in the reference-style lottery;
  C. negative control: cross-validated headline accuracies in the same lottery (a CV mean is not a selected split).
Correlated attempts: P2, P4, P5 and P7 share the same 1,000 splits, so 'best of m models on one split' is computed directly and
compared with 'best of m independent splits'.

Output: results/full/R1/selection_test.json, results/full/R1/selection_test_sets.csv, results/full/R1/selection_correlated.csv
Usage: python tools/r1_selection_test.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
OUT = FULL / "R1"


def mid_u(x: np.ndarray, v: float) -> float:
    u = float((x < v - 1e-9).mean() + 0.5 * (np.abs(x - v) <= 1e-9).mean())
    return min(max(u, 0.5 / len(x)), 1 - 0.5 / len(x))  # keep inside (0, 1)


def test_set(us: list[float]) -> dict:
    u = np.asarray(us, float)
    n = len(u)
    T = float(-np.log(u).sum())
    p = float(stats.gamma.cdf(T, a=n))                       # small T = values high in their lotteries
    k_hat = max(1.0, n / T)
    ll = lambda k: n * np.log(k) + (k - 1) * np.log(u).sum()  # noqa: E731
    lr = 2 * (ll(k_hat) - ll(1.0))
    f = lambda k: 2 * (ll(k_hat) - ll(k)) - stats.chi2.ppf(0.95, 1)  # noqa: E731
    lo = 1.0 if f(1.0) <= 0 else optimize.brentq(f, 1.0, k_hat)
    hi = optimize.brentq(f, k_hat, 1e4) if f(1e4) > 0 else np.inf
    ks = stats.kstest(u, "uniform", alternative="less")      # one-sided: empirical CDF below the uniform = values shifted up
    return dict(n=n, u=[round(x, 4) for x in u], fisher_T=T, p_exact=p, k_hat=k_hat, k_ci95=[lo, hi], lr_k1=float(lr),
                p_lr=float(stats.chi2.sf(lr, 1) / 2 if k_hat > 1 else 1.0), ks_p=float(ks.pvalue), median_u=float(np.median(u)))


def main() -> int:
    lot = pd.read_csv(FULL / "S5" / "split_lottery_accs.csv")
    claims = pd.read_csv(OUT / "gap_all_studies.csv")
    own = {p: g.acc.values for p, g in lot.groupby("pipeline")}
    rep = lot.groupby("pipeline").reported.first()
    ref = own["P1_stacking_GB_LR"]                             # the reference-style lottery used for all claims (Fig. 2a)

    res, rows = {}, []
    uA = {p: mid_u(own[p], rep[p]) for p in own}
    for name, keep in (("A_own_lottery_all5", list(own)), ("A_own_lottery_without_P1", [p for p in own if p != "P1_stacking_GB_LR"])):
        res[name] = test_set([uA[p] for p in keep]) | {"members": keep}
    acc = claims[claims.metric == "acc"]
    single = acc[acc.proto_group == "single split / not stated"]
    cv = acc[acc.proto_group == "cross-validation"]
    res["B_single_split_reference_lottery"] = test_set([mid_u(ref, v) for v in single.reported]) | {"members": single.study.tolist()}
    res["B_single_split_without_S003"] = test_set([mid_u(ref, v) for v in single[single.study != "S003"].reported]) | {
        "members": single[single.study != "S003"].study.tolist()}
    res["C_cv_control_reference_lottery"] = test_set([mid_u(ref, v) for v in cv.reported]) | {"members": cv.study.tolist()}
    for k, v in res.items():
        rows.append(dict(set=k, n=v["n"], median_u=v["median_u"], p_exact=v["p_exact"], ks_p=v["ks_p"], k_hat=v["k_hat"],
                         k_lo=v["k_ci95"][0], k_hi=v["k_ci95"][1], members=";".join(v["members"])))

    # correlated attempts: best of m models on the same split (P2, P4, P5, P7 share seed-20000 splits) vs m independent splits
    pids = ["P2_GAM", "P4_LASSO_XGBoost", "P5_LightGBM", "P7_XGBoost"]
    M = np.column_stack([own[p] for p in pids])
    C = np.corrcoef(M.T)
    off = C[np.triu_indices(4, 1)]
    rng = np.random.default_rng(0)
    corr_rows = []
    for m in (1, 2, 3, 4):
        same, indep = [], []
        for _ in range(4000):
            cols = rng.choice(4, m, replace=False)
            i = rng.integers(len(M))
            same.append(M[i, cols].max())
            indep.append(max(M[rng.integers(len(M)), c] for c in cols))
        base = float(np.mean([M[:, c].mean() for c in range(4)]))
        corr_rows.append(dict(m=m, gain_best_of_m_models_same_split=float(np.mean(same)) - base,
                              gain_best_of_m_independent_splits=float(np.mean(indep)) - base))
    corr = pd.DataFrame(corr_rows)

    # common-offset alternative: if re-implementations under-performed the originals by delta, CV claims would sit above our CV
    # estimates by delta as well; the CV claims bound delta.
    gm = pd.read_csv(OUT / "gap_per_metric.csv") if (OUT / "gap_per_metric.csv").exists() else None
    res["correlated_attempts"] = dict(pipelines=pids, mean_between_pipeline_correlation=float(off.mean()),
                                      range_correlation=[float(off.min()), float(off.max())], table=corr.to_dict(orient="records"))
    res["notes"] = ("u = mid-rank percentile in the lottery. p_exact: one-sided exact test of 'one honest draw' (Gamma(n,1) on -sum log u). "
                    "k_hat: maximum-likelihood number of independent splits under best-of-k; profile 95% interval. A common under-performance "
                    "of our re-implementations would also raise u; the cross-validated claims, which agree with our CV estimates, bound it.")
    if gm is not None:
        res["gap_per_metric"] = gm.to_dict(orient="records")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection_test.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    pd.DataFrame(rows).to_csv(OUT / "selection_test_sets.csv", index=False)
    corr.to_csv(OUT / "selection_correlated.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="members").to_string(index=False))
    print(f"\nbetween-pipeline correlation of split accuracies: mean {off.mean():.2f} (range {off.min():.2f}-{off.max():.2f})")
    print(corr.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
