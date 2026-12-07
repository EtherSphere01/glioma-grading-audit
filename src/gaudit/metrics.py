"""Metrics and statistics (all established methods; citations in docstrings).

- classification metrics, Brier, ECE (equal-width bins), calibration intercept/slope (logistic recalibration; Van Calster 2019, doi:10.1186/s12916-019-1466-7)
- patient bootstrap CIs; paired bootstrap for differences
- DeLong test for correlated AUCs (DeLong 1988, doi:10.2307/2531595; fast algorithm of Sun & Xu 2014)
- McNemar exact test; Holm correction; Friedman test with Nemenyi critical difference
- TOST equivalence for an AUC difference via paired bootstrap CI (90 % CI inside +-margin)
- net benefit for decision curves (Vickers & Elkin 2006, doi:10.1177/0272989X06295361)
- Harrell's C-index"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, average_precision_score)


def clf_metrics(y, p, thr: float = 0.5, proba: bool = True) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tn = int(((yh == 0) & (y == 0)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
    fn = int(((yh == 0) & (y == 1)).sum()); tp = int(((yh == 1) & (y == 1)).sum())
    out = dict(n=len(y), pos=int(y.sum()), acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh),
               prec=precision_score(y, yh, zero_division=0), rec=recall_score(y, yh, zero_division=0),
               spec=tn / max(1, tn + fp), f1=f1_score(y, yh, zero_division=0), mcc=matthews_corrcoef(y, yh),
               tn=tn, fp=fp, fn=fn, tp=tp)
    if len(np.unique(y)) == 2:
        out.update(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
        if proba:
            out.update(brier=brier_score_loss(y, np.clip(p, 0, 1)), ece=ece(y, p), **calibration_intercept_slope(y, p))
        else:  # scores are not probabilities: calibration and threshold metrics are not meaningful
            out.update(brier=np.nan, ece=np.nan, cal_slope=np.nan, cal_intercept=np.nan, cal_note="not a probability (AUC only)")
    return out


def ece(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 0, 1)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(n_bins) if (bins == b).any()))


def calibration_intercept_slope(y, p) -> dict:
    """Calibration slope and intercept (calibration-in-the-large). Not defined for hard 0/1 outputs (e.g. the IDH-only rule):
    returns NaN with a flag instead of an unstable number. Uses the overflow-safe logistic function (scipy expit)."""
    from scipy.special import expit
    p = np.asarray(p, float)
    if np.unique(np.round(p, 12)).size <= 2 and np.all((p <= 1e-12) | (p >= 1 - 1e-12)):
        return dict(cal_slope=np.nan, cal_intercept=np.nan, cal_note="hard 0/1 predictions: calibration not defined")
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    try:
        slope = LogisticRegression(C=1e6, max_iter=2000).fit(lp.reshape(-1, 1), y)
        b = float(slope.coef_[0, 0])
        # calibration-in-the-large: intercept a of logit P(y=1) = a + 1*lp (lp as offset), solved by Newton's method
        a, y_, ok = 0.0, np.asarray(y, float), False
        for _ in range(50):
            q = expit(a + lp)
            g, h = (y_ - q).sum(), (q * (1 - q)).sum()
            if h <= 1e-12:
                break
            step = float(np.clip(g / h, -5, 5))
            a += step
            if abs(step) < 1e-10:
                ok = True
                break
        return dict(cal_slope=b, cal_intercept=float(a) if ok else np.nan)
    except Exception:  # noqa: BLE001
        return dict(cal_slope=np.nan, cal_intercept=np.nan)


def bootstrap_ci(y, p, fn, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    y, p = np.asarray(y), np.asarray(p)
    rs = np.random.RandomState(seed)
    est = fn(y, p)
    vals = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], p[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(est), float(lo), float(hi)


def paired_bootstrap_diff(y, p1, p2, fn=roc_auc_score, n: int = 2000, seed: int = 0) -> dict:
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    rs = np.random.RandomState(seed)
    d = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(fn(y[i], p1[i]) - fn(y[i], p2[i]))
    d = np.asarray(d)
    return dict(diff=float(fn(y, p1) - fn(y, p2)), ci95=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
                ci90=(float(np.percentile(d, 5)), float(np.percentile(d, 95))), p_two_sided=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))


def tost_auc(y, p1, p2, margin: float = 0.02, **kw) -> dict:
    r = paired_bootstrap_diff(y, p1, p2, **kw)
    r["equivalent"] = bool(r["ci90"][0] > -margin and r["ci90"][1] < margin)
    r["margin"] = margin
    return r


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, p1, p2) -> dict:
    """Paired DeLong test (fast midrank algorithm, Sun & Xu 2014, IEEE SPL 21:1389)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])[:, order]
    m = int(y.sum()); n = len(y) - m
    tx = np.array([_midrank(r[:m]) for r in preds]); ty = np.array([_midrank(r[m:]) for r in preds]); tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return dict(auc1=float(aucs[0]), auc2=float(aucs[1]), diff=float(aucs[0] - aucs[1]), z=float(z), p=float(2 * stats.norm.sf(abs(z))))


def mcnemar(y, p1, p2, thr: float = 0.5) -> dict:
    c1 = (np.asarray(p1) >= thr) == np.asarray(y); c2 = (np.asarray(p2) >= thr) == np.asarray(y)
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return dict(b=b, c=c, p=float(p))


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def friedman_nemenyi(score_table: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Rows = blocks (e.g. folds x cohorts), columns = models. Higher score = better."""
    st, p = stats.friedmanchisquare(*[score_table[c].values for c in score_table.columns])
    ranks = score_table.rank(axis=1, ascending=False).mean().sort_values()
    k, n = score_table.shape[1], score_table.shape[0]
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return dict(chi2=float(st), p=float(p), mean_ranks=ranks.to_dict(), critical_difference=float(cd))


def net_benefit(y, p, thresholds=np.linspace(0.05, 0.95, 19)) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p); n = len(y); rows = []
    for t in thresholds:
        tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum()
        rows.append(dict(threshold=t, net_benefit=tp / n - fp / n * t / (1 - t), treat_all=y.mean() - (1 - y.mean()) * t / (1 - t)))
    return pd.DataFrame(rows)


def harrell_c(t, e, risk) -> float:
    t, e, r = map(np.asarray, (t, e, risk)); num = den = 0.0
    for i in np.where(e == 1)[0]:
        m = t > t[i]; den += m.sum(); num += (r[i] > r[m]).sum() + 0.5 * (r[i] == r[m]).sum()
    return float(num / den) if den else float("nan")
