"""Revision R1: reported-vs-standardised gap analyses (reviewer comments 2, 6, 15).

1. Selection model (comment 2). For each single-split pipeline with a 1,000-split lottery, the expected best accuracy when an author
   tries k random 80/20 splits (or k equally variable configurations) and reports the best:  E[max_k] = sum_i x_(i) [(i/N)^k - ((i-1)/N)^k]
   over the empirical lottery distribution. Reported accuracy -> implied k (smallest k with E[max_k] >= reported) and the k that gives a
   50 % chance of reaching the reported value, 1 - F(reported^-)^k = 0.5.
2. Per-metric gap test (comment 15). One claim per study and metric (accuracy, AUC); gap = reported - standardised 25-fold mean on
   TCGA; single split vs cross-validation compared with an exact permutation test on the difference in medians (and means), median
   gaps with percentile-bootstrap 95 % intervals. Sensitivity: without the claim whose test size is not stated (S016).
3. All 27 included studies (comment 6). Each headline accuracy placed in the lottery distribution of the reference-style pipeline;
   counts above the 97.5th percentile by protocol and venue tier; Mann-Whitney test of reported accuracy, Q1 vs other venues.
Usage: python tools/r1_gap.py      Output: results/full/R1/gap_*.csv, gap_summary.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
OUT = FULL / "R1"


def expected_max(x: np.ndarray, k: int) -> float:
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n + 1)
    w = (i / n) ** k - ((i - 1) / n) ** k
    return float((w * x).sum())


def selection_model(lot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pipe, g in lot.groupby("pipeline"):
        x = g.acc.values
        rep = float(g.reported.iloc[0])
        F = float((x < rep).mean())  # P(one split below the reported value)
        k_half = np.inf if F >= 1 else (1 if F <= 0.5 else float(np.log(0.5) / np.log(F)))
        ks = [1, 2, 3, 5, 10, 20, 50, 100]
        em = {f"E_max_k{k}": expected_max(x, k) for k in ks}
        implied = next((k for k in range(1, 5001) if expected_max(x, k) >= rep), None)
        rows.append(dict(pipeline=pipe, approximate=bool(g.approximate.iloc[0]), reported=rep, lottery_mean=float(x.mean()),
                         lottery_sd=float(x.std(ddof=1)), percentile=100 * F, gap_vs_mean=rep - float(x.mean()),
                         implied_k_expected_max=implied, k_for_50pct=k_half, **em))
    return pd.DataFrame(rows)


def exact_perm(a: np.ndarray, b: np.ndarray, stat) -> float:
    pooled = np.concatenate([a, b])
    obs = stat(a) - stat(b)
    n = len(a)
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        m = np.zeros(len(pooled), bool)
        m[list(idx)] = True
        d = stat(pooled[m]) - stat(pooled[~m])
        cnt += d >= obs - 1e-12
        tot += 1
    return cnt / tot  # one-sided: single-split gap larger


def boot_median(x: np.ndarray, n=10000, seed=0):
    rs = np.random.RandomState(seed)
    b = [np.median(rs.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_metric(gap: pd.DataFrame) -> pd.DataFrame:
    g = gap.copy()
    g["study"] = g.pipeline.str.replace(r"^A1_", "", regex=True).str.split("_").str[0]
    g["proto"] = np.where(g.protocol.str.startswith("single"), "single split", "cross-validation")
    rows = []
    for metric in ("acc", "auc"):
        for excl in (False, True):
            d = g[g.metric == metric]
            if excl:
                d = d[~d.protocol.str.contains("not stated")]
            d = d.sort_values("protocol").drop_duplicates(["study", "proto"])  # one claim per study and protocol
            a = d[d.proto == "single split"].gap_reported_minus_fair.values
            b = d[d.proto == "cross-validation"].gap_reported_minus_fair.values
            if len(a) < 2 or len(b) < 2:
                continue
            rows.append(dict(metric=metric, excludes_unstated_size=excl, n_single=len(a), n_cv=len(b),
                             median_single=float(np.median(a)), ci_single=boot_median(a), median_cv=float(np.median(b)), ci_cv=boot_median(b),
                             p_perm_median=exact_perm(a, b, np.median), p_perm_mean=exact_perm(a, b, np.mean),
                             n_permutations=int(len(list(itertools.combinations(range(len(a) + len(b)), len(a)))))))
    return pd.DataFrame(rows)


def all_studies(claims: pd.DataFrame, lot: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ref = lot[lot.pipeline.str.startswith("P1")].acc.values
    c = claims[(claims.metric == "acc") & ~claims.dataset_note.str.contains("different table")].copy()
    c = c.drop_duplicates("study")
    c["percentile_in_reference_lottery"] = [100 * float((ref < v).mean()) for v in c.reported]
    hi = float(np.percentile(ref, 97.5))
    c["above_97_5"] = c.reported > hi
    c["q1"] = c.venue_tier.eq("Q1")
    c["proto_group"] = np.where(c.protocol.eq("cross-validation"), "cross-validation", "single split / not stated")
    s = dict(reference_lottery_mean=float(ref.mean()), reference_p2_5=float(np.percentile(ref, 2.5)), reference_p97_5=hi,
             n_studies_with_accuracy=int(len(c)),
             by_protocol={k: dict(n=int(len(g)), above_97_5=int(g.above_97_5.sum()), median=float(g.reported.median()),
                                  min=float(g.reported.min()), max=float(g.reported.max())) for k, g in c.groupby("proto_group")},
             by_venue={("Q1" if k else "other"): dict(n=int(len(g)), above_97_5=int(g.above_97_5.sum()), median=float(g.reported.median()))
                       for k, g in c.groupby("q1")})
    a, b = c[c.q1].reported.values, c[~c.q1].reported.values
    s["mannwhitney_q1_vs_other_p"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    a, b = c[c.proto_group == "cross-validation"].reported.values, c[c.proto_group != "cross-validation"].reported.values
    s["mannwhitney_cv_vs_single_p"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    return c, s


def main() -> int:
    lot = pd.read_csv(FULL / "S5" / "split_lottery_accs.csv")
    gap = pd.read_csv(FULL / "S6" / "tables" / "S-T22_literature_gap_L-A1.csv")
    claims = pd.read_csv(OUT / "literature_claims_27.csv")
    sel = selection_model(lot)
    sel.to_csv(OUT / "gap_selection_model.csv", index=False)
    pm = per_metric(gap)
    pm.to_csv(OUT / "gap_per_metric.csv", index=False)
    c, s = all_studies(claims, lot)
    c.to_csv(OUT / "gap_all_studies.csv", index=False)
    s["selection_model"] = sel[["pipeline", "reported", "lottery_mean", "lottery_sd", "percentile", "implied_k_expected_max", "k_for_50pct"]].to_dict(orient="records")
    s["per_metric"] = pm.to_dict(orient="records")
    (OUT / "gap_summary.json").write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
