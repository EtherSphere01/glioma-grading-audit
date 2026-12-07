"""Revision analysis (second review, comment 18): reported vs standardised performance with one stated headline rule.

Rule: the headline claim of a study is the value given in its abstract (the best value if several); a second protocol reported only in
the body (P2's own 10-fold CV accuracy, S016's CV accuracy) is listed as secondary and not used in the comparison. All metrics of the
headline are used, including P8's cross-validated AUC (0.920), which was missing from the earlier table. Standardised estimate = mean
of the 25 TCGA outer-fold values of our re-implementation. Reported descriptively (n is 3-7 per cell): no tests, no bootstrap
intervals.
Output: results/full/R1/gap_headline.csv, gap_headline_summary.csv
Usage: python tools/r1_gap_headline.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "full" / "R1"
SECONDARY = {("P2_GAM", "acc", "cross-validation"), ("A1_S016_VQC", "acc", "cross-validation")}


def main() -> int:
    g = pd.read_csv(ROOT / "results" / "full" / "S6" / "tables" / "S-T22_literature_gap_L-A1.csv")
    f = pd.read_csv(OUT / "fold_auc_brier.csv")
    p8 = f[(f.cohort == "TCGA") & (f.model == "P8_voting_FS_ensemble")].auc.mean()
    g = pd.concat([g, pd.DataFrame([dict(pipeline="P8_voting_FS_ensemble", set="P1-P8", venue_quartile="Q1", metric="auc", reported=0.920,
                                         protocol="cross-validation", fair_tcga_fold_mean=p8, gap_reported_minus_fair=0.920 - p8)])], ignore_index=True)
    g["proto"] = g.protocol.str.startswith("single").map({True: "single split", False: "cross-validation"})
    g["headline"] = [(p, m, pr) not in SECONDARY for p, m, pr in zip(g.pipeline, g.metric, g.proto)]
    g.to_csv(OUT / "gap_headline.csv", index=False)
    h = g[g.headline & g.metric.isin(["acc", "auc"])]
    s = h.groupby(["metric", "proto"]).gap_reported_minus_fair.agg(n="size", median="median", min="min", max="max").reset_index()
    s.to_csv(OUT / "gap_headline_summary.csv", index=False)
    cv = g[(g.proto == "cross-validation")]
    print(g[["pipeline", "metric", "proto", "reported", "fair_tcga_fold_mean", "gap_reported_minus_fair", "headline"]].round(4).to_string(index=False))
    print(s.round(4).to_string(index=False))
    print("CV claims |gap|: headline max", round(cv[cv.headline].gap_reported_minus_fair.abs().max(), 4), "; all incl. secondary max",
          round(cv.gap_reported_minus_fair.abs().max(), 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
