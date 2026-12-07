"""Revision analysis (second review, comment 28): the secondary CGGA cohort with the primary estimator.

CGGA (129 primary tumours, from P3's supplementary file) was evaluated with the same frozen 5 x 5 nested CV inside CGGA
(results/full/S3b/fold_metrics_cgga.csv). Here: mean of the 25 per-fold AUCs, difference from LR(age + IDH) with a Nadeau-Bengio 90%
interval and Holm adjustment within the audited pipelines available in CGGA (P1-P8), as for the primary cohorts.
Output: results/full/R1/cgga_h2.csv
Usage: python tools/r1_cgga.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from r1_stats import nb  # noqa: E402


def main() -> int:
    f = pd.read_csv(ROOT / "results" / "full" / "S3b" / "fold_metrics_cgga.csv")
    ref = f[f.model == "LR_age_IDH"].set_index(["repeat", "fold"])
    n = f.groupby(["repeat", "fold"]).n.first().mean()
    N = 129
    rows = []
    for m, g in f.groupby("model"):
        g = g.set_index(["repeat", "fold"])
        d = (g.auc - ref.auc.loc[g.index]).to_numpy()
        mean, lo, hi, p, _ = nb(d, n, N - n, 0.90) if m != "LR_age_IDH" else (0.0, 0.0, 0.0, 1.0, 0.0)
        rows.append(dict(model=m, auc=float(g.auc.mean()), auc_sd=float(g.auc.std()), acc=float(g.acc.mean()), d_auc=mean, ci90_lo=lo, ci90_hi=hi,
                         p_nb=p, audited=m.startswith("P")))
    R = pd.DataFrame(rows).sort_values("auc", ascending=False)
    a = R.audited
    R.loc[a, "p_holm"] = multipletests(R.loc[a, "p_nb"], method="holm")[1]
    R.to_csv(ROOT / "results" / "full" / "R1" / "cgga_h2.csv", index=False)
    print(R.round(3).to_string(index=False))
    print("median gain of audited pipelines:", round(R[a].d_auc.median(), 3), "range", round(R[a].d_auc.min(), 3), round(R[a].d_auc.max(), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
