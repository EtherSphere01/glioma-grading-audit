"""Revision analysis (second review, comment 13): proportional-hazards checks for the label Cox models, and restricted mean survival time.

For each cohort and each Cox model used in the label analysis (age + historical label; age + CNS5 grade; age + both; and age +
historical label within IDH-wildtype), the Grambsch-Therneau test on scaled Schoenfeld residuals (rank-transformed time) is reported per
covariate and globally. Because proportional hazards may fail for grade, the information in the historical label beyond the CNS5 grade
is also measured without that assumption: within each CNS5 grade stratum (grade 4; grade 2-3), the difference in 5-year restricted mean
survival time (RMST) between historical GBM and historical LGG, with a 2,000-patient bootstrap 95% interval.
Output: results/full/R1/ph_tests.csv, rmst_hist_within_cns5.csv
Usage: python tools/r1_ph_check.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import restricted_mean_survival_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from r1_clinical import cox, surv_frame  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
TAU = 60.0  # months


def rmst(t, e) -> float:
    k = KaplanMeierFitter().fit(t, e)
    return float(restricted_mean_survival_time(k, t=TAU))


def main() -> int:
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    d = surv_frame(A)
    print("max follow-up (months) by cohort:", d.groupby("cohort").OS_T.max().round(1).to_dict())
    rows = []
    for c, g in d.groupby("cohort"):
        s = g[g.cns5_resolvable]
        models = {"age + historical": (g, ["age10", "hist_gbm"]), "age + CNS5 grade": (s, ["age10", "cns5_grade4"]),
                  "age + historical + CNS5 grade": (s, ["age10", "hist_gbm", "cns5_grade4"]),
                  "IDH-wt: age + historical": (g[g.idh_wt], ["age10", "hist_gbm"])}
        for name, (dd, cols) in models.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = cox(dd, cols)
                t = proportional_hazard_test(m, dd[["OS_T", "OS_E"] + cols], time_transform="rank")
            p = t.summary["p"]
            glob = float(1 - __import__("scipy").stats.chi2.cdf(t.summary["test_statistic"].sum(), len(cols)))
            rows.append(dict(cohort=c, model=name, n=len(dd), events=int(dd.OS_E.sum()), **{f"p_ph_{k}": float(v) for k, v in p.items()},
                             p_ph_global=glob, min_p=float(p.min())))
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "ph_tests.csv", index=False)

    rng = np.random.default_rng(0)
    rr = []
    for c, g in d.groupby("cohort"):
        s = g[g.cns5_resolvable]
        for gr, sg in s.groupby("cns5_grade4"):
            a, b = sg[sg.hist_gbm == 1], sg[sg.hist_gbm == 0]
            if len(a) < 10 or len(b) < 10:
                rr.append(dict(cohort=c, cns5_grade="4" if gr else "2-3", n_hist_gbm=len(a), n_hist_lgg=len(b), note="fewer than 10 in a group: not estimated"))
                continue
            diff = rmst(a.OS_T, a.OS_E) - rmst(b.OS_T, b.OS_E)
            bs = []
            for _ in range(2000):
                ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
                bs.append(rmst(a.OS_T.values[ia], a.OS_E.values[ia]) - rmst(b.OS_T.values[ib], b.OS_E.values[ib]))
            rr.append(dict(cohort=c, cns5_grade="4" if gr else "2-3", n_hist_gbm=len(a), n_hist_lgg=len(b),
                           rmst_hist_gbm=rmst(a.OS_T, a.OS_E), rmst_hist_lgg=rmst(b.OS_T, b.OS_E), rmst_diff_months=diff,
                           ci95_lo=float(np.percentile(bs, 2.5)), ci95_hi=float(np.percentile(bs, 97.5)), note=""))
    Rm = pd.DataFrame(rr)
    Rm.to_csv(OUT / "rmst_hist_within_cns5.csv", index=False)
    pd.set_option("display.width", 220)
    print(P.round(3).to_string(index=False))
    print(Rm.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
