"""Revision R1: clinical analyses (reviewer comments 26, 27, 31).

C26  Survival. Cox proportional-hazards models instead of comparing raw C-indices of a binary label and continuous age:
     (a) hazard ratio of the historical GBM label adjusted for age (per 10 years), all patients and IDH-wildtype (hotspot) patients;
     (b) historical label vs WHO CNS5 label: among CNS5-resolvable patients, Cox models age + historical GBM label vs age + CNS5 grade 4
         (glioblastoma IDH-wildtype or astrocytoma IDH-mutant grade 4); C-index of each linear predictor with a 1,000-resample bootstrap
         interval of the difference, and likelihood-ratio tests of adding one label to a model with the other.
C27  WHO CNS5 conflicts split into nomenclature-only (historical GBM that is an IDH-mutant astrocytoma grade 4: same tumour, new name)
     and biologically discordant (historical LGG with molecular glioblastoma features; historical GBM that is an oligodendroglioma or
     grade 2-3 tumour), and grade upgrades by reason.
C31  Subgroups: AUC of LR(all) per subgroup (repeat-0 out-of-fold predictions) with a bootstrap interval of the between-group
     difference, and a likelihood-ratio test of a score x subgroup interaction in a logistic model (does discrimination differ?).
Usage: python tools/r1_clinical.py       Output: results/full/R1/cox_*.csv, cns5_conflict_split.csv, subgroup_interaction.csv, r1_clinical.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from recheck_verdicts import load_units  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
ADJ = ROOT / "data" / "processed" / "full" / "adjudication.csv"


def surv_frame(A: pd.DataFrame) -> pd.DataFrame:
    d = A[A.OS_T.notna() & A.OS_E.notna() & (A.OS_T > 0)].copy()
    d["age10"] = d.AGE / 10
    d["hist_gbm"] = d.y_hist.astype(int)
    cat = d.cns5_category.astype(str)
    d["cns5_resolvable"] = ~cat.str.startswith(("UNRESOLVED", "OUT OF SCOPE"))
    d["cns5_grade4"] = (cat.str.startswith("Glioblastoma") | cat.str.contains("grade 4")).astype(int)
    d["idh_wt"] = d.idh_cns5.eq("wildtype")
    return d


def cox(d: pd.DataFrame, cols: list[str]) -> CoxPHFitter:
    return CoxPHFitter(penalizer=1e-6).fit(d[["OS_T", "OS_E"] + cols], "OS_T", "OS_E")


def hr_rows(d: pd.DataFrame) -> list[dict]:
    rows = []
    for c, g in d.groupby("cohort"):
        for subset, s in (("all", g), ("IDH-wildtype", g[g.idh_wt])):
            n_lgg = int((s.hist_gbm == 0).sum())
            m = cox(s, ["hist_gbm", "age10"])
            r = m.summary.loc["hist_gbm"]
            ra = m.summary.loc["age10"]
            rows.append(dict(cohort=c, subset=subset, n=len(s), events=int(s.OS_E.sum()), n_hist_lgg=n_lgg,
                             hr_hist_gbm=float(r["exp(coef)"]), hr_lo=float(r["exp(coef) lower 95%"]), hr_hi=float(r["exp(coef) upper 95%"]),
                             p_hist=float(r["p"]), hr_age10=float(ra["exp(coef)"]), p_age=float(ra["p"]),
                             note="few historical LGG: unstable" if n_lgg < 20 else ""))
    return rows


def label_compare(d: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    rows = []
    rs = np.random.RandomState(seed)
    for c, g in d.groupby("cohort"):
        s = g[g.cns5_resolvable].reset_index(drop=True)
        mh, mc = cox(s, ["age10", "hist_gbm"]), cox(s, ["age10", "cns5_grade4"])
        mb, ma = cox(s, ["age10", "hist_gbm", "cns5_grade4"]), cox(s, ["age10"])
        lp_h, lp_c = mh.predict_partial_hazard(s).values, mc.predict_partial_hazard(s).values
        ch = concordance_index(s.OS_T, -lp_h, s.OS_E)
        cc = concordance_index(s.OS_T, -lp_c, s.OS_E)
        diffs = []
        for _ in range(n_boot):
            i = rs.randint(0, len(s), len(s))
            diffs.append(concordance_index(s.OS_T.values[i], -lp_c[i], s.OS_E.values[i]) - concordance_index(s.OS_T.values[i], -lp_h[i], s.OS_E.values[i]))
        lr_hist_given_cns5 = 2 * (mb.log_likelihood_ - mc.log_likelihood_)
        lr_cns5_given_hist = 2 * (mb.log_likelihood_ - mh.log_likelihood_)
        rows.append(dict(cohort=c, n=len(s), events=int(s.OS_E.sum()), c_age_only=concordance_index(s.OS_T, -ma.predict_partial_hazard(s).values, s.OS_E),
                         c_age_hist=ch, c_age_cns5=cc, c_diff_cns5_minus_hist=cc - ch,
                         c_diff_lo=float(np.percentile(diffs, 2.5)), c_diff_hi=float(np.percentile(diffs, 97.5)),
                         lr_add_hist_to_cns5=float(lr_hist_given_cns5), p_add_hist_to_cns5=float(chi2.sf(lr_hist_given_cns5, 1)),
                         lr_add_cns5_to_hist=float(lr_cns5_given_hist), p_add_cns5_to_hist=float(chi2.sf(lr_cns5_given_hist, 1)),
                         hr_cns5_grade4_adj=float(mb.summary.loc["cns5_grade4", "exp(coef)"]),
                         hr_hist_gbm_adj=float(mb.summary.loc["hist_gbm", "exp(coef)"])))
    return rows


def conflict_split(A: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in A.groupby("cohort"):
        cat = g.cns5_category.astype(str)
        typ = g.type_axis.astype(str)
        res_type = typ.isin(["concordant"]) | typ.str.startswith("discordant")
        nomen = (g.y_hist == 1) & cat.str.startswith("Astrocytoma, IDH-mutant, grade 4")
        bio_lgg_to_gbm = (g.y_hist == 0) & cat.str.startswith("Glioblastoma")
        bio_gbm_to_lower = (g.y_hist == 1) & (cat.str.startswith("Oligodendroglioma") | cat.str.contains("grade 2-3"))
        grd = g.grade_axis.astype(str)
        res_grade = grd.isin(["concordant"]) | grd.str.startswith("discordant")
        up = grd.eq("discordant: historical grade 2-3 -> CNS5 grade 4")
        rows.append(dict(cohort=c, type_resolvable=int(res_type.sum()), type_conflicts=int(typ.str.startswith("discordant").sum()),
                         nomenclature_only=int((nomen & typ.str.startswith("discordant")).sum()),
                         biological_lgg_to_gbm_idhwt=int((bio_lgg_to_gbm & typ.str.startswith("discordant")).sum()),
                         biological_gbm_to_lower=int((bio_gbm_to_lower & typ.str.startswith("discordant")).sum()),
                         grade_resolvable=int(res_grade.sum()), grade_upgrades=int(up.sum()),
                         upgrade_idhwt_molecular=int((up & cat.str.startswith("Glioblastoma")).sum()),
                         upgrade_idhmut_cdkn2ab=int((up & cat.str.contains("CDKN2A/B homdel")).sum()),
                         grade_downgrades=int(grd.eq("discordant: historical grade 4 -> CNS5 grade 2-3").sum())))
    t = pd.DataFrame(rows)
    t["biological_type_pct"] = 100 * (t.biological_lgg_to_gbm_idhwt + t.biological_gbm_to_lower) / t.type_resolvable
    t["nomenclature_pct"] = 100 * t.nomenclature_only / t.type_resolvable
    t["all_type_pct"] = 100 * t.type_conflicts / t.type_resolvable
    return t


def subgroups(A: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    u = load_units()
    u = u[(u.model == "LR") & (u.repeat == 0)]
    rows = []
    rs = np.random.RandomState(seed)
    for c, g in u.groupby("cohort"):
        pr = pd.DataFrame(dict(patient_id=[i for l in g.pid for i in l], y=[i for l in g.y for i in l], p=[i for l in g.p for i in l]))
        pr = pr.merge(A[A.cohort == c][["patient_id", "SEX_M", "AGE", "RACE", "idh_cns5"]], on="patient_id")
        splits = {"sex (male vs female)": pr.SEX_M == 1, "age < 40 vs >= 40": pr.AGE < 40, "age > 60 vs <= 60": pr.AGE > 60}
        if c == "TCGA":
            splits["race (non-white vs white)"] = pr.RACE.fillna(0) > 0
        for name, m in splits.items():
            a, b = pr[m], pr[~m]
            if a.y.nunique() < 2 or b.y.nunique() < 2:
                continue
            d0 = roc_auc_score(a.y, a.p) - roc_auc_score(b.y, b.p)
            bs = []
            for _ in range(n_boot):
                ia, ib = rs.randint(0, len(a), len(a)), rs.randint(0, len(b), len(b))
                ya, yb = a.y.values[ia], b.y.values[ib]
                if 0 < ya.sum() < len(ya) and 0 < yb.sum() < len(yb):
                    bs.append(roc_auc_score(ya, a.p.values[ia]) - roc_auc_score(yb, b.p.values[ib]))
            lp = np.log(np.clip(pr.p, 1e-6, 1 - 1e-6) / (1 - np.clip(pr.p, 1e-6, 1 - 1e-6)))
            X0 = np.column_stack([lp, m.astype(float)])
            X1 = np.column_stack([lp, m.astype(float), lp * m.astype(float)])
            ll = lambda X: -LogisticRegression(C=1e6, max_iter=5000).fit(X, pr.y).predict_log_proba(X)[np.arange(len(pr)), pr.y.values].sum()  # noqa: E731
            lr = 2 * (ll(X0) - ll(X1))
            rows.append(dict(cohort=c, split=name, n_a=len(a), n_b=len(b), gbm_a=int(a.y.sum()), gbm_b=int(b.y.sum()),
                             auc_a=roc_auc_score(a.y, a.p), auc_b=roc_auc_score(b.y, b.p), diff=d0,
                             diff_lo=float(np.percentile(bs, 2.5)), diff_hi=float(np.percentile(bs, 97.5)),
                             p_interaction=float(chi2.sf(max(lr, 0), 1))))
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(ADJ)
    d = surv_frame(A)
    hr = pd.DataFrame(hr_rows(d))
    hr.to_csv(OUT / "cox_hist_label_adjusted.csv", index=False)
    lc = pd.DataFrame(label_compare(d))
    lc.to_csv(OUT / "cox_hist_vs_cns5.csv", index=False)
    cs = conflict_split(A)
    cs.to_csv(OUT / "cns5_conflict_split.csv", index=False)
    sg = subgroups(A)
    sg.to_csv(OUT / "subgroup_interaction.csv", index=False)
    pd.set_option("display.width", 250)
    for t in (hr, lc, cs, sg):
        print(t.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
