"""Post hoc checks requested in the second review (all from saved per-patient out-of-fold predictions; only the baselines are refitted).

1. Baseline specification (comment 16): LR(age + IDH) refitted on the frozen 5x5 outer folds (a) unpenalised, (b) with a restricted
   cubic-type spline for age (SplineTransformer, 4 knots) plus an age x IDH interaction, unpenalised. Pipeline gains are recomputed
   against each baseline with the Nadeau-Bengio corrected interval (family mean over the 12 audited pipelines, fold by fold).
2. Label-concordant evaluation (comments 9, 47): every model's out-of-fold predictions re-scored after removing test patients whose
   historical label conflicts biologically with the rule-based CNS5 type (naming-only changes kept, as in the paper's definition).
3. Family estimand with and without P1 (comment 17).
4. IDH flags used as predictors vs the IDH status used for CNS5 labels (comment 27).
5. Unadjusted corrected-t P values per pipeline (comment 15) and S016 standard error (comment 14).
Output: results/full/R2/*.csv and r2_checks.json.  Usage: python tools/r2_reviewer_checks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer
from scipy.stats import t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recheck_verdicts import A1, FULL, PUBLISHED, REF, auc, load_units  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "full"
OUT = FULL / "R2"
OUT.mkdir(exist_ok=True)
AUDITED = PUBLISHED + A1


def nb(d, n_test, n_train, level=0.95):
    d = np.asarray(d, float)
    J = len(d)
    se = float(np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1)))
    q = t_dist.ppf(0.5 + level / 2, J - 1)
    tval = d.mean() / se
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se), float(2 * t_dist.sf(abs(tval), J - 1)), se


def fit_baselines(pat: pd.DataFrame, splits: dict) -> pd.DataFrame:
    X = pat.set_index("patient_id")
    X["IDH"] = ((X.IDH1.fillna(0) + X.IDH2.fillna(0)) > 0).astype(float)
    rows = []
    for s in splits["splits"]:
        tr, te = X.loc[s["train"]], X.loc[s["test"]]
        ytr, yte = tr.y_hist.astype(int).values, te.y_hist.astype(int).values
        # (a) unpenalised linear age + IDH1 + IDH2
        m_a = make_pipeline(StandardScaler(), LogisticRegression(penalty=None, max_iter=5000))
        cols = ["AGE", "IDH1", "IDH2"]
        m_a.fit(tr[cols].fillna(0), ytr)
        p_a = m_a.predict_proba(te[cols].fillna(0))[:, 1]
        # (b) unpenalised spline(age) + IDH + age x IDH
        def design(D):
            return pd.DataFrame({"AGE": D.AGE.values, "IDH": D.IDH.values, "AGExIDH": D.AGE.values * D.IDH.values})
        ct = ColumnTransformer([("sp", SplineTransformer(n_knots=4, degree=3, include_bias=False), ["AGE"]),
                                ("lin", StandardScaler(), ["IDH", "AGExIDH"])])
        m_b = make_pipeline(ct, LogisticRegression(penalty=None, max_iter=5000))
        m_b.fit(design(tr), ytr)
        p_b = m_b.predict_proba(design(te))[:, 1]
        for name, p in (("LR_age_IDH_unpen", p_a), ("LR_ageSpline_IDH_int", p_b)):
            lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            slope = LogisticRegression(penalty=None).fit(lp.reshape(-1, 1), yte).coef_[0, 0]
            rows.append(dict(model=name, repeat=s["repeat"], fold=s["fold"], auc=auc(yte, p), cal_slope=float(slope),
                             n_test=len(yte)))
    return pd.DataFrame(rows)


def main():
    pat = pd.read_csv(DATA / "patients.csv")
    adj = pd.read_csv(DATA / "adjudication.csv")
    u = load_units()
    res, summary = [], {}
    for cohort in ("TCGA", "MSK", "GLASS"):
        P = pat[pat.cohort == cohort]
        splits = json.loads((DATA / f"splits_{cohort}.json").read_text())
        base = fit_baselines(P, splits)
        base["cohort"] = cohort
        res.append(base)
        uc = u[u.cohort == cohort]
        fa = {(r.model, r.repeat, r.fold): auc(np.asarray(r.y, int), np.asarray(r.p, float)) for r in uc.itertuples()}
        n_test = float(base.n_test.mean())
        n_all = float(base[(base.repeat == 0) & (base.model == "LR_age_IDH_unpen")].n_test.sum())
        keys = sorted({(r, f) for (_, r, f) in fa})
        for bname in (REF, "LR_age_IDH_unpen", "LR_ageSpline_IDH_int"):
            if bname == REF:
                b = {k: fa[(REF, *k)] for k in keys}
            else:
                bb = base[base.model == bname].set_index(["repeat", "fold"]).auc
                b = {k: float(bb[k]) for k in keys}
            fam = np.array([np.mean([fa[(m, *k)] - b[k] for m in AUDITED]) for k in keys])
            fam_noP1 = np.array([np.mean([fa[(m, *k)] - b[k] for m in AUDITED if not m.startswith("P1")]) for k in keys])
            per = {m: nb([fa[(m, *k)] - b[k] for k in keys], n_test, n_all - n_test) for m in AUDITED}
            lrall = nb([fa[("LR", *k)] - b[k] for k in keys], n_test, n_all - n_test)
            summary[f"{cohort}|{bname}"] = dict(
                base_auc=float(np.mean(list(b.values()))),
                fam=nb(fam, n_test, n_all - n_test)[:3], fam_noP1=nb(fam_noP1, n_test, n_all - n_test)[:3],
                median_pipeline=float(np.median([v[0] for v in per.values()])),
                lr_all=lrall[:3],
                unadj_p={m: round(v[3], 4) for m, v in per.items()}, se={m: round(v[4], 4) for m, v in per.items()},
                cal_slope_median=(float(base[base.model == bname].cal_slope.median()) if bname != REF else None))
        # label-concordant evaluation: drop test patients with a biological type conflict
        A = adj[adj.cohort == cohort].set_index("patient_id")
        cat, typ = A.cns5_category.astype(str), A.type_axis.astype(str)
        bio = typ.str.startswith("discordant") & (((A.y_hist == 0) & cat.str.startswith("Glioblastoma")) |
                                                ((A.y_hist == 1) & (cat.str.startswith("Oligodendroglioma") | cat.str.contains("grade 2-3"))))
        drop = set(A.index[bio])
        fc = {}
        for r in uc.itertuples():
            ids = np.asarray(r.pid).astype(str)
            keep = np.array([i not in drop for i in ids])
            fc[(r.model, r.repeat, r.fold)] = auc(np.asarray(r.y, int)[keep], np.asarray(r.p, float)[keep])
        famc = np.array([np.mean([fc[(m, *k)] - fc[(REF, *k)] for m in AUDITED]) for k in keys])
        perc = [np.mean([fc[(m, *k)] - fc[(REF, *k)] for k in keys]) for m in AUDITED]
        summary[f"{cohort}|concordant"] = dict(n_dropped=len(drop), ref_auc=float(np.mean([fc[(REF, *k)] for k in keys])),
                                               fam=nb(famc, n_test, n_all - n_test)[:3], median_pipeline=float(np.median(perc)),
                                               lr_all=nb([fc[("LR", *k)] - fc[(REF, *k)] for k in keys], n_test, n_all - n_test)[:3])
        # IDH cross-tab: predictor flags vs CNS5 IDH status
        flag = (P.IDH1.fillna(0) + P.IDH2.fillna(0)) > 0
        summary[f"{cohort}|idh_xtab"] = pd.crosstab(flag.map({True: "flag_mut", False: "flag_wt"}),
                                                    P.idh_cns5.fillna("NA")).to_dict()
    pd.concat(res).to_csv(OUT / "baseline_refits_folds.csv", index=False)
    (OUT / "r2_checks.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ selection-test sensitivity and LaTeX macros
def selection_sensitivity() -> dict:
    from r1_selection_test import mid_u, test_set
    L = pd.read_csv(FULL / "S5" / "split_lottery_accs.csv")
    L = L[~L.pipeline.str.startswith("P1")]
    E = pd.read_csv(FULL / "R1" / "pipelines_exact_lottery.csv")
    sub = {"P4_LASSO_XGBoost": E[E.pipeline == "P4_exact"].acc.values, "P2_GAM": E[E.pipeline == "P2_pygam"].acc.values}

    def p_at(d, exact=False, p4=None):
        us = []
        for p, g in L.groupby("pipeline"):
            x = sub[p] if exact and p in sub else g.acc.values
            r = p4 if (p4 is not None and p.startswith("P4")) else g.reported.iloc[0]
            us.append(mid_u(x + d, r))
        return test_set(us)["p_exact"]

    grid = np.round(np.arange(0, 0.0401, 0.0005), 4)
    tip = {k: float(next(d for d in grid if p_at(d, exact=k == "exact") > 0.05)) for k in ("approx", "exact")}
    return dict(p_exact_lotteries=p_at(0, exact=True), p_p4_lr_headline=p_at(0, p4=0.8809), tipping=tip)


def write_macros():
    d = json.loads((OUT / "r2_checks.json").read_text())
    s = selection_sensitivity()
    d["selection_sensitivity"] = s
    h = pd.read_csv(FULL / "R1" / "h2_all_repeats.csv")
    a = h[(h.cohort == "TCGA") & (h.family == "audited")]
    d["joint_power_independent"] = float(np.prod(a["power0_0.02"]))
    (OUT / "r2_checks.json").write_text(json.dumps(d, indent=1))

    def sg(x):
        return ("$+$" if x >= 0.0005 else ("$-$" if x <= -0.0005 else "")) + f"{abs(x):.3f}"

    N = {}
    for c, C in (("TCGA", "Tcga"), ("MSK", "Msk"), ("GLASS", "Glass")):
        u, sp, cc = d[f"{c}|LR_age_IDH_unpen"], d[f"{c}|LR_ageSpline_IDH_int"], d[f"{c}|concordant"]
        N[f"RUnpenAuc{C}"] = f"{u['base_auc']:.3f}"
        N[f"RUnpenSlope{C}"] = f"{u['cal_slope_median']:.2f}"
        N[f"RUnpenFam{C}"], N[f"RUnpenFamLo{C}"], N[f"RUnpenFamHi{C}"] = (sg(x) for x in u["fam"])
        N[f"RSplAuc{C}"] = f"{sp['base_auc']:.3f}"
        N[f"RSplFam{C}"], N[f"RSplFamLo{C}"], N[f"RSplFamHi{C}"] = (sg(x) for x in sp["fam"])
        N[f"RConcDrop{C}"] = str(cc["n_dropped"])
        N[f"RConcRef{C}"] = f"{cc['ref_auc']:.3f}"
        N[f"RConcFam{C}"], N[f"RConcFamLo{C}"], N[f"RConcFamHi{C}"] = (sg(x) for x in cc["fam"])
        N[f"RConcLrAll{C}"] = sg(cc["lr_all"][0])
        r = d[f"{c}|LR_age_IDH"]
        N[f"RNoPOne{C}"], N[f"RNoPOneLo{C}"], N[f"RNoPOneHi{C}"] = (sg(x) for x in r["fam_noP1"])
    t = d["TCGA|LR_age_IDH"]
    N["RUnadjSigTcga"] = str(sum(v < 0.05 for v in t["unadj_p"].values()))
    N["RUnadjMinTcga"] = f"{min(t['unadj_p'].values()):.3f}"
    N["RSeSzero"] = f"{t['se']['A1_S016_VQC']:.3f}"
    others = [v for k, v in t["se"].items() if k != "A1_S016_VQC"]
    N["RSeLo"], N["RSeHi"] = f"{min(others):.3f}", f"{max(others):.3f}"
    N["RJointPow"] = f"{d['joint_power_independent']:.3f}"
    N["RSelPExact"] = f"{s['p_exact_lotteries']:.3f}"
    N["RSelPFourLr"] = f"{s['p_p4_lr_headline']:.3f}"
    N["RSelTipApprox"] = f"{s['tipping']['approx']:.3f}"
    N["RSelTipExact"] = f"{s['tipping']['exact']:.3f}"
    for c, C in (("TCGA", "Tcga"), ("GLASS", "Glass")):
        x = d[f"{c}|idh_xtab"]
        N[f"RIdhMutNoFlag{C}"] = str(x.get("mutant", {}).get("flag_wt", 0))
        N[f"RIdhWtFlag{C}"] = str(x.get("wildtype", {}).get("flag_mut", 0))
    N["RIdhNaTcga"] = str(sum(d["TCGA|idh_xtab"].get("NA", {}).values()))
    ph = pd.read_csv(FULL / "R1" / "ph_tests.csv")
    N["RPhHistMin"] = f"{ph.p_ph_hist_gbm.min():.3f}"
    N["RPhHistMinWhere"] = ph.loc[ph.p_ph_hist_gbm.idxmin(), "cohort"]
    N["RPhCnsGlass"] = f"{ph[(ph.cohort == 'GLASS') & (ph.model == 'age + CNS5 grade')].p_ph_cns5_grade4.iloc[0]:.3f}"
    N["RPhCnsTcga"] = f"{ph[(ph.cohort == 'TCGA') & (ph.model == 'age + CNS5 grade')].p_ph_cns5_grade4.iloc[0]:.3f}"
    N["RPhCnsFullMin"] = f"{ph[ph.model == 'age + historical + CNS5 grade'].p_ph_cns5_grade4.min():.2f}"
    N["RPhHistFullMin"] = f"{ph[ph.model == 'age + historical + CNS5 grade'].p_ph_hist_gbm.min():.2f}"
    N["RPhAgeMax"] = f"{ph[ph.cohort.isin(['TCGA', 'MSK']) & ~ph.model.str.startswith('IDH')].p_ph_age10.max():.3f}"
    tex = "% Generated by tools/r2_reviewer_checks.py from results/full/R2; do not edit by hand.\n" + "".join(
        f"\\newcommand{{\\N{k}}}{{{v}}}\n" for k, v in N.items())
    (ROOT / "paper_build" / "manuscript" / "numbers_r2.tex").write_text(tex)
    print(tex)


def write_si_table():
    d = json.loads((OUT / "r2_checks.json").read_text())
    sys.path.insert(0, str(ROOT / "paper_build" / "manuscript"))
    import make_tables as mt

    def ci(v):
        f = lambda x: (f"{x:+.3f}" if abs(x) >= 0.0005 else "0.000").replace("-", "$-$")  # noqa: E731
        return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"
    rows = []
    spec = [("Tuned ridge (primary)", "LR_age_IDH"), ("Unpenalised", "LR_age_IDH_unpen"),
            ("Spline(age) + IDH + age $\\times$ IDH, unpenalised", "LR_ageSpline_IDH_int"),
            ("Tuned ridge; label-concordant test patients", "concordant")]
    for c in ("TCGA", "MSK", "GLASS"):
        for k, (lab, key) in enumerate(spec):
            x = d[f"{c}|{key}"]
            rows.append([c if k == 0 else "", lab, f"{x.get('base_auc', x.get('ref_auc')):.3f}", ci(x["fam"]), ci(x["lr_all"])])
        rows.append(["", "Tuned ridge; family without P1", "", ci(d[f"{c}|LR_age_IDH"]["fam_noP1"]), ""])
    note = ("Post hoc. Baseline AUC: mean of the 25 per-fold AUCs. Family: per fold, the mean difference of the 12 audited pipelines from "
            "the baseline, then the mean over folds with a 95\\% Nadeau--Bengio interval; LR (all), logistic regression on all predictors. "
            "Unpenalised baselines were refitted on the frozen outer folds without tuning (median calibration slope "
            f"{d['TCGA|LR_age_IDH_unpen']['cal_slope_median']:.2f}, {d['MSK|LR_age_IDH_unpen']['cal_slope_median']:.2f} and "
            f"{d['GLASS|LR_age_IDH_unpen']['cal_slope_median']:.2f}); the spline has four knots. Label-concordant: test patients whose historical "
            f"label conflicts biologically with the rule-based CNS5 type removed ({d['TCGA|concordant']['n_dropped']}, "
            f"{d['MSK|concordant']['n_dropped']} and {d['GLASS|concordant']['n_dropped']} patients); models were trained on all labels.")
    old = mt.OUT
    mt.OUT = ROOT / "paper_build" / "manuscript" / "tables_si"
    try:
        mt.write("ST_r2checks.tex", "Baseline specification, label-concordant evaluation and the pipeline family without P1: gain of the 12 audited "
                 "pipelines over the baseline.", "stab:r2checks",
                 ["Cohort", "LR(age + IDH) baseline / evaluation set", "Baseline AUC", "12 pipelines $\\Delta$ [95\\% CI]",
                  "LR (all) $\\Delta$ [95\\% CI]"], rows, "lp{3.6cm}ccc", note=note, colsep="3pt")
    finally:
        mt.OUT = old


def write_exact_table():
    """Exact vs approximate re-implementations of P2 and P4 (TCGA, 25 frozen folds; lottery of 1,000 stratified 80/20 splits)."""
    sys.path.insert(0, str(ROOT / "paper_build" / "manuscript"))
    import make_tables as mt
    from r1_selection_test import mid_u
    E = pd.read_csv(FULL / "R1" / "pipelines_exact_folds.csv")
    EL = pd.read_csv(FULL / "R1" / "pipelines_exact_lottery.csv")
    L = pd.read_csv(FULL / "S5" / "split_lottery_accs.csv")
    u = load_units()
    u = u[u.cohort == "TCGA"]
    fa = {(r.model, r.repeat, r.fold): auc(np.asarray(r.y, int), np.asarray(r.p, float)) for r in u.itertuples()}
    keys = sorted({(r, f) for (_, r, f) in fa})
    rows = []
    for lab, approx, exact, desc in (("P2", "P2_GAM", "P2_pygam", "EBM", ), ("P4", "P4_LASSO_XGBoost", "P4_exact", "L1 selector")):
        ex = E[E.model == exact].set_index(["repeat", "fold"])
        d_ap = nb([fa[(approx, *k)] - fa[(REF, *k)] for k in keys], 168, 671, 0.90)
        d_ex = nb([float(ex.loc[k, "auc"]) - fa[(REF, *k)] for k in keys], 168, 671, 0.90)
        rep = float(L[L.pipeline == approx].reported.iloc[0])
        pa = 100 * mid_u(L[L.pipeline == approx].acc.values, rep)
        pe = 100 * mid_u(EL[EL.pipeline == exact].acc.values, rep)
        f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]".replace("-", "$-$")  # noqa: E731
        rows.append([lab, f"{rep:.3f}", desc, f"{np.mean([fa[(approx, *k)] for k in keys]):.3f}", f(d_ap), f"{pa:.1f}",
                     f"{ex.auc.mean():.3f}", f(d_ex), f"{pe:.1f}"])
    old = mt.OUT
    mt.OUT = ROOT / "paper_build" / "manuscript" / "tables_si"
    try:
        mt.write("ST_exact.tex", "Approximate and exact re-implementations of P2 and P4 on TCGA: mean AUC over the 25 frozen outer folds, "
                 "difference from LR(age + IDH) with its 90\\% Nadeau--Bengio interval, and the percentile of the published accuracy in "
                 "each implementation's 1,000-split lottery.", "stab:exact",
                 ["Pipeline", "Publ. acc.", "Approx. model", "\\shortstack{Approx.\\\\{}AUC}", "$\\Delta$ [90\\% CI]", "Pctl.", "\\shortstack{Exact\\\\{}AUC}", "$\\Delta$ [90\\% CI]", "Pctl."],
                 rows, "lcp{1.5cm}cccccc", colsep="1.2pt", star=True,
                 note="Exact P2: spline generalised additive model (pyGAM) with the paper's mRMR step; exact P4: Boruta $\\cap$ cross-validated LASSO "
                      "$\\cap$ XGBoost-SHAP selection inside each training fold. Exact P4 scores lower than its approximation, so the published P4 accuracy "
                      "sits higher in its lottery; P2 changes little. The main analyses use the pre-specified approximations.")
    finally:
        mt.OUT = old


if __name__ == "__main__":
    write_macros()
    write_si_table()
    write_exact_table()
