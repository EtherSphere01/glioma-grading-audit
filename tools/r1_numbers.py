"""Write every headline number of the manuscript as a LaTeX macro, read directly from the result files (second review, comment 23).

The abstract, Results and Discussion use these macros instead of typed numbers, so the prose cannot drift from the tables.
Output: paper_build/manuscript/numbers_auto.tex (\\newcommand{\\N<Name>}{value}); a check (tests/test_numbers.py) rebuilds it and
fails if the committed file differs.
Usage: python tools/r1_numbers.py [--check]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / "results" / "full" / "R1"
OUT = ROOT / "paper_build" / "manuscript" / "numbers_auto.tex"
PIPES = ["P1_stacking_GB_LR", "P2_GAM", "P3_RFE_SMOTE_voting", "P4_LASSO_XGBoost", "P5_LightGBM", "P6_oversampling_ensemble", "P7_XGBoost",
         "P8_voting_FS_ensemble", "A1_S045_weighted_FS_SVM", "A1_S080_LR", "A1_S002_gated_fusion", "A1_S016_VQC"]


def f(x, d=3, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if not sign else s.replace("-", "$-$").replace("+", "$+$")


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def build() -> dict:
    N = {}
    # ---- H2 on all 25 folds
    h = pd.read_csv(R1 / "h2_all_repeats.csv")
    a = h[h.family == "audited"]
    for c in ("TCGA", "MSK", "GLASS"):
        x = a[a.cohort == c]
        k = c.capitalize()
        N[f"HtwoMed{k}"] = f(x.d_fold_mean.median(), 3, True)
        N[f"HtwoMin{k}"] = f(x.d_fold_mean.min(), 3, True)
        N[f"HtwoMax{k}"] = f(x.d_fold_mean.max(), 3, True)
        N[f"HtwoHolmMin{k}"] = f(x.p_holm_family.min(), 2)
        N[f"HtwoEqTwo{k}"] = str(int(x["equiv_0.02"].sum()))
        N[f"HtwoEqThree{k}"] = str(int(x["equiv_0.03"].sum()))
    t = a[a.cohort == "TCGA"]
    pw = t["power0_0.02"]
    N["HtwoPowLo"] = f(pw[pw > 0.2].min(), 2)
    N["HtwoPowHi"] = f(pw.max(), 2)
    N["HtwoPowSzero"] = f(t[t.model == "A1_S016_VQC"]["power0_0.02"].iloc[0], 2)
    N["HtwoRopeLo"] = f(t["bayes_rope_0.02"].min(), 2)
    N["HtwoRopeHi"] = f(t["bayes_rope_0.02"].max(), 2)
    N["HtwoPooledMed"] = f(t.d_pooled_r0.median(), 3, True)
    N["HtwoFoldsBetterPOne"] = str(int(t[t.model == "P1_stacking_GB_LR"].folds_better.iloc[0]))
    v1 = pd.concat([pd.read_csv(ROOT / "results/full/S6/tables/M-T4b_tests_vs_LR_age_IDH.csv"),
                    pd.read_csv(ROOT / "results/full/S6/tables/S-T21_A1_vs_LR_age_IDH.csv").rename(columns={"equivalent": "equivalent_within_margin"})])
    v1 = v1[(v1.cohort == "TCGA") & v1.model.isin(PIPES)].drop_duplicates("model")
    N["HtwoPooledEq"] = str(int(v1.equivalent_within_margin.astype(bool).sum()))
    ft = pd.read_csv(R1 / "fold_auc_brier.csv")
    m = ft.groupby(["cohort", "model"]).auc.mean()
    N["AucRefTcga"], N["AucRefMsk"], N["AucRefGlass"] = (f(m[(c, "LR_age_IDH")]) for c in ("TCGA", "MSK", "GLASS"))
    pm = m.loc["TCGA"].reindex(PIPES)
    N["AucPipeMinTcga"], N["AucPipeMaxTcga"] = f(pm.min()), f(pm.max())
    N["AucTabpfnTcga"] = f(m[("TCGA", "TabPFNv2")])
    # family-level estimate (second review, comment 2): per fold, the mean difference over the 12 pipelines, then a Nadeau-Bengio 95%
    # interval over the 25 folds (accounts for the correlation between pipelines evaluated on the same folds); LR(all) vs LR(age + IDH)
    sys.path.insert(0, str(ROOT / "tools"))
    from r1_stats import nb
    for c in ("TCGA", "MSK"):
        w = ft[ft.cohort == c].pivot_table(index=["repeat", "fold"], columns="model", values="auc")
        n_te = {"TCGA": 839, "MSK": 594}[c] / 5
        n_tr = {"TCGA": 839, "MSK": 594}[c] - n_te
        k = c.capitalize()
        for lab, cols in (("Fam", PIPES), ("FamNoExc", [x for x in PIPES if x not in ("P1_stacking_GB_LR", "P2_GAM", "P5_LightGBM")])):
            d = w[cols].sub(w["LR_age_IDH"], axis=0).mean(axis=1).to_numpy()
            mu, lo, hi, pv, _ = nb(d, n_te, n_tr, 0.95)
            N[f"{lab}{k}"], N[f"{lab}Lo{k}"], N[f"{lab}Hi{k}"], N[f"{lab}P{k}"] = f(mu, 3, True), f(lo, 3, True), f(hi, 3, True), f(pv, 3)
        d = (w["LR"] - w["LR_age_IDH"]).to_numpy()
        mu, lo, hi, pv, _ = nb(d, n_te, n_tr, 0.95)
        N[f"LrAll{k}"], N[f"LrAllLo{k}"], N[f"LrAllHi{k}"], N[f"LrAllP{k}"] = f(mu, 3, True), f(lo, 3, True), f(hi, 3, True), f(pv, 3)
    x = a[(a.cohort == "TCGA") & ~a.model.isin(["P1_stacking_GB_LR", "P2_GAM", "P5_LightGBM"])]
    N["HtwoMedNoExc"] = f(x.d_fold_mean.median(), 3, True)
    # ---- headline gap
    G = pd.read_csv(R1 / "gap_headline.csv")
    hd = G[G.headline]
    cvh = hd[hd.proto == "cross-validation"]
    N["GapCvMaxAbs"] = f(cvh.gap_reported_minus_fair.abs().max())
    N["GapCvN"] = str(cvh.pipeline.nunique())
    s16 = G[(G.pipeline == "A1_S016_VQC") & ~G.headline].gap_reported_minus_fair.iloc[0]
    N["GapSixteenCv"] = f(s16, 3, True)
    sa = hd[(hd.proto == "single split") & (hd.metric == "acc")].gap_reported_minus_fair
    N["GapSingleAccMed"], N["GapSingleAccN"] = f(sa.median(), 3, True), str(len(sa))
    ca = hd[(hd.proto == "cross-validation") & (hd.metric == "acc")].gap_reported_minus_fair
    N["GapCvAccMed"], N["GapCvAccN"] = f(ca.median(), 3, True), str(len(ca))
    su = hd[(hd.proto == "single split") & (hd.metric == "auc")].gap_reported_minus_fair
    cu = hd[(hd.proto == "cross-validation") & (hd.metric == "auc")].gap_reported_minus_fair
    N["GapSingleAucMed"], N["GapSingleAucN"] = f(su.median(), 3, True), str(len(su))
    N["GapCvAucMed"], N["GapCvAucN"] = f(cu.median(), 3, True), str(len(cu))
    # ---- selection test
    S = pd.read_csv(R1 / "selection_test_sets.csv").set_index("set")
    conf, allf = S.loc["A_own_lottery_without_P1"], S.loc["A_own_lottery_all5"]
    N["SelP"], N["SelK"], N["SelKlo"], N["SelKhi"] = f(conf.p_exact, 3), f(conf.k_hat, 1), f(conf.k_lo, 1), f(conf.k_hi, 1)
    N["SelPall"], N["SelKall"] = f(allf.p_exact, 3), f(allf.k_hat, 1)
    N["SelPcv"] = f(S.loc["C_cv_control_reference_lottery"].p_exact, 2)
    N["SelPksB"] = f(S.loc["B_single_split_reference_lottery"].ks_p, 3)
    N["SelPexB"] = f(S.loc["B_single_split_reference_lottery"].p_exact, 2)
    j = json.loads((R1 / "selection_test.json").read_text())["correlated_attempts"]
    N["SelCorr"] = f(j["mean_between_pipeline_correlation"], 2)
    C = pd.DataFrame(j["table"]).set_index("m")
    N["SelGainSame"], N["SelGainIndep"] = f(C.loc[4, "gain_best_of_m_models_same_split"], 3), f(C.loc[4, "gain_best_of_m_independent_splits"], 3)
    sel = pd.read_csv(R1 / "gap_selection_model.csv").set_index("pipeline")
    N["PctlLo"] = f(sel.drop("P1_stacking_GB_LR").percentile.min(), 1)
    N["PctlHi"] = f(sel.drop("P1_stacking_GB_LR").percentile.max(), 1)
    N["KLo"] = str(int(sel.drop("P1_stacking_GB_LR").implied_k_expected_max.min()))
    N["KHi"] = str(int(sel.drop("P1_stacking_GB_LR").implied_k_expected_max.max()))
    N["KPone"] = str(int(sel.loc["P1_stacking_GB_LR", "implied_k_expected_max"]))
    # ---- P1 grid
    g = json.loads((R1 / "p1_split_grid.json").read_text())
    N["PgridN"], N["PgridMin"], N["PgridMax"], N["PgridMed"] = str(g["n_configurations"]), f(g["acc_min"]), f(g["acc_max"]), f(g["acc_median"])
    # ---- project confound
    P = json.loads((R1 / "project_confound.json").read_text())
    for r in P["h2_within_idh_wildtype"]:
        k = r["cohort"].capitalize()
        N[f"IdhwtD{k}"], N[f"IdhwtLo{k}"], N[f"IdhwtHi{k}"] = f(r["delta"], 3, True), f(r["ci90"][0], 3, True), f(r["ci90"][1], 3, True)
        N[f"IdhwtN{k}"] = str(r["n"])
    L = P["leave_site_out"]
    N["LsoAuc"], N["LsoLo"], N["LsoHi"], N["LsoRand"] = f(L["auc_leave_site_out"]), f(L["ci95_leave_site_out"][0]), f(L["ci95_leave_site_out"][1]), f(L["auc_random_cv"])
    N["LsoDiff"], N["LsoDiffLo"], N["LsoDiffHi"] = f(L["difference"], 3, True), f(L["ci95_difference"][0], 3, True), f(L["ci95_difference"][1], 3, True)
    N["LsoSites"] = str(L["n_sites"])
    b = [r for r in P["burden_by_project_within_idh"] if r["idh"] == "wildtype" and r["variable"] == "mut_count"][0]
    N["MutLgg"], N["MutGbm"] = f"{b['median_lgg']:.0f}", f"{b['median_gbm']:.0f}"
    eg = {r["project"]: r for r in P["flag_agreement_by_project"] if r["gene"] == "EGFR"}
    N["EgfrPpvLgg"], N["EgfrPpvGbm"] = f(eg["TCGA-LGG"]["share_uci_pos_confirmed"], 2), f(eg["TCGA-GBM"]["share_uci_pos_confirmed"], 2)
    N["EgfrSensLgg"], N["EgfrSensGbm"] = f(eg["TCGA-LGG"]["uci_sensitivity_vs_joint"], 2), f(eg["TCGA-GBM"]["uci_sensitivity_vs_joint"], 2)
    # ---- CNS5
    cs = pd.read_csv(R1 / "cns5_conflict_split.csv").set_index("cohort")
    for c in ("TCGA", "MSK", "GLASS"):
        k = c.capitalize()
        r = cs.loc[c]
        N[f"TypeConf{k}"] = f"{int(r.type_conflicts)}/{int(r.type_resolvable)}"
        N[f"TypeConfPct{k}"] = f(r.all_type_pct, 1)
        N[f"Naming{k}"] = str(int(r.nomenclature_only))
        N[f"BioPct{k}"] = f(r.biological_type_pct, 1)
        N[f"GradeUp{k}"] = f"{int(r.grade_upgrades)}/{int(r.grade_resolvable)}"
        N[f"GradeDown{k}"] = str(int(r.grade_downgrades))
    cm = pd.read_csv(R1 / "cns5_common_markers.csv")
    cm = cm[cm.rule_set.str.startswith("common")].set_index("cohort")
    for c in ("TCGA", "MSK", "GLASS"):
        N[f"BioCommon{c.capitalize()}"] = f(cm.loc[c, "biological_pct"], 1)
    N["UpIdhwtTcga"] = str(int(cs.loc["TCGA", "upgrade_idhwt_molecular"]))
    N["UpCdknTcga"] = str(int(cs.loc["TCGA", "upgrade_idhmut_cdkn2ab"]))
    # ---- survival
    cx = pd.read_csv(R1 / "cox_hist_vs_cns5.csv").set_index("cohort")
    for c in ("TCGA", "MSK", "GLASS"):
        k = c.capitalize()
        N[f"LrAddCnsFive{k}"] = f(cx.loc[c, "lr_add_cns5_to_hist"], 1)
        N[f"LrAddHist{k}"] = f(cx.loc[c, "lr_add_hist_to_cns5"], 1)
        N[f"PAddHist{k}"] = f(cx.loc[c, "p_add_hist_to_cns5"], 2)
    rm = pd.read_csv(R1 / "rmst_hist_within_cns5.csv")
    rm = rm[rm.rmst_diff_months.notna()].set_index("cohort")
    for c in rm.index:
        k = c.capitalize()
        N[f"Rmst{k}"], N[f"RmstLo{k}"], N[f"RmstHi{k}"] = f(rm.loc[c, "rmst_diff_months"], 1, True), f(rm.loc[c, "ci95_lo"], 1, True), f(rm.loc[c, "ci95_hi"], 1, True)
    ph = pd.read_csv(R1 / "ph_tests.csv")
    comb = ph[ph.model == "age + historical + CNS5 grade"]
    N["PhHistMin"] = f(comb.p_ph_hist_gbm.min(), 2)
    # ---- attribution
    D = json.loads((R1 / "attr_decomposition_summary.json").read_text())
    t = D["TCGA_shap"]
    N["AttrUnstTcga"], N["AttrNonIdhTcga"] = str(t["n_unstable20_nearequal_cv"]), str(t["n_non_idh"])
    N["AttrUnstMsk"], N["AttrUnstGlass"] = str(D["MSK_shap"]["n_unstable20_nearequal_cv"]), str(D["GLASS_shap"]["n_unstable20_nearequal_cv"])
    N["AttrDisSplit"], N["AttrDisFam"], N["AttrDisSeed"] = pct(t["mean_disagree_across_splits"]), pct(t["mean_disagree_families_same_split"]), pct(t["mean_disagree_seeds"])
    sh = t["mean_shares_unstable_genes"]
    N["AttrShSplit"], N["AttrShFam"], N["AttrShInt"], N["AttrShSeed"] = (f"{100 * sh[k]:.0f}" for k in ("split", "family", "split_x_family", "seed"))
    # ---- H3
    H = pd.read_csv(ROOT / "results/full/H3_SENSITIVITY/h3_summary_foldmean.csv").set_index(["cohort", "model", "practice"])
    r = H.loc[("TCGA", "RF", "smote_resampled")]
    N["HthreeResTcga"], N["HthreeResLo"], N["HthreeResHi"] = f(r.delta_mean, 3, True), f(r.ci95_lo, 3, True), f(r.ci95_hi, 3, True)
    N["HthreeResSeeds"] = str(int(r.seeds_above_0_01))
    N["HthreeRealTcga"] = f(H.loc[("TCGA", "RF", "smote_real")].delta_mean, 3, True)
    sub = H.reset_index()
    N["HthreeResMed"] = f(sub[sub.practice == "smote_resampled"].delta_mean.median(), 3, True)
    N["HthreeResMax"] = f(sub[sub.practice == "smote_resampled"].delta_mean.max(), 3, True)
    N["HthreeRealMed"] = f(sub[sub.practice == "smote_real"].delta_mean.median(), 3, True)
    N["HthreeRealMin"] = f(sub[sub.practice == "smote_real"].delta_mean.min(), 3, True)
    N["HthreeRealMax"] = f(sub[sub.practice == "smote_real"].delta_mean.max(), 3, True)
    # ---- CGGA
    Cg = pd.read_csv(R1 / "cgga_h2.csv")
    au = Cg[Cg.audited]
    N["CggaMed"], N["CggaMin"], N["CggaMax"] = f(au.d_auc.median(), 3, True), f(au.d_auc.min(), 3, True), f(au.d_auc.max(), 3, True)
    # ---- benchmarks
    bs = pd.read_csv(R1 / "bench_summary.csv")
    two = bs[bs.model == "LR_2var"].set_index("dataset").d_auc
    N["TwoVarWdbc"], N["TwoVarPima"], N["TwoVarHeart"] = (f(-two[d], 3) for d in ("wdbc", "pima", "heart"))
    V = json.loads((R1 / "bench_versions_summary.json").read_text())
    N["HeartAltShare"], N["HeartAltN"] = f"{100 * V['heart']['altered/other version']['share_above']:.0f}", str(V["heart"]["altered/other version"]["n"])
    N["HeartCanShare"], N["HeartCanN"] = f"{100 * V['heart']['canonical stated']['share_above']:.0f}", str(V["heart"]["canonical stated"]["n"])
    N["PimaCanShare"], N["PimaCanN"] = f"{100 * V['pima']['canonical stated']['share_above']:.0f}", str(V["pima"]["canonical stated"]["n"])
    # ---- transport
    tr = pd.read_csv(R1 / "transport_r1.csv")
    tr = tr[tr.feature_set == "shared_17genes"]
    N["TrIntLo"], N["TrIntHi"] = f(tr.cal_intercept.min(), 2), f(tr.cal_intercept.max(), 2)
    N["TrRecalLo"], N["TrRecalHi"] = f(tr.recal_cal_slope.min(), 2), f(tr.recal_cal_slope.max(), 2)
    sg = pd.read_csv(R1 / "attr_sign_summary.csv")
    sg = sg[(sg.cohort == "TCGA") & (sg.measure == "shap") & ~sg.gene.isin(["IDH1", "IDH2"])]
    N["AttrUnstPreTcga"] = str(int(sg.unstable_between_20.astype(str).eq("True").sum()))   # pre-specified rule: near-equal on each split
    ne = json.loads((R1 / "attr_decomposition_summary.json").read_text())["near_equal_on_cv"]
    ar = pd.read_csv(R1 / "attr_runs.csv")
    ab = ar[(ar.kind == "between") & (ar.cohort == "TCGA") & ar.model.isin(ne["TCGA"]["families"])]
    N["AttrAstroLo"], N["AttrAstroHi"] = f(ab["grp_astrocytoma markers"].min(), 3), f(ab["grp_astrocytoma markers"].max(), 3)
    bu = pd.read_csv(R1 / "budget200_summary.csv")
    N["BudgetMin"], N["BudgetMax"], N["BudgetN"] = f(bu["diff"].min(), 3, True), f(bu["diff"].max(), 3, True), str(len(bu))
    # ---- second-review analyses run after the R2 Kaggle run (site-grouped CV, max-T, leakage variants, attribution benchmark,
    #      age-adjusted survival, paired transport intervals)
    R2 = ROOT / "results" / "full" / "R2"
    SV = pd.read_csv(ROOT / "results" / "full" / "R2_SITE" / "site_vs_random.csv").set_index("model")
    pp = SV.loc[PIPES]
    N["SiteMedGain"], N["SiteMedGainRand"] = f(pp.gain_vs_LR_age_IDH_site.median(), 3, True), f(pp.gain_vs_LR_age_IDH_random.median(), 3, True)
    N["SiteDropMax"] = f(-SV.auc_site_minus_random.drop("A1_S016_VQC").min(), 3)
    N["SiteDropN"] = str(int((SV.auc_site_minus_random < 0).sum()))
    N["SiteDropSixteen"] = f(-SV.loc["A1_S016_VQC", "auc_site_minus_random"], 3)
    N["SiteRefSite"], N["SiteRefRand"] = f(SV.loc["LR_age_IDH", "auc_pooled_mean_site"], 3), f(SV.loc["LR_age_IDH", "auc_pooled_mean_random"], 3)
    N["SiteLrAll"], N["SiteLrAllLo"], N["SiteLrAllHi"] = (f(SV.loc["LR", c], 3, True) for c in ("gain_vs_LR_age_IDH_site", "ci95_lo_site", "ci95_hi_site"))
    N["SiteLrAllRand"] = f(SV.loc["LR", "gain_vs_LR_age_IDH_random"], 3, True)
    N["SiteEqTwo"] = str(int(pp["equiv_0.02_site"].sum()))
    N["SitePosCi"] = str(int((pp.ci95_lo_site > 0).sum()))
    N["SiteSixteen"], N["SiteSixteenLo"], N["SiteSixteenHi"] = (f(SV.loc["A1_S016_VQC", c], 3, True) for c in ("gain_vs_LR_age_IDH_site", "ci95_lo_site", "ci95_hi_site"))
    M = pd.read_csv(R2 / "maxt.csv")
    for c, k in (("TCGA", "Tcga"), ("MSK", "Msk"), ("GLASS", "Glass")):
        m = M[M.cohort == c]
        N[f"MaxtCrit{k}"] = f(m.t_crit_maxt.iloc[0], 2)
        N[f"MaxtSig{k}"] = str(int((m.p_fwer_maxt < 0.05).sum()))
        N[f"MaxtCorr{k}"] = f(m.mean_corr_between_pipelines.iloc[0], 2)
    N["MaxtTcrit"] = f(M.t_crit_marginal.iloc[0], 2)
    N["MaxtPTwoTcga"] = f(M[(M.cohort == "TCGA") & (M.model == "P2_GAM")].p_fwer_maxt.iloc[0], 3)
    N["MaxtPminMsk"] = f(M[M.cohort == "MSK"].p_fwer_maxt.min(), 3)
    V2 = pd.read_csv(R2 / "leak_variants_summary.csv")
    t = V2[(V2.cohort == "TCGA") & (V2.signal == "real")]
    real = t[t.practice.str.endswith(" real") & ~t.practice.str.startswith("selection")]
    res = t[t.practice.str.endswith("resampled")]
    N["LvRealMin"], N["LvRealMax"] = f(real.delta_mean.min(), 3, True), f(real.delta_mean.max(), 3, True)
    N["LvResMin"], N["LvResMax"] = f(res.delta_mean.min(), 3, True), f(res.delta_mean.max(), 3, True)
    nc = real[real.practice.isin(["SMOTE-NC real", "SMOTEN real"])]
    N["LvNcMin"], N["LvNcMax"] = f(nc.delta_mean.min(), 3, True), f(nc.delta_mean.max(), 3, True)
    sm = real[real.practice == "SMOTE real"]
    N["LvSmMin"], N["LvSmMax"] = f(sm.delta_mean.min(), 3, True), f(sm.delta_mean.max(), 3, True)
    pm = V2[(V2.cohort == "TCGA") & (V2.signal == "permuted") & V2.practice.str.endswith(" real") & V2.model.isin(["RF", "HistGB"])]
    pm = pm[~pm.practice.str.startswith("selection")]
    N["LvPermRealMin"], N["LvPermRealMax"] = f(pm.delta_mean.min(), 3, True), f(pm.delta_mean.max(), 3, True)
    pr = V2[(V2.cohort == "TCGA") & (V2.signal == "permuted") & V2.practice.str.endswith("resampled") & V2.model.isin(["RF", "HistGB"])]
    N["LvPermResMax"] = f(pr.delta_mean.max(), 3, True)
    sel = t[t.practice.str.startswith("selection")]
    N["LvSelMax"] = f(sel.delta_mean.abs().max(), 3)
    AB = json.loads((R2 / "attr_boot_lr_summary.json").read_text())
    N["AbBothTcga"], N["AbFamTcga"] = str(len(AB["TCGA"]["both"])), str(len(AB["TCGA"]["unstable_families"]))
    N["AbBootTcga"] = str(len(AB["TCGA"]["unstable_bootstrap_lr"]))
    N["AbBothMsk"], N["AbFamMsk"] = str(len(AB["MSK"]["both"])), str(len(AB["MSK"]["unstable_families"]))
    N["AbBothGlass"], N["AbFamGlass"] = str(len(AB["GLASS"]["both"])), str(len(AB["GLASS"]["unstable_families"]))
    SA = pd.read_csv(R2 / "surv_age_adjusted.csv")
    for c, k in (("TCGA", "Tcga"), ("MSK", "Msk")):
        r = SA[(SA.cohort == c) & (SA.method == "RMST pseudo-obs, age spline")].iloc[0]
        N[f"RmstAdj{k}"], N[f"RmstAdjLo{k}"], N[f"RmstAdjHi{k}"] = f(r.estimate, 1, True), f(r.ci95_lo, 1, True), f(r.ci95_hi, 1, True)
        N[f"RmstAdjP{k}"] = f(r.p, 2)
        h = SA[(SA.cohort == c) & (SA.method == "Cox, age spline (3 df)")].iloc[0]
        N[f"HrSpl{k}"], N[f"HrSplLo{k}"], N[f"HrSplHi{k}"] = f(h.estimate, 2), f(h.ci95_lo, 2), f(h.ci95_hi, 2)
    H6 = pd.read_csv(R2 / "h6_paired.csv")
    h6 = H6[H6.feature_set == "shared_17genes"]
    N["HsixBelow"] = str(int((h6.ci95_hi < 0.02).sum()))
    N["HsixPosCi"] = str(int((h6.ci95_lo > 0).sum()))
    g = h6[(h6.source == "GLASS") & (h6.target == "MSK")].iloc[0]
    N["HsixGm"], N["HsixGmLo"], N["HsixGmHi"] = f(g.delta, 3, True), f(g.ci95_lo, 3, True), f(g.ci95_hi, 3, True)
    N["HsixHiMax"] = f(h6[~((h6.source == "GLASS") & (h6.target == "MSK"))].ci95_hi.max(), 3, True)
    return N


def render(N: dict) -> str:
    lines = ["% Generated by tools/r1_numbers.py from results/full; do not edit by hand."]
    for k, v in N.items():
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\N{k}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def main() -> int:
    txt = render(build())
    if "--check" in sys.argv:
        ok = OUT.exists() and OUT.read_text() == txt
        print("numbers_auto.tex up to date" if ok else "numbers_auto.tex is STALE: run tools/r1_numbers.py")
        return 0 if ok else 1
    OUT.write_text(txt)
    print(f"wrote {OUT.relative_to(ROOT)} ({txt.count(chr(10)) - 1} macros)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
