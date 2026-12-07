"""S6: statistics, main + supplementary tables and figures from SAVED outputs of S1-S5 (never refits a model).

Main tables (M-T1..M-T7) and main figures (F1, F4, F7, F10, F13, F16, F19, F20); supplementary tables/figures (S-T*, S-F*).
Every block is skipped with a recorded reason when its inputs are missing (assets_index.json). Labels use pipeline/model ids only;
cross-pipeline figures are drawn only when >= 2 pipelines have data (no figure singles out one paper).
Statistics vs the reference model LR(age+IDH): paired DeLong + Holm, TOST (margin from experiment.json), McNemar, Wilcoxon over folds;
Friedman-Nemenyi across blocks; patient-bootstrap CIs on repeat 0. Exit 4 (WAITING FOR INPUT) when no stage output is present."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon
from sklearn.metrics import roc_auc_score

from .. import config
from ..metrics import bootstrap_ci, clf_metrics, delong, friedman_nemenyi, holm, mcnemar, net_benefit, tost_auc
from ..analyses import stability_summary, survival_validity
from ..models import NO_PROBA
from ..pipelines import PIPELINES
from ..report import (fig_bars, fig_dca, fig_forest, fig_heatmap, fig_km, fig_literature_protocol, fig_reliability, fig_sign_stability,
                      fig_split_lottery, save_table)
from .common import hash_outputs, load_patients, logger, parse, record_run, run_dir

REF = "LR_age_IDH"
KEY = ["LR_age_IDH", "LR", "RS_stacking_GB_LR"]
STAB_KEY = "stability_TCGA_kernel_shap_all"


def rd(p: Path):
    return pd.read_csv(p) if p.exists() else None


def _auc(x):
    return roc_auc_score(x.y, x.p) if x.y.nunique() == 2 else np.nan


def gather_predictions(base: Path) -> pd.DataFrame:
    """S4 predictions (all cohorts) plus S2 essential predictions (TCGA); S4 supersedes S2 for the same cohort/model."""
    frames = []
    s2 = base / "S2" / "essential_predictions_TCGA.csv"
    if s2.exists():
        frames.append(pd.read_csv(s2).assign(cohort="TCGA", source="S2"))
    # S4 may be one merged folder (Kaggle restore) or one sub-folder per benchmark notebook (tools/sync_results.py)
    for p in sorted(p for p in (base / "S4").rglob("pred_*.csv") if "units" not in p.parts and not any(x.endswith(".prev") for x in p.parts)):
        frames.append(pd.read_csv(p).assign(source="S4"))
    if not frames:
        return pd.DataFrame()
    pr = pd.concat(frames, ignore_index=True)
    s4 = {(c, m) for c, m in pr[pr.source == "S4"][["cohort", "model"]].drop_duplicates().itertuples(index=False)}
    drop = (pr.source == "S2") & pd.Series([(c, m) in s4 for c, m in zip(pr.cohort, pr.model)], index=pr.index)
    return pr[~drop].reset_index(drop=True)


def main():
    args = parse(__doc__)
    base = Path(args.results) / ("smoke" if args.smoke else "full")
    present = [s for s in ("S2", "S3", "S4", "S5") if (base / s).exists()]
    d = run_dir(args, "S6")
    lg = logger(d, "s6_report")
    if not present:
        lg.warning("WAITING FOR INPUT: attach the shared outputs of the S2-S5 notebooks (their results/ folders)")
        sys.exit(4)
    e = config.load_json("experiment.json")
    nb = 200 if args.smoke else e["bootstrap_n"]
    T, F = d / "tables", d / "figures"
    idx = {"tables": {}, "figures": {}, "skipped": {}, "stages_present": present}

    def table(name, df):
        save_table(df, T / name); idx["tables"][name] = int(len(df))

    def figure(name, paths):
        idx["figures"][name] = [Path(p).name for p in paths]

    def skip(name, why):
        idx["skipped"][name] = why; lg.warning(f"{name}: skipped - {why}")

    pr = gather_predictions(base)
    # addendum A1: ablation variants are kept out of every main table (their own table S-T20)
    pr_abl = pr[pr.model.astype(str).str.contains('__')] if not pr.empty else pr
    pr = pr[~pr.model.astype(str).str.contains('__')] if not pr.empty else pr
    try:
        adj = load_patients(args)
    except FileNotFoundError:
        adj = None
    s5 = json.loads((base / "S5" / "s5_summary.json").read_text()) if (base / "S5" / "s5_summary.json").exists() else {}

    # ---------------- M-T1 literature summary (interim until the systematic review is done) ----------------
    lit = config.ROOT / "plan_build" / "03_LITERATURE_MATRIX.csv"
    if lit.exists():
        m = pd.read_csv(lit)
        same = m[m.task.astype(str).str.contains("LGG vs GBM", na=False)]
        cols = ["id", "year", "venue", "task", "method", "key_result", "external_testing", "nested_cv_or_bootstrap", "seeds_ge3", "calibration",
                "xai_quantitative", "read_level"]
        table("M-T1_literature_summary_INTERIM", same[[c for c in cols if c in same]])
    else:
        skip("M-T1", "literature matrix not found")

    # ---------------- M-T2 cohorts + WHO CNS5 adjudication ----------------
    s1 = base / "S1" / "cns5_summary.json"
    if s1.exists() and adj is not None:
        summ = json.loads(s1.read_text())
        dc = json.loads((base / "S1" / "data_checks.json").read_text())
        rows = []
        for c in config.COHORTS:
            g, s = adj[adj.cohort == c], summ[c]
            rows.append(dict(cohort=c, included=len(g), GBM=int(g.y_hist.sum()), LGG=int((1 - g.y_hist).sum()), with_survival=int(g.OS_T.notna().sum()),
                             type_discordant=f"{s['type_discordant']}/{s['type_resolved']} ({s['type_discordant'] / max(1, s['type_resolved']):.1%})",
                             grade_discordant=f"{s['grade_discordant']}/{s['grade_resolved']} ({s['grade_discordant'] / max(1, s['grade_resolved']):.1%})",
                             unresolved=s["unresolved"], out_of_scope=s["excluded_scope"], needs_review=s["needs_review"],
                             excluded_rows=int(sum(dc["eligibility_excluded"].get(c, {}).values()))))
        table("M-T2_cohorts_and_cns5_adjudication", pd.DataFrame(rows))
        cat = pd.DataFrame([dict(cohort=c, cns5_category=k, n=v) for c in config.COHORTS for k, v in summ[c]["categories"].items()])
        table("S-T14_cns5_categories", cat)
    else:
        skip("M-T2", "S1 outputs missing")

    # ---------------- M-T4 main comparison + tests ----------------
    best = {}
    if len(pr):
        rows, tests, fold_rows = [], [], []
        for (c, mdl), g in pr.groupby(["cohort", "model"]):
            proba = mdl not in NO_PROBA
            per_rep = g.groupby("repeat")[["y", "p"]].apply(_auc)
            g0 = g[g.repeat == g.repeat.min()]
            est, lo, hi = bootstrap_ci(g0.y.values, g0.p.values, roc_auc_score, n=nb)
            met = clf_metrics(g0.y, g0.p, proba=proba)
            rows.append(dict(cohort=c, model=mdl, n_repeats=len(per_rep), auc_mean=per_rep.mean(), auc_sd=per_rep.std(ddof=1) if len(per_rep) > 1 else np.nan,
                             auc_rep0=est, ci_lo=lo, ci_hi=hi, acc_rep0=met["acc"], bal_acc_rep0=met["bal_acc"], brier_rep0=met.get("brier"),
                             ece_rep0=met.get("ece"), cal_slope_rep0=met.get("cal_slope"), probability_output=proba))
            for (rp, fo), gf in g.groupby(["repeat", "fold"]):
                if gf.y.nunique() == 2:
                    fold_rows.append(dict(cohort=c, model=mdl, repeat=rp, fold=fo, auc=roc_auc_score(gf.y, gf.p)))
        res = pd.DataFrame(rows).sort_values(["cohort", "auc_mean"], ascending=[True, False])
        folds = pd.DataFrame(fold_rows)
        for c, g in pr[pr.repeat == pr.repeat.min()].groupby("cohort"):
            if REF not in set(g.model):
                skip(f"M-T4b_{c}", f"reference model {REF} missing"); continue
            ref = g[g.model == REF].set_index("patient_id")
            ps = []
            for mdl, gm in g.groupby("model"):
                if mdl == REF:
                    continue
                gm = gm.set_index("patient_id").reindex(ref.index)
                if gm.p.isna().any():
                    continue
                dl = delong(ref.y.values, gm.p.values, ref.p.values)
                t = tost_auc(ref.y.values, gm.p.values, ref.p.values, margin=e["equivalence_margin_auc"], n=nb)
                mc = mcnemar(ref.y.values, gm.p.values, ref.p.values)
                fa, fb = folds[(folds.cohort == c) & (folds.model == mdl)], folds[(folds.cohort == c) & (folds.model == REF)]
                mm = fa.merge(fb, on=["repeat", "fold"], suffixes=("", "_ref"))
                wp = float(wilcoxon(mm.auc, mm.auc_ref).pvalue) if len(mm) >= 6 and (mm.auc != mm.auc_ref).any() else np.nan
                ps.append(dict(cohort=c, model=mdl, delta_auc_vs_ref=dl["diff"], delong_p=dl["p"], tost_ci90_lo=t["ci90"][0], tost_ci90_hi=t["ci90"][1],
                               equivalent_within_margin=t["equivalent"], mcnemar_p=mc["p"], wilcoxon_folds_p=wp))
            if ps:
                s = pd.DataFrame(ps); s["delong_p_holm"] = holm(s.delong_p.values); tests.append(s)
        # sensitivity for H2 (deviation D-H2-estimator): fold-averaged AUC difference over all repeats x folds, 90 % CI with the
        # Nadeau-Bengio corrected resampled t (folds share training patients, so the naive SE is too small); primary = pooled (M-T4b)
        sens = []
        for c in sorted(folds.cohort.unique()) if len(folds) else []:
            fr = folds[(folds.cohort == c) & (folds.model == REF)]
            if fr.empty:
                continue
            for mdl in sorted(set(folds[folds.cohort == c].model) - {REF}):
                mm = folds[(folds.cohort == c) & (folds.model == mdl)].merge(fr, on=["repeat", "fold"], suffixes=("", "_ref"))
                if len(mm) < 6:
                    continue
                dif = (mm.auc - mm.auc_ref).values; J = len(dif); k = mm.fold.nunique()
                se = np.sqrt((1 / J + 1 / (k - 1)) * dif.var(ddof=1))
                q = student_t.ppf(0.95, J - 1)
                lo, hi = dif.mean() - q * se, dif.mean() + q * se
                m = e["equivalence_margin_auc"]
                sens.append(dict(cohort=c, model=mdl, n_fold_units=J, delta_auc_fold_mean=dif.mean(), ci90_lo_corrected=lo, ci90_hi_corrected=hi,
                                 equivalent_within_margin=bool(lo > -m and hi < m), folds_model_better=int((dif > 0).sum()), margin=m))
        table("M-T4_main_comparison", res)
        if tests:
            table("M-T4b_tests_vs_LR_age_IDH", pd.concat(tests))
        if sens:
            table("S-T16_H2_fold_averaged_sensitivity", pd.DataFrame(sens))
        table("S-T1_fold_auc", folds)
        if len(folds):
            blocks = folds.pivot_table(index=["cohort", "repeat", "fold"], columns="model", values="auc").dropna(axis=1)
            if blocks.shape[1] >= 3 and blocks.shape[0] >= 3:
                fn = friedman_nemenyi(blocks)
                (T / "S-T2_friedman_nemenyi.json").write_text(json.dumps(fn, indent=1)); idx["tables"]["S-T2_friedman_nemenyi"] = len(fn["mean_ranks"])
                rk = pd.DataFrame({"model": list(fn["mean_ranks"]), "mean_rank": list(fn["mean_ranks"].values())})
                figure("S-F1_mean_ranks", fig_bars(rk, "mean_rank", "model", F / "S-F1_mean_ranks",
                                                   "mean rank (lower = better); critical difference %.2f" % fn["critical_difference"]))
        best = {c: g.iloc[0].model for c, g in res[~res.model.isin([REF, "IDH_rule"])].groupby("cohort")}
    else:
        skip("M-T4", "no predictions from S2/S4")

    # ---------------- reliability, DCA, subgroups, failures, selective prediction (repeat-0 out-of-fold predictions) ----------------
    if len(pr) and adj is not None:
        p0 = pr[pr.repeat == pr.repeat.min()].merge(adj[["cohort", "patient_id", "SEX_M", "AGE", "RACE", "idh_cns5", "cns5_category"]],
                                                    on=["cohort", "patient_id"], how="left")
        sub_rows, fail_rows, sel_rows, dca_rows = [], [], [], []
        for c in config.COHORTS:
            have = set(p0[p0.cohort == c].model)
            keys = list(dict.fromkeys(k for k in KEY + [best.get(c)] if k and k in have))
            curves, dcas = {}, {}
            for k in keys:
                g = p0[(p0.cohort == c) & (p0.model == k)].reset_index(drop=True)
                if k not in NO_PROBA:
                    curves[k] = (g.y.values, g.p.values)
                    t = net_benefit(g.y.values, g.p.values); dcas[k] = t
                    dca_rows.append(t.assign(cohort=c, model=k))
                groups = {"sex: male": g.SEX_M == 1, "sex: female": g.SEX_M == 0, "age < 40": g.AGE < 40, "age 40-60": (g.AGE >= 40) & (g.AGE <= 60),
                          "age > 60": g.AGE > 60, "IDH-wildtype": g.idh_cns5 == "wildtype", "IDH-mutant": g.idh_cns5 == "mutant"}
                if c == "TCGA":  # race recorded only in TCGA (0 = white in the UCI coding)
                    groups.update({"race: white": g.RACE == 0, "race: not white": g.RACE.isin([1, 2, 3])})
                for gname, mask in groups.items():
                    s = g[mask.fillna(False).astype(bool)]
                    ok = len(s) >= 30 and min(s.y.sum(), (1 - s.y).sum()) >= 10  # small-n / one-class subgroups suppressed
                    est = lo = hi = np.nan
                    if ok:
                        est, lo, hi = bootstrap_ci(s.y.values, s.p.values, roc_auc_score, n=min(nb, 500))
                    sub_rows.append(dict(cohort=c, model=k, subgroup=gname, n=len(s), gbm=int(s.y.sum()), auc=est, ci_lo=lo, ci_hi=hi, reported=ok))
                wrong = ((g.p >= 0.5).astype(int) != g.y).values
                for cat, gc in g.groupby("cns5_category"):
                    fail_rows.append(dict(cohort=c, model=k, cns5_category=cat, n=len(gc), errors=int(wrong[gc.index].sum()), error_rate=float(wrong[gc.index].mean())))
                conf = np.abs(g.p.values - 0.5)
                for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
                    keep = conf >= np.quantile(conf, 1 - cov) if cov < 1 else np.ones(len(g), bool)
                    sel_rows.append(dict(cohort=c, model=k, target_coverage=cov, n=int(keep.sum()),
                                         accuracy=float(((g.p.values[keep] >= 0.5) == g.y.values[keep]).mean())))
            if curves:
                figure(f"S-F2_reliability_{c}", fig_reliability(curves, F / f"S-F2_reliability_{c}", title=f"{c} (internal, nested CV)"))
            if dcas:
                figure(f"S-F3_dca_{c}", fig_dca(dcas, F / f"S-F3_dca_{c}"))
        sub = pd.DataFrame(sub_rows)
        table("S-T3_subgroups", sub)
        table("S-T4_failures_by_cns5_category", pd.DataFrame(fail_rows))
        table("S-T5_selective_prediction", pd.DataFrame(sel_rows))
        if dca_rows:
            table("S-T6_decision_curves", pd.concat(dca_rows))
        sr = sub[sub.reported & (sub.model == "LR")].copy() if len(sub) else sub
        if len(sr):
            sr["label"] = sr.cohort + " " + sr.subgroup
            figure("S-F4_subgroups_LR", fig_forest(sr, "auc", "ci_lo", "ci_hi", "label", F / "S-F4_subgroups_LR", "AUC (95 % CI), model LR", ref=0.5))
    else:
        skip("S-T3..S-T6", "predictions or adjudication missing")

    # ---------------- M-T3 reproduction overview (all published pipelines, by id) ----------------
    rows = []
    rec = base / "S2" / "rs_reconstruction.json"
    rs = rd(base / "S2" / "rs_resamples_shap.csv")
    lot = s5.get("split_lottery", {})
    for pid, meta in PIPELINES.items():
        r = dict(pipeline=pid, read_level=meta["read"], reported=json.dumps(meta["reported"]), reported_protocol=meta["split"])
        if pid == "P1_stacking_GB_LR" and rec.exists():
            rr = json.loads(rec.read_text()).get("reconstructed", {})
            r.update(as_documented_single_split_acc=rr.get("acc"), as_documented_single_split_auc=rr.get("auc"))
            if rs is not None and "acc" in rs:
                r.update(as_documented_resamples_acc=f"{rs.acc.mean():.3f} +- {rs.acc.std(ddof=0):.3f}")
        if len(pr) and pid in set(pr.model):
            g = pr[(pr.model == pid) & (pr.cohort == "TCGA")]
            if len(g):
                a = g.groupby("repeat")[["y", "p"]].apply(_auc)
                r.update(fair_TCGA_auc=f"{a.mean():.3f} +- {a.std(ddof=1) if len(a) > 1 else 0:.3f}")
        if pid in lot:
            r.update(split_lottery_mean_acc=lot[pid]["mean"], reported_acc_percentile=lot[pid]["reported_percentile"],
                     approximate_reimplementation=lot[pid]["approximate_reimplementation"])
        rows.append(r)
    table("M-T3_reproduction_all_pipelines", pd.DataFrame(rows))

    # ---------------- M-T5 incremental value + leakage optimism; F10 ----------------
    ab = rd(base / "S5" / "feature_ablation_auc.csv")
    if ab is not None and len(ab):
        refset = ab[ab.feature_set == "age+IDH"][["cohort", "model", "repeat", "auc"]].rename(columns={"auc": "auc_ref"})
        mm = ab.merge(refset, on=["cohort", "model", "repeat"])
        mm["delta"] = mm.auc - mm.auc_ref
        t5 = mm.groupby(["cohort", "model", "feature_set", "n_features"]).agg(
            auc_mean=("auc", "mean"), auc_sd=("auc", "std"), delta_vs_age_IDH=("delta", "mean"), delta_min=("delta", "min"), delta_max=("delta", "max"),
            repeats=("repeat", "nunique")).reset_index()
        table("M-T5a_incremental_value", t5)
        f10 = t5[(t5.model == "LR") & (t5.feature_set != "age+IDH")].copy()
        if len(f10):
            f10["label"] = f10.cohort + " " + f10.feature_set
            figure("F10_incremental_value", fig_forest(f10, "delta_vs_age_IDH", "delta_min", "delta_max", "label", F / "F10_incremental_value",
                                                       "AUC difference vs age+IDH (mean; range over repeats), LR", ref=0.0))
    else:
        skip("M-T5a/F10", "feature ablation (S5) missing")
    lk = rd(base / "S5" / "leakage_optimism_LEAKY_BY_DESIGN.csv")
    if lk is not None:
        table("M-T5b_leakage_optimism_LEAKY_BY_DESIGN", lk)

    # ---------------- M-T6 transport + F13; external reliability ----------------
    tr = rd(base / "S3" / "transport_historical_label.csv")
    if tr is not None:
        cols = [c for c in ("model", "source", "target", "n_target", "raw_auc", "raw_auc_ci", "raw_brier", "raw_ece", "raw_cal_slope", "raw_cal_intercept",
                            "recal_auc", "recal_ece") if c in tr]
        table("M-T6_transport", tr[cols])
        main_mdl = next((m for m in ("LR", "LR_age_IDH") if m in set(tr.model)), tr.model.iloc[0])
        for mdl, g in tr.groupby("model"):
            mat = g.pivot_table(index="source", columns="target", values="raw_auc")
            name = f"F13_transport_{mdl}" if mdl == main_mdl else f"S-F5_transport_{mdl}"
            figure(name, fig_heatmap(mat, F / name, title=f"AUC, {mdl} (historical label)"))
        tp = rd(base / "S3" / "transport_predictions.csv")
        if tp is not None:
            g = tp[tp.model == main_mdl]
            curves = {f"{a} to {b}": (x.y.values, x.p.values) for (a, b), x in g.groupby(["source", "target"]) if x.y.nunique() == 2}
            if curves:
                figure(f"S-F6_reliability_external_{main_mdl}", fig_reliability(curves, F / f"S-F6_reliability_external_{main_mdl}", title=f"external, {main_mdl}"))
    else:
        skip("M-T6/F13", "S3 outputs missing")

    # ---------------- S-F9 / S-T19: reported accuracy by evaluation protocol (literature extraction, plan_build/13_PRISMA) ----------------
    lit = rd(config.ROOT / "plan_build" / "13_PRISMA" / "extraction_reported_metrics.csv")
    if lit is None:  # public code repository: the review records live in systematic_review/
        lit = rd(config.ROOT / "systematic_review" / "extraction_reported_metrics.csv")
    lot1 = (json.loads((base / "S5" / "s5_summary.json").read_text()).get("split_lottery", {}).get("P1_stacking_GB_LR")
            if (base / "S5" / "s5_summary.json").exists() else None)
    if lit is not None and lot1:
        lit = lit[lit.accuracy.notna()]
        table("S-T19_literature_reported_accuracy", lit)
        figure("S-F9_literature_protocol", fig_literature_protocol(lit, (lot1["p2_5"], lot1["mean"], lot1["p97_5"]), F / "S-F9_literature_protocol"))
    else:
        skip("S-F9/S-T19", "literature extraction or S5 split lottery missing")

    # ---------------- CGGA, 4th independent cohort (S3b): S-T17 transport, S-T18 internal nested CV ----------------
    if (base / "S3b").exists():
        tc = rd(base / "S3b" / "transport_cgga.csv")
        if tc is not None and len(tc):
            keep = [c for c in ["model", "source", "target", "n_target", "raw_auc", "raw_auc_ci", "raw_brier", "raw_cal_slope", "recal_auc"] if c in tc.columns]
            t17 = tc[keep].copy()
            t17["published_comparison"] = np.where((t17.model == "P3_RFE_SMOTE_voting") & (t17.target == "CGGA_all"), "P3 reported TCGA->CGGA AUC 0.794", "")
            table("S-T17_cgga_transport", t17)
        cg_pred = [pd.read_csv(f) for f in sorted((base / "S3b").glob("pred_CGGA_*.csv"))]
        if cg_pred:
            cp = pd.concat(cg_pred)
            rows18 = []
            ref = cp[cp.model == REF]
            for mdl, g in cp.groupby("model"):
                per_rep = g.groupby("repeat")[["y", "p"]].apply(_auc)
                fa = g.groupby(["repeat", "fold"])[["y", "p"]].apply(_auc)
                fr = ref.groupby(["repeat", "fold"])[["y", "p"]].apply(_auc) if len(ref) else None
                dlt = (fa - fr).dropna() if fr is not None else pd.Series(dtype=float)
                acc = g.groupby("repeat").apply(lambda x: float(((x.p >= 0.5).astype(int) == x.y).mean())).mean() if mdl not in NO_PROBA else np.nan
                rows18.append(dict(cohort="CGGA (primary)", model=mdl, n_repeats=len(per_rep), auc_mean=per_rep.mean(), auc_sd=per_rep.std(ddof=1),
                                   acc_mean=acc, delta_auc_fold_vs_ref=dlt.mean() if len(dlt) else np.nan, folds_better_than_ref=int((dlt > 0).sum()),
                                   n_fold_units=int(len(dlt))))
            t18 = pd.DataFrame(rows18).sort_values("auc_mean", ascending=False)
            t18["published_comparison"] = np.where(t18.model == "P8_voting_FS_ensemble", "P8 reported within-CGGA 10-fold CV accuracy 0.797 (n = 286 extract)", "")
            table("S-T18_cgga_internal", t18)
    else:
        skip("S-T17/S-T18", "S3b (CGGA) outputs missing")

    # ---------------- M-T7 explanation reliability; F19, F20 ----------------
    # recompute the stability summaries from the raw explanation runs (D-H5-NAN: missing directions are no longer counted as negative)
    for f in sorted((base / "S5").glob("xai_runs_*.csv")):
        xr = pd.read_csv(f)
        if "near_equal" in xr:
            for (method, subset), g in xr[xr.near_equal].groupby(["method", "subset"]):
                if len(g) >= 2:
                    s5[f"stability_{g.cohort.iloc[0]}_{method}_{subset}"] = stability_summary(g)
    stab = [dict(key=k, n_models=v["n_models"], kendall_median=v["kendall_median"], kendall_min=v["kendall_min"],
                 kendall_median_excl=v.get("kendall_median_excl"), kendall_min_excl=v.get("kendall_min_excl"),
                 sign_unstable_genes=", ".join(v.get("sign_unstable_genes", [])), n_model_types=v.get("n_model_types"),
                 sign_unstable_by_model_type=", ".join(v.get("sign_unstable_by_model_type", [])),
                 sign_too_little_data=", ".join(v.get("sign_too_little_data", []))) for k, v in s5.items() if k.startswith("stability_")]
    if stab:
        table("M-T7a_explanation_stability", pd.DataFrame(stab))
    if STAB_KEY in s5:
        figure("F19_sign_stability_TCGA", fig_sign_stability(s5[STAB_KEY]["share_positive"], F / "F19_sign_stability_TCGA"))
    else:
        skip("F19", f"{STAB_KEY} missing in S5 summary")
    if "label_permutation_sanity" in s5:
        lp = s5["label_permutation_sanity"]
        table("S-T15_label_permutation_sanity", pd.DataFrame([lp] if isinstance(lp, dict) else lp))
    rid = [x for x in (rd(p) for p in sorted((base / "S5").glob("rid_*.csv"))) if x is not None and len(x)]
    if rid:
        rid_all = pd.concat(rid)
        table("S-T7_rid_full", rid_all)
        table("M-T7b_rid_top5", rid_all.groupby("cohort").head(5))
    else:
        skip("M-T7b", "RID outputs missing (treefarms not installed or S5 rid section not done)")
    xc = rd(base / "S5" / "xai_cross_cohort.csv")
    if xc is not None:
        table("M-T7c_cross_cohort_sign_consistency", xc)
    claims = json.loads((config.CONFIGS / "published_claims.json").read_text())
    with_claims = [p for p, v in claims.items() if not p.startswith("_") and (v.get("text_claims") or v.get("figure_claims"))]
    if len(with_claims) >= 2 and STAB_KEY in s5:
        rows = [dict(pipeline=pid, gene=gene, text=claims[pid]["text_claims"].get(gene, ""), figure=claims[pid]["figure_claims"].get(gene, ""),
                     reproduced_share_positive=sp) for pid in with_claims for gene, sp in s5[STAB_KEY]["share_positive"].items()]
        t = pd.DataFrame(rows)
        table("M-T7d_published_claims_vs_reproduced", t)
        code = {"+": 1.0, "-": 0.0, "": np.nan}
        mat = t.assign(claim=t.figure.where(t.figure != "", t.text).map(code)).pivot_table(index="gene", columns="pipeline", values="claim")
        mat["reproduced (share +)"] = t.groupby("gene").reproduced_share_positive.first()
        figure("F20_published_claims_vs_reproduced", fig_heatmap(mat, F / "F20_published_claims_vs_reproduced", fmt="{:.2f}",
                                                                 title="claimed direction (1 = raises P(GBM)) vs share of models"))
    else:
        skip("F20/M-T7d", f"needs published claims for >= 2 pipelines (have {len(with_claims)}); full-text extraction pending")

    # ---------------- F7 split lottery; F16 KM; other supplementary ----------------
    lotf = rd(base / "S5" / "split_lottery_accs.csv")
    if lotf is not None and lotf.pipeline.nunique() >= 2:
        figure("F7_split_lottery", fig_split_lottery(lotf, F / "F7_split_lottery"))
    else:
        skip("F7", "split lottery for >= 2 pipelines missing")
    if adj is not None:
        groups = {}
        for c in config.COHORTS:
            g = adj[(adj.cohort == c) & (adj.idh_cns5 == "wildtype") & adj.OS_T.notna() & adj.OS_E.notna()]
            if len(g) >= 20 and g.y_hist.nunique() == 2:
                groups[f"{c}, IDH-wildtype"] = {lab: (x.OS_T.values, x.OS_E.values) for lab, x in g.groupby(g.y_hist.map({1: "historical GBM", 0: "historical LGG"}))}
        if groups:
            figure("F16_km_idhwt_by_label", fig_km(groups, F / "F16_km_idhwt_by_label"))
        else:
            skip("F16", "no cohort with >= 20 IDH-wildtype patients with survival in both label groups")
    for name, fn in [("S-T8_survival_validity", "survival_validity.csv"), ("S-T9_robustness", "robustness_TCGA.csv"),
                     ("S-T10_cns5_label_task_EXPLORATORY", "cns5_label_task_EXPLORATORY.csv"), ("S-T11_efficiency_cpu", "efficiency_cpu.csv"),
                     ("S-T12_xai_cross_cohort_long", "xai_cross_cohort_long.csv")]:
        x = rd(base / "S5" / fn)
        if name == "S-T8_survival_validity" and adj is not None:
            # D-H4-CI: recomputed from the S1 table with bootstrap CIs, censoring and follow-up (same point estimates as S5)
            sc = rd(base / "S5" / "oof_score_LR.csv")
            a2 = adj.merge(sc, on=["cohort", "patient_id"], how="left") if sc is not None else adj
            x = survival_validity(a2, score_col="score_LR" if sc is not None else None, n_boot=args.smoke and 50 or 500)
        if x is not None:
            table(name, x)
    if "site_confounding" in s5:
        sc = s5["site_confounding"]
        table("S-T13_site_confounding", pd.DataFrame([{k: v for k, v in sc.items() if not isinstance(v, (dict, list))}]))
    rb = rd(base / "S5" / "robustness_TCGA.csv")
    if rb is not None and "fraction" in rb:
        lc = rb[rb.fraction.notna()].copy()
        if len(lc):
            lc["label"] = (lc.fraction * 100).round().astype(int).astype(str) + "% of training data"
            figure("S-F7_learning_curve", fig_bars(lc, "auc", "label", F / "S-F7_learning_curve", "AUC (TCGA hold-out), LR", ref=0.5))
    # draw.io figures (editable sources in plan_build/figures/drawio)
    dr = config.ROOT / "plan_build" / "figures" / "drawio"
    for fid, stem in [("F1_workflow", "fig01_study_workflow"), ("F4_label_audit", "fig04_label_audit"), ("S-F8_protocol", "fig03_evaluation_protocol")]:
        files = [f for f in (dr / f"{stem}{ext}" for ext in (".pdf", ".png", ".drawio")) if f.exists()]
        if files:
            F.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy(f, F / f"{fid}{f.suffix}")
            figure(fid, [F / f"{fid}{f.suffix}" for f in files])
        else:
            skip(fid, f"draw.io export {stem} not found")
    idx["note"] = "smoke outputs are code checks, not results" if args.smoke else "results - validate (tools/sync_results.py) before use"
    # ---------------- addendum A1 (secondary family; docs/PREREG_ADDENDUM_EXTENDED.md) ----------------
    from ..a1_report import a1_vs_reference, ablation_summary, ablation_table, literature_gap
    from ..pipelines import PIPELINES as _P
    from ..pipelines_a1 import A1_PIPELINES
    a1 = [m for m in A1_PIPELINES if not pr.empty and m in set(pr.model)]
    if a1:
        t21 = a1_vs_reference(pr, a1 + [m for m in _P if m in set(pr.model)], n_boot=200 if args.smoke else 2000)
        table("S-T21_A1_vs_LR_age_IDH", t21)
        tc = t21[t21.cohort == "TCGA"]
        if not tc.empty:
            best = tc.sort_values("pooled_auc", ascending=False).iloc[0]
            idx["H2_A1"] = dict(best=best.model, delta=float(best.delta_pooled), ci90=[float(best.ci90_lo), float(best.ci90_hi)],
                                equivalent=bool(best.equivalent), n_equivalent=int(tc.equivalent.sum()), n=len(tc))
    else:
        skip("S-T21", "no A1 pipeline predictions (run S4 --models a1)")
    if not pr.empty:
        table("S-T22_literature_gap_L-A1", literature_gap(pr))
    if not pr_abl.empty:
        t20 = ablation_table(pr, pr_abl)
        table("S-T20_component_ablation", t20)
        table("S-T20b_component_ablation_summary", ablation_summary(t20))
    else:
        skip("S-T20", "no ablation predictions (run S4 --models ablation --cohorts TCGA)")
    (d / "assets_index.json").write_text(json.dumps(idx, indent=1))
    record_run(d, args)
    hash_outputs(d)
    lg.info(f"S6: {len(idx['tables'])} tables, {len(idx['figures'])} figures, {len(idx['skipped'])} skipped")


if __name__ == "__main__":
    main()
