"""S5: dataset and explanation audits, as RESUMABLE SECTIONS (each writes a done marker; a re-run with the previous output attached
skips finished sections; the 11 h budget stops cleanly with exit 3 = NOT COMPLETE).
Sections:
  xai_TCGA / xai_MSK / xai_GLASS   explanation reliability: near-equally accurate models x seeds, seeded KernelSHAP + permutation,
                                   IDH-wt subset; label-permutation sanity check (TCGA)
  xai_cross_cohort                 per-gene direction/sign agreement across cohorts (all patients and IDH-wt subset)
  rid                              RID-style importance distribution over TreeFARMS Rashomon sets (Donnelly et al., NeurIPS 2023)
  feature_ablation                 incremental value of feature sets (nested CV on the frozen splits; LR and gradient boosting)
  site                             TCGA site-label structure, leave-site-out (no causal claim)
  survival                         survival validity (C-index) of label, age, model score
  leakage                          leakage optimism (LEAKY BY DESIGN - never a performance estimate)
  split_lottery                    single-split accuracy distribution for every pipeline with a reported single-split accuracy
  robustness                       mutation-call noise, data-fraction learning curve
  cns5_label_task                  exploratory WHO CNS5 label task (resolved patients only)
  efficiency                       measured fit time / prediction latency / size of every available model and pipeline"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .. import config
from ..analyses import (FEATURE_SETS, directions, feature_set, kernel_shap, label_permutation_sanity, leakage_optimism, measure_efficiency,
                        permutation_dirs, rid_importance, robustness, site_confounding, split_lottery, stability_summary, survival_validity)
from ..models import _pipe, available, predict_score, registry
from ..pipelines import PIPELINES, build as build_pipeline
from ..protocol import nested_cv, smoke_grid
from ..reference import REPORTED, load as rs_load, prepare as rs_prepare, stacking as rs_stacking
from ..runtime import environment_record, out_of_time, seed_everything
from ..splits import load_splits
from .common import hash_outputs, load_patients, logger, parse, processed_dir, record_run, run_dir

FAMILIES = ["LR", "HistGB", "RF", "GB", "ExtraTrees", "RS_stacking_GB_LR"]


class NotComplete(Exception):
    pass


def explanation_runs(df, feats, reg, seeds, tol, n_explain, lg, cohort):
    rows = []
    for seed in seeds:
        tr, te = train_test_split(df, test_size=0.25, stratify=df.y_hist, random_state=seed)
        for fam in FAMILIES:
            spec = reg[fam]
            if not spec.is_available:
                continue
            seed_everything(seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = spec.build(seed, feats).fit(tr[feats], tr.y_hist)
            auc = roc_auc_score(te.y_hist, predict_score(m, te[feats]))
            ex = te.sample(min(n_explain, len(te)), random_state=seed)
            rows.append(dict(cohort=cohort, seed=seed, model=fam, auc=auc, method="kernel_shap", subset="all",
                             **directions(kernel_shap(m, tr[feats], ex[feats], seed=seed), ex[feats])))
            iw = ex[ex.idh_cns5 == "wildtype"]
            if len(iw) >= 20:
                rows.append(dict(cohort=cohort, seed=seed, model=fam, auc=auc, method="kernel_shap", subset="IDH-wt",
                                 **directions(kernel_shap(m, tr[feats], iw[feats], seed=seed), iw[feats])))
            rows.append(dict(cohort=cohort, seed=seed, model=fam, auc=auc, method="permutation", subset="all",
                             **permutation_dirs(m, te[feats], te.y_hist, seed)))
            lg.info(f"xai {cohort} seed {seed} {fam}: AUC {auc:.4f}")
    res = pd.DataFrame(rows)
    best = res.groupby("seed").auc.transform("max")
    res["near_equal"] = (best - res.auc) <= tol
    return res


def main():
    args = parse(__doc__)
    d = run_dir(args, "S5")
    lg = logger(d, "s5_analyses")
    marks = d / "sections"; marks.mkdir(exist_ok=True)
    adj = load_patients(args)
    e = config.load_json("experiment.json")
    feats = config.SHARED_FEATURES
    reg = registry()
    tc = adj[adj.cohort == "TCGA"].reset_index(drop=True)
    seeds = [0, 1] if args.smoke else list(range(5))
    n_explain = 40 if args.smoke else 168
    summary_p = d / "s5_summary.json"
    out = json.loads(summary_p.read_text()) if summary_p.exists() else {}
    not_done = []

    def section(name, fn):
        if (marks / f"{name}.done").exists():
            lg.info(f"section {name}: already done (resumed)"); return
        if out_of_time():
            not_done.append(name); lg.warning(f"section {name}: not started (time budget)"); return
        t0 = time.time()
        try:
            fn()
        except NotComplete:
            not_done.append(name); return
        (marks / f"{name}.done").write_text(json.dumps(dict(seconds=time.time() - t0)))
        summary_p.write_text(json.dumps(out, indent=1, default=float))
        lg.info(f"section {name}: done in {time.time() - t0:.0f} s")

    # ---- explanations ----
    def xai_for(cohort, n_seeds):
        def run():
            df = adj[adj.cohort == cohort].reset_index(drop=True)
            xr = explanation_runs(df, feats, reg, seeds[:n_seeds], e["near_equal_auc_tolerance"], n_explain, lg, cohort)
            xr.to_csv(d / f"xai_runs_{cohort}.csv", index=False)
            for (method, subset), g in xr[xr.near_equal].groupby(["method", "subset"]):
                if len(g) >= 2:
                    out[f"stability_{cohort}_{method}_{subset}"] = stability_summary(g)
            if cohort == "TCGA":
                out["label_permutation_sanity"] = label_permutation_sanity(lambda s: reg["HistGB"].build(s, feats), tc[feats], tc.y_hist, seed=0)
        return run
    section("xai_TCGA", xai_for("TCGA", len(seeds)))
    if not args.smoke:
        section("xai_MSK", xai_for("MSK", 3))
        section("xai_GLASS", xai_for("GLASS", 3))

    def xai_cross():
        frames = [pd.read_csv(p) for p in sorted(d.glob("xai_runs_*.csv"))]
        if not frames:
            return
        x = pd.concat(frames)
        x = x[(x.method == "kernel_shap") & x.near_equal]
        rows = []
        for (cohort, subset), g in x.groupby(["cohort", "subset"]):
            for c in [c for c in g.columns if c.startswith("dir_")]:
                v = g[c].dropna()
                if len(v):
                    rows.append(dict(gene=c[4:], cohort=cohort, subset=subset, n_models=len(v), median_dir=float(v.median()), share_positive=float((v > 0).mean())))
        r = pd.DataFrame(rows)
        if len(r):
            piv = r.pivot_table(index=["gene", "subset"], columns="cohort", values="share_positive")
            piv["sign_consistent_across_cohorts"] = piv.apply(lambda row: bool((row.dropna() > 0.8).all() or (row.dropna() < 0.2).all()) if row.notna().sum() >= 2 else np.nan, axis=1)
            r.to_csv(d / "xai_cross_cohort_long.csv", index=False); piv.reset_index().to_csv(d / "xai_cross_cohort.csv", index=False)
    section("xai_cross_cohort", xai_cross)

    def rid():
        if not available(("treefarms",)):
            out["rid"] = "not run: treefarms not installed"; return
        cfg = e.get("rid", {})
        for cohort in (["TCGA"] if args.smoke else config.COHORTS):
            r = rid_importance(adj[adj.cohort == cohort], feats, n_boot=2 if args.smoke else cfg.get("n_boot", 20), seed=0,
                               max_trees=cfg.get("max_trees", 200), regularization=cfg.get("regularization", 0.01),
                               rashomon_multiplier=cfg.get("rashomon_multiplier", 0.05), depth=cfg.get("depth", 3))
            r.insert(0, "cohort", cohort); r.to_csv(d / f"rid_{cohort}.csv", index=False)
            lg.info(f"RID {cohort}: top features {r.feature.head(4).tolist()}")
    section("rid", rid)

    def ablation():
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        rows = []
        for cohort in config.COHORTS:
            df = adj[adj.cohort == cohort].reset_index(drop=True).copy()
            df["NMUT"] = df[config.GENES20].fillna(0).sum(axis=1) / len(config.GENES20) * 100
            splits, h = load_splits(processed_dir(args) / f"splits_{cohort}.json")
            for fs in FEATURE_SETS:
                cols = feature_set(fs, feats)
                if "RACE" in cols and cohort != "TCGA":
                    continue
                for mname, make, grid in [("LR", lambda s, c=cols: _pipe(LogisticRegression(solver="liblinear", max_iter=3000, random_state=s), c, True), {"clf__C": [0.01, 0.1, 1, 10]}),
                                          ("GBDT", lambda s, c=cols: _pipe(HistGradientBoostingClassifier(random_state=s), c, False), {"clf__max_leaf_nodes": [7, 15], "clf__learning_rate": [0.03, 0.1]})]:
                    if out_of_time():
                        raise NotComplete
                    pr = nested_cv(df, f"ablation_{mname}_{fs}", make, smoke_grid(grid) if args.smoke else grid, splits, h, cols, d / "units_ablation" / cohort)
                    for rp, g in pr.groupby("repeat"):
                        rows.append(dict(cohort=cohort, model=mname, feature_set=fs, n_features=len(cols), repeat=rp, auc=roc_auc_score(g.y, g.p)))
                    pr.assign(cohort=cohort, feature_set=fs, base_model=mname).to_csv(d / f"pred_ablation_{cohort}_{mname}_{fs}.csv", index=False)
        pd.DataFrame(rows).to_csv(d / "feature_ablation_auc.csv", index=False)
    section("feature_ablation", ablation)

    section("site", lambda: out.__setitem__("site_confounding", site_confounding(tc, lambda s: reg["LR"].build(s, feats), feats)))

    def survival():
        scored = []
        for c, g in adj.groupby("cohort"):
            g = g.copy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g["score_LR"] = cross_val_predict(reg["LR"].build(0, feats), g[feats], g.y_hist, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
            scored.append(g)
        sc = pd.concat(scored)
        sc[["cohort", "patient_id", "score_LR"]].to_csv(d / "oof_score_LR.csv", index=False)
        survival_validity(sc, score_col="score_LR").to_csv(d / "survival_validity.csv", index=False)
    section("survival", survival)

    section("leakage", lambda: leakage_optimism(tc, feats).to_csv(d / "leakage_optimism_LEAKY_BY_DESIGN.csv", index=False))

    def lottery():
        n_lot = 20 if args.smoke else e["split_lottery_n"]
        rows, out["split_lottery"] = [], {}

        def summ(pid, a, reported, approximate):
            a = np.asarray(a)
            out["split_lottery"][pid] = dict(n=len(a), mean=float(a.mean()), sd=float(a.std()), p2_5=float(np.percentile(a, 2.5)), p97_5=float(np.percentile(a, 97.5)),
                                             max=float(a.max()), reported=reported, reported_percentile=float((a < reported).mean() * 100),
                                             share_ge_reported=float((a >= reported - 1e-9).mean()), approximate_reimplementation=approximate)
            rows.extend(dict(pipeline=pid, acc=float(v), reported=reported, approximate=approximate) for v in a)
        raw, accs = rs_load(), []
        for k in range(n_lot):
            tr, te, X = rs_prepare(raw, split_seed=10_000 + k)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = rs_stacking(["GB", "LR"], 42).fit(tr[X], tr.Grade)
            accs.append(float((m.predict(te[X]) == te.Grade.values).mean()))
        summ("P1_stacking_GB_LR", accs, REPORTED["acc"], False)
        pd.DataFrame(rows).to_csv(d / "split_lottery_accs.csv", index=False)
    section("split_lottery", lottery)

    def lottery_pipelines():
        """Pipelines with a reported single-split accuracy, as specified from the full texts (D-FULLTEXT); replaces earlier rows."""
        n_lot = 20 if args.smoke else e["split_lottery_n"]
        out.setdefault("split_lottery", {})
        f = d / "split_lottery_accs.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["pipeline", "acc", "reported", "approximate"])
        pids = ("P2_GAM", "P4_LASSO_XGBoost", "P5_LightGBM", "P7_XGBoost")
        rows = []
        for pid in pids:
            rep = PIPELINES[pid]["reported"].get("acc")
            if rep is None:
                continue
            if out_of_time():
                raise NotComplete()
            r = split_lottery(tc, lambda s, p=pid: build_pipeline(p, s, feats)[0], feats, n=n_lot, seed=20_000, reported_acc=rep)
            a = np.asarray(r["accs"])
            out["split_lottery"][pid] = dict(n=len(a), mean=float(a.mean()), sd=float(a.std()), p2_5=float(np.percentile(a, 2.5)),
                                             p97_5=float(np.percentile(a, 97.5)), max=float(a.max()), reported=rep,
                                             reported_percentile=float((a < rep).mean() * 100), share_ge_reported=float((a >= rep - 1e-9).mean()),
                                             approximate_reimplementation=pid in ("P2_GAM", "P4_LASSO_XGBoost"), spec="fulltext")
            rows.extend(dict(pipeline=pid, acc=float(v), reported=rep, approximate=pid in ("P2_GAM", "P4_LASSO_XGBoost")) for v in a)
        pd.concat([old[~old.pipeline.isin(pids)], pd.DataFrame(rows)], ignore_index=True).to_csv(f, index=False)
    section("split_lottery_fulltext", lottery_pipelines)

    section("robustness", lambda: robustness(tc, lambda s: reg["LR"].build(s, feats), feats).to_csv(d / "robustness_TCGA.csv", index=False))

    def cns5_task():
        rows = []
        for c, g in adj.groupby("cohort"):
            r = g[~g.type_axis.isin(["excluded", "unresolved"])].copy()
            r["y_cns5_gbm"] = r.cns5_category.str.startswith("Glioblastoma").astype(int)
            if r.y_cns5_gbm.nunique() < 2:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p_hist = cross_val_predict(reg["LR"].build(0, feats), r[feats], r.y_hist, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
                p_cns5 = cross_val_predict(reg["LR"].build(0, feats), r[feats], r.y_cns5_gbm, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
            rule = 1.0 - ((r.IDH1.fillna(0) + r.IDH2.fillna(0)) > 0).astype(float)
            rows.append(dict(cohort=c, n_resolved=len(r), cns5_gbm=int(r.y_cns5_gbm.sum()), hist_gbm=int(r.y_hist.sum()),
                             auc_LR_hist_label=roc_auc_score(r.y_hist, p_hist), auc_LR_cns5_label=roc_auc_score(r.y_cns5_gbm, p_cns5),
                             auc_IDHrule_hist=roc_auc_score(r.y_hist, rule), auc_IDHrule_cns5=roc_auc_score(r.y_cns5_gbm, rule)))
        pd.DataFrame(rows).to_csv(d / "cns5_label_task_EXPLORATORY.csv", index=False)
    section("cns5_label_task", cns5_task)

    def efficiency():
        rows, env = [], environment_record()
        names = [n for n, s in reg.items() if s.is_available and s.device == "cpu"]
        if args.smoke:
            names = names[:3]
        for n in names:
            r = measure_efficiency(lambda s, sp=reg[n]: sp.build(s, feats), tc[feats], tc.y_hist, repeats=1 if args.smoke else 3)
            rows.append(dict(model=n, kind="model", **r))
        for pid in (list(PIPELINES)[:1] if args.smoke else PIPELINES):
            r = measure_efficiency(lambda s, p=pid: build_pipeline(p, s, feats)[0], tc[feats], tc.y_hist, repeats=1 if args.smoke else 3)
            rows.append(dict(model=pid, kind="pipeline", **r))
        pd.DataFrame(rows).assign(hardware=f"{env['machine']} {env['system']}", python=env["python"]).to_csv(d / "efficiency_cpu.csv", index=False)
    section("efficiency", efficiency)

    summary_p.write_text(json.dumps(out, indent=1, default=float))
    record_run(d, args, {"sections_not_done": not_done})
    hash_outputs(d)
    if not_done:
        lg.warning(f"S5 NOT COMPLETE - sections left: {not_done}; attach this notebook's output and run again")
        sys.exit(3)
    lg.info("S5 done")


if __name__ == "__main__":
    main()
