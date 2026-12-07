"""Revision analysis (second review, comment 11): TCGA project (LGG vs GBM) as a possible batch confounder.

In TCGA the historical label equals the source project (TCGA-LGG or TCGA-GBM). Mutation calls could differ between projects for
technical reasons, so non-IDH signal might partly reflect batch. Checks (descriptive; label and project cannot be separated in TCGA):
 1. Mutation burden (cBioPortal MUTATION_COUNT, whole-exome) and tumour purity (ABSOLUTE) by project within IDH strata.
 2. H2 within IDH-wildtype tumours: logistic regression on age vs on age + sex + all genes, 5 x 5 stratified CV, Nadeau-Bengio 90%
    interval. Within IDH-wildtype, IDH carries no information, so this isolates the non-IDH increment. Repeated in MSK, which has no
    project split (one institution, one panel), as the unconfounded comparison.
 3. Leave-site-out validation, scheme stated: logistic regression on all predictors, GroupKFold(5) by tissue-source site, AUC of pooled
    out-of-fold predictions (each site holds one class, so per-site AUC is undefined), 2,000-patient bootstrap 95% interval; random
    stratified 5-fold CV for comparison.
Output: results/full/R1/project_confound.json, project_confound_h2_idhwt.csv
Usage: python tools/r1_project_confound.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from gaudit import config  # noqa: E402
from gaudit.models import predict_score, registry  # noqa: E402
from r1_stats import nb  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"


def clin_attr(study: str, attr: str) -> pd.Series:
    d = json.loads((ROOT / "data" / "raw" / "cbio" / f"{study}_clin_sample.json").read_text())
    s = {x["patientId"]: x["value"] for x in d if x["clinicalAttributeId"] == attr}
    return pd.to_numeric(pd.Series(s), errors="coerce")


def cv_delta(df: pd.DataFrame, base: list[str], full: list[str], reps: int = 5, k: int = 5) -> dict:
    reg = registry()
    d, a0, a1 = [], [], []
    for r in range(reps):
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=r).split(df, df.y_hist):
            Tr, Te = df.iloc[tr], df.iloc[te]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m0 = reg["LR"].build(r, base).fit(Tr[base], Tr.y_hist)
                m1 = reg["LR"].build(r, full).fit(Tr[full], Tr.y_hist)
            x0 = roc_auc_score(Te.y_hist, predict_score(m0, Te[base]))
            x1 = roc_auc_score(Te.y_hist, predict_score(m1, Te[full]))
            a0.append(x0), a1.append(x1), d.append(x1 - x0)
    d = np.asarray(d)
    m, lo, hi, p, _ = nb(d, len(df) / k, len(df) * (k - 1) / k, 0.90)
    return dict(n=len(df), n_lgg=int((df.y_hist == 0).sum()), n_gbm=int((df.y_hist == 1).sum()), auc_age=float(np.mean(a0)),
                auc_full=float(np.mean(a1)), delta=m, ci90=[lo, hi], p_nb=p)


def main() -> int:
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    res = {}
    T = A[A.cohort == "TCGA"].copy()
    T["mut_count"] = T.patient_id.map(clin_attr("lgggbm_tcga_pub", "MUTATION_COUNT"))
    T["purity"] = T.patient_id.map(clin_attr("lgggbm_tcga_pub", "PURITY_ABSOLUTE"))
    burden = []
    for idh, g in T[T.idh_cns5.isin(["mutant", "wildtype"])].groupby("idh_cns5"):
        for var in ("mut_count", "purity"):
            a, b = g[g.y_hist == 0][var].dropna(), g[g.y_hist == 1][var].dropna()
            if len(a) >= 5 and len(b) >= 5:
                burden.append(dict(idh=idh, variable=var, n_lgg_project=len(a), n_gbm_project=len(b), median_lgg=float(a.median()),
                                   median_gbm=float(b.median()), p_mannwhitney=float(stats.mannwhitneyu(a, b).pvalue)))
    res["burden_by_project_within_idh"] = burden

    genes = config.GENES20
    rows = []
    for cohort in ("TCGA", "MSK"):
        g = A[(A.cohort == cohort) & (A.idh_cns5 == "wildtype")].reset_index(drop=True)
        gs = [x for x in genes if x not in ("IDH1", "IDH2") and g[x].notna().all() and g[x].sum() >= 5]
        r = cv_delta(g, ["AGE"], ["AGE", "SEX_M"] + gs)
        rows.append(dict(cohort=cohort, stratum="IDH-wildtype", genes_used=len(gs), **r))
    H = pd.DataFrame(rows)
    res["h2_within_idh_wildtype"] = H.to_dict(orient="records")

    feats = config.SHARED_FEATURES
    reg = registry()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pg = cross_val_predict(reg["LR"].build(0, feats), T[feats], T.y_hist, cv=GroupKFold(5), groups=T.site, method="predict_proba")[:, 1]
        pr = cross_val_predict(reg["LR"].build(0, feats), T[feats], T.y_hist, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                               method="predict_proba")[:, 1]
    y = T.y_hist.values
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            bs.append((roc_auc_score(y[i], pg[i]), roc_auc_score(y[i], pr[i])))
    bs = np.asarray(bs)
    res["leave_site_out"] = dict(model="logistic regression, all predictors", scheme="GroupKFold(5) by tissue-source site; pooled out-of-fold AUC",
                                 n_sites=int(T.site.nunique()), auc_leave_site_out=float(roc_auc_score(y, pg)),
                                 ci95_leave_site_out=[float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                                 auc_random_cv=float(roc_auc_score(y, pr)),
                                 ci95_random_cv=[float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
                                 difference=float(roc_auc_score(y, pg) - roc_auc_score(y, pr)),
                                 ci95_difference=[float(np.percentile(bs[:, 0] - bs[:, 1], 2.5)), float(np.percentile(bs[:, 0] - bs[:, 1], 97.5))])
    res["call_set"] = ("TCGA mutation flags are those of the UCI table (built from the TCGA-LGG and TCGA-GBM projects); the merged "
                       "pan-glioma calls on cBioPortal (lgggbm_tcga_pub) cover only marker genes, so agreement is checked for EGFR and PDGFRA.")
    m = pd.DataFrame(json.loads((ROOT / "data" / "raw" / "cbio" / "lgggbm_tcga_pub_marker_mut.json").read_text()))
    m["gene"] = m.keyword.str.split().str[0]
    samp = pd.DataFrame(json.loads((ROOT / "data" / "raw" / "cbio" / "lgggbm_tcga_pub_clin_sample.json").read_text()))
    wes = set(samp[(samp.clinicalAttributeId == "WHOLE_EXOME_SEQUENCING") & samp.value.astype(str).str.lower().isin(["yes", "true", "1"])].patientId)
    W = T[T.patient_id.isin(wes)]
    agree = []
    for gene in ("EGFR", "PDGFRA"):
        joint = set(m[m.gene == gene].patientId)
        for y, proj in ((0, "TCGA-LGG"), (1, "TCGA-GBM")):
            t_ = W[W.y_hist == y]
            j, u = t_.patient_id.isin(joint), t_[gene] == 1
            agree.append(dict(gene=gene, project=proj, n=len(t_), joint_pos=int(j.sum()), uci_pos=int(u.sum()), both=int((j & u).sum()),
                              uci_sensitivity_vs_joint=float((j & u).sum() / max(j.sum(), 1)), share_uci_pos_confirmed=float((j & u).sum() / max(u.sum(), 1))))
    res["flag_agreement_by_project"] = agree
    H.to_csv(OUT / "project_confound_h2_idhwt.csv", index=False)
    (OUT / "project_confound.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
