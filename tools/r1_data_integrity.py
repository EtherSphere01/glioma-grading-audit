"""Revision R1: data-integrity checks (reviewer comments 22-25).

Outputs in results/full/R1/:
- gene_coverage.csv        per gene x cohort: n assayed, n mutated, prevalence among assayed (comment 23)
- mutation_types.csv       variant classes that count as 'mutated' (non-silent) per cohort, for the 20 genes (comment 23)
- fingerprint_duplicates.csv / .json  cross-cohort near-duplicate patients by clinical-genomic fingerprint (comment 22): same sex,
                           |age difference| <= 1 year, identical 17-gene vector (genes measured in all cohorts) with >= 2 mutations
- msk_codel_parse.csv      every distinct MSK WHO-diagnosis text with the parsed 1p/19q value and its count (exhaustive validation of
                           the text rule, comment 24)
- data_dictionary.csv      source field -> harmonised variable per cohort (comment 24)
- cohort_flow.csv          per cohort: source rows -> included -> adult -> CNS5 resolvable -> survival-eligible -> IDH-wildtype, and
                           the IDH definitions behind each IDH-wildtype count used in the paper (comment 25)
Usage: python tools/r1_data_integrity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit.cohorts import Raw  # noqa: E402
from gaudit.config import CBIO_STUDIES, GENES20  # noqa: E402

PROC = ROOT / "data" / "processed" / "full"
OUT = ROOT / "results" / "full" / "R1"
SHARED = [g for g in GENES20 if g not in ("MUC16", "CSMD3", "FAT4")]


def coverage(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in P.groupby("cohort"):
        for gene in GENES20:
            v = g[gene]
            rows.append(dict(cohort=c, gene=gene, n=len(v), n_assayed=int(v.notna().sum()), n_mutated=int((v == 1).sum()),
                             prevalence_assayed=float((v == 1).sum() / v.notna().sum()) if v.notna().any() else np.nan))
    return pd.DataFrame(rows)


def mutation_types(raw: Raw, P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, st in (("MSK", CBIO_STUDIES["MSK"]), ("GLASS", CBIO_STUDIES["GLASS"])):
        m = raw.muts(st)
        m = m[m.gene.isin(GENES20) & m.sampleId.isin(set(P[P.cohort == c].sample_id))]
        for t, n in m.mutationType.astype(str).value_counts().items():
            rows.append(dict(cohort=c, mutation_type=t, n_calls=int(n), counted_as_mutated=t != "Silent"))
    rows.append(dict(cohort="TCGA", mutation_type="UCI MUTATED flag (non-silent TCGA calls)", n_calls=np.nan, counted_as_mutated=True))
    return pd.DataFrame(rows)


def fingerprints(P: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    X = P[["cohort", "patient_id", "SEX_M", "AGE", "y_hist"] + SHARED].copy()
    X["vec"] = X[SHARED].fillna(0).astype(int).astype(str).agg("".join, axis=1)
    X["nmut"] = X[SHARED].fillna(0).sum(axis=1)
    X = X[X.nmut >= 2]
    hits = []
    cohorts = sorted(X.cohort.unique())
    for i, a in enumerate(cohorts):
        for b in cohorts[i + 1:]:
            m = X[X.cohort == a].merge(X[X.cohort == b], on=["vec", "SEX_M"], suffixes=("_a", "_b"))
            m = m[(m.AGE_a - m.AGE_b).abs() <= 1]
            for r in m.itertuples():
                hits.append(dict(cohort_a=a, patient_a=r.patient_id_a, cohort_b=b, patient_b=r.patient_id_b, sex_m=r.SEX_M,
                                 age_a=r.AGE_a, age_b=r.AGE_b, n_mut=int(r.nmut_a), same_label=bool(r.y_hist_a == r.y_hist_b)))
    h = pd.DataFrame(hits)
    # chance baseline: the same rule applied within a cohort between different patients (two different people can share a profile)
    within = 0
    for c, g in X.groupby("cohort"):
        mm = g.merge(g, on=["vec", "SEX_M"])
        mm = mm[(mm.patient_id_x < mm.patient_id_y) & ((mm.AGE_x - mm.AGE_y).abs() <= 1)]
        within += len(mm)
    pairs_between = {f"{a}-{b}": int(((h.cohort_a == a) & (h.cohort_b == b)).sum()) if len(h) else 0
                     for i, a in enumerate(cohorts) for b in cohorts[i + 1:]}
    return h, dict(rule="same sex, |age diff| <= 1 y, identical 17-gene vector with >= 2 mutations", pairs_between=pairs_between,
                   pairs_within_cohorts_same_rule=within, n_patients_with_ge2_mut={c: int((X.cohort == c).sum()) for c in cohorts})


def msk_codel(raw: Raw, P: pd.DataFrame) -> pd.DataFrame:
    st = CBIO_STUDIES["MSK"]
    d = raw.wide(st, "sample").merge(raw.wide(st, "patient"), on="patientId", how="left")
    d = d[d.sampleId.isin(set(P[P.cohort == "MSK"].sample_id))]
    pm = P[P.cohort == "MSK"].set_index("sample_id")
    rows = []
    for who, g in d.groupby(d.WHO_CLASSIFICATION_OF_DX_TUMOR.astype(str)):
        vals = pm.loc[g.sampleId, "codel"].astype(str).value_counts().to_dict()
        rows.append(dict(who_text=who, n=len(g), parsed_codel=json.dumps(vals),
                         idh_hotspot_mutant=int((pm.loc[g.sampleId, "idh_cns5"] == "mutant").sum())))
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def dictionary() -> pd.DataFrame:
    r = [
        ("y_hist", "UCI Grade (GBM vs LGG)", "CANCER_TYPE_DETAILED (Glioblastoma/Gliosarcoma vs grade 2-3 astrocytoma/oligodendroglioma/oligoastrocytoma)", "CANCER_TYPE_DETAILED (same rule)"),
        ("AGE", "UCI Age_at_diagnosis (years + days)", "AGE = cBioPortal 'Diagnosis Age'", "AGE (age at initial diagnosis)"),
        ("SEX_M", "UCI Gender", "SEX", "SEX"),
        ("RACE", "UCI Race (sensitivity only)", "not available", "not available"),
        ("20 genes", "UCI MUTATED/NOT_MUTATED flags", "cBioPortal mutations, any non-silent call; NaN if the gene is not on the sample's IMPACT panel", "cBioPortal mutations, any non-silent call (WES/WGS)"),
        ("IDH (CNS5)", "UCI IDH1/IDH2 + TCGA hotspot calls", "hotspot calls IDH1 R132 / IDH2 R172", "clinical IDH_STATUS, else hotspot calls"),
        ("1p/19q", "TCGA 2016 clinical (codeletion)", "parsed from WHO_CLASSIFICATION_OF_DX_TUMOR text (exhaustive table msk_codel_parse.csv)", "IDH_CODEL_STATUS"),
        ("CDKN2A/B HD, EGFR amp", "cBioPortal CNA (-2 / +2)", "cBioPortal CNA (-2 / +2)", "cBioPortal CNA (-2 / +2)"),
        ("TERTp", "TCGA 2016 clinical", "TERT 5'Flank call if TERT on panel", "not available"),
        ("+7/-10", "TCGA 2016 clinical", "not available", "not available"),
        ("OS_T, OS_E", "TCGA 2016 OS_MONTHS / OS_STATUS", "OS_MONTHS / OS_STATUS", "OS_MONTHS / OS_STATUS"),
        ("specimen", "one row per UCI case", "first primary specimen per patient; recurrences and FoundationOne panels excluded", "Tumor Primary (initial tumour) only; TCGA-project patients excluded"),
    ]
    return pd.DataFrame(r, columns=["harmonised", "TCGA", "MSK", "GLASS"])


def flow(P: pd.DataFrame, E: pd.DataFrame, adj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in P.groupby("cohort"):
        e = E[E.cohort == c]
        a = adj[adj.cohort == c]
        surv_any = g.OS_T.notna() & g.OS_E.notna()
        surv = surv_any & (g.OS_T > 0)
        idh_wt_cns5 = g.idh_cns5 == "wildtype"
        idh_wt_feat = (g.IDH1.fillna(0) == 0) & (g.IDH2.fillna(0) == 0)
        rows.append(dict(cohort=c, source_rows=len(e), included=len(g), adult=int((g.AGE >= 18).sum()),
                         cns5_resolvable_type=int(a.type_conflict.notna().sum()) if "type_conflict" in a else np.nan,
                         survival_any=int(surv_any.sum()), survival_os_gt0=int(surv.sum()),
                         idhwt_hotspot_all=int(idh_wt_cns5.sum()), idhwt_features_all=int(idh_wt_feat.sum()),
                         idhwt_hotspot_surv=int((idh_wt_cns5 & surv).sum()), idhwt_features_surv=int((idh_wt_feat & surv).sum()),
                         idhwt_hotspot_surv_gbm=int((idh_wt_cns5 & surv & (g.y_hist == 1)).sum()),
                         idhwt_hotspot_surv_lgg=int((idh_wt_cns5 & surv & (g.y_hist == 0)).sum()),
                         idhwt_hotspot_all_gbm=int((idh_wt_cns5 & (g.y_hist == 1)).sum()),
                         idhwt_hotspot_all_lgg=int((idh_wt_cns5 & (g.y_hist == 0)).sum())))
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(PROC / "patients.csv")
    E = pd.read_csv(PROC / "eligibility.csv")
    adj = pd.read_csv(PROC / "adjudication.csv")
    raw = Raw()
    coverage(P).to_csv(OUT / "gene_coverage.csv", index=False)
    mutation_types(raw, P).to_csv(OUT / "mutation_types.csv", index=False)
    h, fs = fingerprints(P)
    h.to_csv(OUT / "fingerprint_duplicates.csv", index=False)
    (OUT / "fingerprint_duplicates.json").write_text(json.dumps(fs, indent=1))
    msk_codel(raw, P).to_csv(OUT / "msk_codel_parse.csv", index=False)
    dictionary().to_csv(OUT / "data_dictionary.csv", index=False)
    fl = flow(P, E, adj)
    fl.to_csv(OUT / "cohort_flow.csv", index=False)
    print(json.dumps(fs, indent=1))
    print(fl.T.to_string())
    print(list(adj.columns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
