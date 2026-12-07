"""Cohort eligibility and harmonisation (one primary tumour per patient).

Outputs per cohort:
  eligibility: one row per source row/sample with `included` and `reason` (every exclusion is recorded with ids).
  patients:    one row per included patient with harmonised columns:
               cohort, patient_id, sample_id, y_hist (1 = historical GBM), hist_detail, AGE, SEX_M, RACE (TCGA only),
               20 genes (1/0; NaN = not assayed on that panel), panel, site, OS_T (months), OS_E (1 = death),
               idh_cns5, idh_source, codel, cdkn_hd, egfr_amp, tertp, chr710, h3_status, braf_v600e.
Historical label rules: GBM = glioblastoma / gliosarcoma; LGG = grade 2-3 astrocytoma, oligodendroglioma, oligoastrocytoma.
Mutation features: any non-silent call (as in the UCI 'MUTATED' flag). IDH for WHO CNS5 uses hotspots only (see cns5.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CBIO_STUDIES, GENES20, RAW

HIST_GBM = {"Glioblastoma Multiforme", "Glioblastoma", "Gliosarcoma"}
HIST_LGG = {"Anaplastic Astrocytoma", "Diffuse Astrocytoma", "Oligodendroglioma", "Anaplastic Oligodendroglioma",
            "Oligoastrocytoma", "Anaplastic Oligoastrocytoma", "Astrocytoma"}
RACE_CODE = {"white": 0, "black or african american": 1, "asian": 2, "american indian or alaska native": 3}
H3_PATTERN = r"K2[78]M|G3[45][RV]"


class Raw:
    """Lazy access to the raw cBioPortal/UCI files under RAW."""

    def __init__(self, raw: Path = RAW):
        self.raw = Path(raw)
        self.c = self.raw / "cbio"
        g = json.loads((self.c / "genes.json").read_text())
        self.genes = {r["entrezGeneId"]: r["hugoGeneSymbol"] for r in g}
        self.genes.update({v: k for k, v in json.loads((self.c / "marker_genes.json").read_text()).items()})

    def j(self, name):
        return json.loads((self.c / name).read_text())

    def wide(self, st, kind):
        d = pd.DataFrame(self.j(f"{st}_clin_{kind}.json"))
        idx = ["sampleId", "patientId"] if kind == "sample" else ["patientId"]
        return d.pivot_table(index=idx, columns="clinicalAttributeId", values="value", aggfunc="first").reset_index()

    def ids(self, st, suffix):
        p = self.c / f"{st}_{suffix}_ids.json"
        if not p.exists():
            return set()
        v = json.loads(p.read_text())
        return set(v or [])

    def muts(self, st):
        parts = [pd.DataFrame(self.j(f)) for f in (f"{st}_mut.json", f"{st}_marker_mut.json") if (self.c / f).exists()]
        m = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["sampleId", "entrezGeneId", "proteinChange", "mutationType"])
        m["gene"] = m.entrezGeneId.map(self.genes)
        return m.drop_duplicates(["sampleId", "gene", "proteinChange"]).reset_index(drop=True)

    def cna(self, st):
        p = self.c / f"{st}_marker_cna.json"
        c = pd.DataFrame(self.j(p.name)) if p.exists() else pd.DataFrame(columns=["sampleId", "entrezGeneId", "alteration"])
        c["gene"] = c.entrezGeneId.map(self.genes)
        return c

    def panels(self):
        return {p: {x["hugoGeneSymbol"] for x in self.j(f"panel_{p}.json")["genes"]} for p in ["IMPACT341", "IMPACT410", "IMPACT468"]}


def _hotspot_idh(m: pd.DataFrame) -> pd.Series:
    """Per sample: 'mutant' (IDH1 R132x / IDH2 R172x), 'non-canonical' (other IDH calls only) or 'wildtype'."""
    x = m[m.gene.isin(["IDH1", "IDH2"])].copy()
    pc = x.proteinChange.astype(str)
    x["hot"] = ((x.gene == "IDH1") & pc.str.startswith("R132")) | ((x.gene == "IDH2") & pc.str.startswith("R172"))
    agg = x.groupby("sampleId").hot.any()
    return agg.map({True: "mutant", False: "non-canonical"})


def _gene_matrix(m: pd.DataFrame, samples, panel_of=None, panels=None) -> pd.DataFrame:
    nm = m[~m.mutationType.astype(str).isin(["Silent"]) & m.gene.isin(GENES20)]
    mat = nm.groupby(["sampleId", "gene"]).size().unstack(fill_value=0).clip(upper=1)
    mat = mat.reindex(index=list(samples), columns=GENES20, fill_value=0).astype(float)
    if panel_of is not None:
        for s in mat.index:
            p = panel_of.get(s)
            if p in panels:
                for g in GENES20:
                    if g not in panels[p]:
                        mat.loc[s, g] = np.nan
    return mat


def _os(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    t = pd.to_numeric(df.get("OS_MONTHS"), errors="coerce")
    e = df.get("OS_STATUS").astype(str).str.startswith("1").astype(float)
    e[t.isna()] = np.nan
    return t, e


def build_tcga(raw: Raw) -> tuple[pd.DataFrame, pd.DataFrame]:
    u = pd.read_csv(raw.raw / "uci" / "raw" / "TCGA_GBM_LGG_Mutations_all.csv", encoding="utf-8-sig")
    st = CBIO_STUDIES["TCGA2016"]
    t16 = raw.wide(st, "sample").drop_duplicates("patientId").set_index("patientId")
    t16p = raw.wide(st, "patient").set_index("patientId")
    prof = {x.rsplit("-", 1)[0] for x in (raw.ids(st, "cna") or raw.ids(st, "gistic"))}
    c = raw.cna(st)
    c["pid"] = c.sampleId.str.rsplit("-", n=1).str[0]
    mm = raw.muts(st)
    mm["pid"] = mm.sampleId.str.rsplit("-", n=1).str[0]
    hd = set(c[c.gene.isin(["CDKN2A", "CDKN2B"]) & (c.alteration == -2)].pid)
    amp = set(c[(c.gene == "EGFR") & (c.alteration == 2)].pid)
    h3 = set(mm[mm.gene.isin(["H3-3A", "H3F3A"]) & mm.proteinChange.astype(str).str.match(H3_PATTERN)].pid)
    braf = set(mm[(mm.gene == "BRAF") & (mm.proteinChange == "V600E")].pid)
    elig, rows, seen = [], [], set()
    for _, r in u.iterrows():
        reason = None
        if r.astype(str).str.contains("--|not reported").any():
            reason = "excluded: missing value ('--'/'not reported') in UCI row"
        elif r.Case_ID in seen:
            reason = "excluded: duplicate Case_ID"
        seen.add(r.Case_ID)
        elig.append(dict(cohort="TCGA", row_id=r.Case_ID, patient_id=r.Case_ID, included=reason is None, reason=reason or "included"))
        if reason:
            continue
        pid = r.Case_ID
        s = t16.loc[pid] if pid in t16.index else pd.Series(dtype=object)
        p = str(r.Age_at_diagnosis).split()
        rec = dict(cohort="TCGA", patient_id=pid, sample_id=s.get("sampleId"), y_hist=int(r.Grade == "GBM"), hist_detail=r.Primary_Diagnosis,
                   AGE=float(p[0]) + (float(p[2]) / 365.25 if len(p) > 2 else 0.0), SEX_M=float(r.Gender == "Male"), RACE=RACE_CODE.get(r.Race, np.nan),
                   panel="WES", site=pid.split("-")[1],
                   idh_cns5={"Mutant": "mutant", "WT": "wildtype"}.get(s.get("IDH_STATUS")), idh_source="TCGA 2016 IDH_STATUS",
                   idh_uci=("mutant" if (r.IDH1 == "MUTATED" or r.IDH2 == "MUTATED") else "wildtype"),
                   codel={"IDHmut-codel": True, "IDHmut-non-codel": False}.get(s.get("IDH_CODEL_SUBTYPE")),
                   cdkn_hd=(pid in hd) if pid in prof else None, egfr_amp=(pid in amp) if pid in prof else None,
                   tertp={"Mutant": True, "WT": False}.get(s.get("TERT_PROMOTER_STATUS")),
                   chr710={"Gain chr 7 & loss chr 10": True, "No combined CNA": False}.get(s.get("CHR_7_GAIN_CHR_10_LOSS")),
                   h3_status="altered" if pid in h3 else "wildtype", braf_v600e=pid in braf)
        for g in GENES20:
            rec[g] = float(r[g] == "MUTATED")
        if pid in t16p.index:
            t, e = _os(t16p.loc[[pid]])
            rec["OS_T"], rec["OS_E"] = float(t.iloc[0]) if pd.notna(t.iloc[0]) else np.nan, float(e.iloc[0]) if pd.notna(e.iloc[0]) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(elig)


def build_msk(raw: Raw) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = CBIO_STUDIES["MSK"]
    d = raw.wide(st, "sample").merge(raw.wide(st, "patient"), on="patientId", how="left").sort_values(["patientId", "TUMOR_SURGERY_NUMBER", "sampleId"])
    mm, c, panels = raw.muts(st), raw.cna(st), raw.panels()
    prof = raw.ids(st, "cna") or set(d.sampleId)
    prom = set(mm[(mm.gene == "TERT") & (mm.mutationType == "5'Flank")].sampleId)
    hd = set(c[c.gene.isin(["CDKN2A", "CDKN2B"]) & (c.alteration == -2)].sampleId)
    amp = set(c[(c.gene == "EGFR") & (c.alteration == 2)].sampleId)
    h3 = set(mm[mm.gene.isin(["H3-3A", "H3F3A"]) & mm.proteinChange.astype(str).str.match(H3_PATTERN)].sampleId)
    braf = set(mm[(mm.gene == "BRAF") & (mm.proteinChange == "V600E")].sampleId)
    idh = _hotspot_idh(mm)
    elig, keep, first = [], [], set()
    for _, r in d.iterrows():
        reason = None
        if r.SAMPLE_TYPE != "Primary":
            reason = "excluded: recurrence specimen"
        elif r.patientId in first:
            reason = "excluded: additional primary specimen of same patient"
        elif str(r.GENE_PANEL).startswith("Foundation"):
            reason = "excluded: FoundationOne panel (gene coverage unknown)"
        elif r.CANCER_TYPE_DETAILED not in HIST_GBM | HIST_LGG:
            reason = f"excluded: histology not a typed adult diffuse glioma ({r.CANCER_TYPE_DETAILED})"
        if r.SAMPLE_TYPE == "Primary":
            first.add(r.patientId)
        elig.append(dict(cohort="MSK", row_id=r.sampleId, patient_id=r.patientId, included=reason is None, reason=reason or "included"))
        if reason is None:
            keep.append(r)
    k = pd.DataFrame(keep)
    mat = _gene_matrix(mm, k.sampleId, dict(zip(k.sampleId, k.GENE_PANEL)), panels)
    t, e = _os(k)
    rows = []
    for i, (_, r) in enumerate(k.iterrows()):
        sid, who = r.sampleId, str(r.WHO_CLASSIFICATION_OF_DX_TUMOR)
        codel = True if "1p/19q-codeleted" in who else (False if (("astrocytoma" in who.lower() and "IDH-mutant" in who) or "Glioblastoma, IDH-mutant" in who) else None)
        panel = r.GENE_PANEL
        rec = dict(cohort="MSK", patient_id=r.patientId, sample_id=sid, y_hist=int(r.CANCER_TYPE_DETAILED in HIST_GBM), hist_detail=r.CANCER_TYPE_DETAILED,
                   AGE=pd.to_numeric(r.AGE, errors="coerce"), SEX_M=float(str(r.SEX).lower() == "male"), RACE=np.nan, panel=panel, site="MSK",
                   idh_cns5=idh.get(sid, "wildtype"), idh_source="hotspot calls (IDH1 R132 / IDH2 R172)", idh_uci=None, codel=codel,
                   cdkn_hd=(sid in hd) if sid in prof else None, egfr_amp=(sid in amp) if sid in prof else None,
                   tertp=(sid in prom) if "TERT" in panels.get(panel, set()) else None, chr710=None,
                   h3_status="altered" if sid in h3 else ("wildtype" if ({"H3-3A", "H3F3A"} & panels.get(panel, set())) else "unmeasured"),
                   braf_v600e=sid in braf, OS_T=t.iloc[i], OS_E=e.iloc[i])
        rec.update(mat.loc[sid].to_dict())
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(elig)


def build_glass(raw: Raw, tcga_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = CBIO_STUDIES["GLASS"]
    d = raw.wide(st, "sample").merge(raw.wide(st, "patient"), on="patientId", how="left").sort_values("sampleId")
    mm, c = raw.muts(st), raw.cna(st)
    prof = raw.ids(st, "cna")
    hd = set(c[c.gene.isin(["CDKN2A", "CDKN2B"]) & (c.alteration == -2)].sampleId)
    amp = set(c[(c.gene == "EGFR") & (c.alteration == 2)].sampleId)
    h3 = set(mm[mm.gene.isin(["H3-3A", "H3F3A"]) & mm.proteinChange.astype(str).str.match(H3_PATTERN)].sampleId)
    braf = set(mm[(mm.gene == "BRAF") & (mm.proteinChange == "V600E")].sampleId)
    idh_calls = _hotspot_idh(mm)
    elig, keep, first = [], [], set()
    for _, r in d.iterrows():
        reason = None
        if r.CASE_PROJECT == "TCGA":
            reason = "excluded: TCGA patient (overlap with TCGA cohort)" + (" - present in UCI table" if r.patientId in tcga_ids else "")
        elif r.SAMPLE_TYPE != "Tumor Primary":
            reason = f"excluded: {r.SAMPLE_TYPE}"
        elif r.patientId in first:
            reason = "excluded: additional primary sample of same patient"
        elif r.CANCER_TYPE_DETAILED not in HIST_GBM | HIST_LGG:
            reason = f"excluded: histology without type ({r.CANCER_TYPE_DETAILED})"
        if reason is None:
            first.add(r.patientId)
        elig.append(dict(cohort="GLASS", row_id=r.sampleId, patient_id=r.patientId, included=reason is None, reason=reason or "included"))
        if reason is None:
            keep.append(r)
    k = pd.DataFrame(keep)
    mat = _gene_matrix(mm, k.sampleId)
    t, e = _os(k)
    rows = []
    for i, (_, r) in enumerate(k.iterrows()):
        sid = r.sampleId
        clin = {"IDHmut": "mutant", "IDHwt": "wildtype"}.get(r.IDH_STATUS)
        rec = dict(cohort="GLASS", patient_id=r.patientId, sample_id=sid, y_hist=int(r.CANCER_TYPE_DETAILED in HIST_GBM), hist_detail=r.CANCER_TYPE_DETAILED,
                   AGE=pd.to_numeric(r.AGE, errors="coerce"), SEX_M=float(str(r.SEX).lower() == "male"), RACE=np.nan, panel="WES/WGS", site=r.TISSUE_SOURCE,
                   idh_cns5=clin or idh_calls.get(sid, "wildtype"), idh_source=f"clinical IDH_STATUS={r.IDH_STATUS}; calls={idh_calls.get(sid, 'wildtype')}",
                   idh_uci=None, codel={"IDHmut-codel": True, "IDHmut-noncodel": False}.get(r.IDH_CODEL_STATUS),
                   cdkn_hd=(sid in hd) if sid in prof else None, egfr_amp=(sid in amp) if sid in prof else None, tertp=None, chr710=None,
                   h3_status="altered" if sid in h3 else "wildtype", braf_v600e=sid in braf, OS_T=t.iloc[i], OS_E=e.iloc[i])
        rec.update(mat.loc[sid].to_dict())
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(elig)


def build_all(raw_dir: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = Raw(raw_dir)
    t, et = build_tcga(raw)
    m, em = build_msk(raw)
    g, eg = build_glass(raw, set(t.patient_id))
    pats = pd.concat([t, m, g], ignore_index=True)
    elig = pd.concat([et, em, eg], ignore_index=True)
    return pats, elig


def overlap_report(pats: pd.DataFrame) -> dict:
    """Patient-id overlap between cohorts (after exclusions) and duplicate ids within cohorts."""
    rep = {"within_cohort_duplicates": {c: int(g.patient_id.duplicated().sum()) for c, g in pats.groupby("cohort")}}
    ids = {c: set(g.patient_id) for c, g in pats.groupby("cohort")}
    rep["cross_cohort_shared_ids"] = {f"{a}-{b}": len(ids[a] & ids[b]) for a in ids for b in ids if a < b}
    return rep
