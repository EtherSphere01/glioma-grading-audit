"""Rule-based WHO CNS5 diagnostic reclassification / discordance (Louis et al. 2021, doi:10.1093/neuonc/noab106).

Applied only where deciding markers are measured; missing markers -> UNRESOLVED (never counted as discordance).
Rules (version RULES_VERSION):
  out of scope: H3 K27M/G34 altered; age < 18 (paediatric-type possible)
  IDH-mutant (hotspot) & 1p/19q-codeleted         -> Oligodendroglioma, IDH-mutant, 1p/19q-codeleted (grade 2-3)
  IDH-mutant, 1p/19q-intact                        -> Astrocytoma, IDH-mutant: grade 4 if CDKN2A/B homozygous deletion or histological GBM, else grade 2-3
  IDH-wildtype                                      -> Glioblastoma, IDH-wildtype if histological GBM or TERTp mutation, EGFR amplification or +7/-10;
                                                       'IDH-wt diffuse glioma, NEC' if all three measured negative; else UNRESOLVED
Axes: TYPE (historical GBM vs CNS5 glioblastoma) and GRADE (historical grade 4 vs CNS5 grade 4).
Results require neuropathologist confirmation; wording: 'WHO CNS5 diagnostic reclassification/discordance under rule-based adjudication'."""
from __future__ import annotations

import pandas as pd

RULES_VERSION = "cns5-rules-v1 (frozen with Plan v4)"


def _b(v):
    """Normalise tri-state marker values (True/False/None/NaN)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return bool(v)


def adjudicate_row(r: dict) -> dict:
    flags = []
    if r.get("h3_status") == "altered":
        return dict(cns5_category="OUT OF SCOPE: H3-altered", type_axis="excluded", grade_axis="excluded", review_flags="H3 altered")
    age = r.get("AGE")
    if age is not None and not pd.isna(age) and age < 18:
        return dict(cns5_category="OUT OF SCOPE: age < 18 (paediatric-type possible)", type_axis="excluded", grade_axis="excluded", review_flags="age<18")
    if r.get("h3_status") == "unmeasured":
        flags.append("H3 not assayed")
    if r.get("braf_v600e"):
        flags.append("BRAF V600E (review: PXA / epithelioid GBM)")
    hist_gbm = int(r["y_hist"]) == 1
    idh = r.get("idh_cns5")
    if idh not in ("mutant", "wildtype"):
        return dict(cns5_category="UNRESOLVED: IDH unknown or non-canonical", type_axis="unresolved", grade_axis="unresolved", review_flags="; ".join(flags))
    codel, cdkn, tert, egfr, c710 = (_b(r.get(k)) for k in ("codel", "cdkn_hd", "tertp", "egfr_amp", "chr710"))
    if idh == "mutant":
        if codel is True:
            cat, gbm, g4 = "Oligodendroglioma, IDH-mutant, 1p/19q-codeleted", False, False
        elif codel is None and not hist_gbm:
            return dict(cns5_category="UNRESOLVED: IDH-mutant, 1p/19q unknown", type_axis="concordant (not GBM either way)", grade_axis="unresolved", review_flags="; ".join(flags))
        elif cdkn is True or hist_gbm:
            cat, gbm, g4 = "Astrocytoma, IDH-mutant, grade 4" + (" (CDKN2A/B homdel)" if cdkn is True else " (histology)"), False, True
        elif cdkn is None:
            return dict(cns5_category="UNRESOLVED: astrocytoma IDH-mutant, CDKN2A/B not profiled", type_axis="concordant", grade_axis="unresolved", review_flags="; ".join(flags))
        else:
            cat, gbm, g4 = "Astrocytoma, IDH-mutant, grade 2-3", False, False
    else:
        mol = {"TERTp": tert, "EGFR amp": egfr, "+7/-10": c710}
        if hist_gbm or any(v is True for v in mol.values()):
            pos = [k for k, v in mol.items() if v is True]
            cat = "Glioblastoma, IDH-wildtype" + ("" if hist_gbm else f" (molecular: {'/'.join(pos)})")
            gbm, g4 = True, True
        elif all(v is False for v in mol.values()):
            cat, gbm, g4 = "IDH-wildtype diffuse glioma, NEC", False, False
            flags.append("NEC: needs neuropathology")
        else:
            return dict(cns5_category="UNRESOLVED: IDH-wildtype, molecular GBM markers partly unmeasured", type_axis="unresolved", grade_axis="unresolved", review_flags="; ".join(flags))
    type_axis = "concordant" if gbm == hist_gbm else ("discordant: historical GBM -> not glioblastoma (CNS5)" if hist_gbm else "discordant: historical LGG -> glioblastoma (CNS5)")
    grade_axis = "concordant" if g4 == hist_gbm else ("discordant: historical grade 4 -> CNS5 grade 2-3" if hist_gbm else "discordant: historical grade 2-3 -> CNS5 grade 4")
    return dict(cns5_category=cat, type_axis=type_axis, grade_axis=grade_axis, review_flags="; ".join(flags))


def adjudicate(pats: pd.DataFrame) -> pd.DataFrame:
    res = pd.DataFrame([adjudicate_row(r) for r in pats.to_dict("records")], index=pats.index)
    out = pd.concat([pats, res], axis=1)
    out["needs_neuropath_review"] = (out.review_flags.astype(str).str.len() > 0) | out.type_axis.str.startswith("discordant") \
        | out.grade_axis.str.startswith("discordant") | out.cns5_category.str.startswith("UNRESOLVED")
    out["cns5_rules_version"] = RULES_VERSION
    return out


def summarise(adj: pd.DataFrame) -> dict:
    s = {}
    for c, g in adj.groupby("cohort"):
        a = g[g.type_axis != "excluded"]
        n_type = int((~a.type_axis.isin(["unresolved"])).sum())
        n_grade = int((a.grade_axis != "unresolved").sum())
        dt, dg = int(a.type_axis.str.startswith("discordant").sum()), int(a.grade_axis.str.startswith("discordant").sum())
        s[c] = dict(included=len(g), excluded_scope=int((g.type_axis == "excluded").sum()),
                    type_resolved=n_type, type_discordant=dt, grade_resolved=n_grade, grade_discordant=dg,
                    any_axis_discordant=int((a.type_axis.str.startswith("discordant") | a.grade_axis.str.startswith("discordant")).sum()),
                    unresolved=int(a.cns5_category.str.startswith("UNRESOLVED").sum()), needs_review=int(g.needs_neuropath_review.sum()),
                    categories=g.cns5_category.value_counts().to_dict())
    return s
