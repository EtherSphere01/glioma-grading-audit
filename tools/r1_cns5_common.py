"""Revision analysis (second review, comment 12): WHO CNS5 conflict rates on markers measured in every cohort.

TERT promoter status is missing in GLASS (and partly in TCGA), and chromosome +7/-10 is missing in MSK and GLASS, so the molecular-GBM
rule can fire less often there and cross-cohort conflict rates are not comparable. Here every cohort is re-adjudicated with the same
common marker set (IDH, 1p/19q, CDKN2A/B homozygous deletion, EGFR amplification): TERTp and +7/-10 are treated as absent, so
'historical LGG -> molecular glioblastoma' counts are lower bounds and identical in definition across cohorts. TCGA is also reported
under its full marker set to show how much the rate depends on marker coverage.
Output: results/full/R1/cns5_common_markers.csv, cns5_marker_availability.csv
Usage: python tools/r1_cns5_common.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit.cns5 import adjudicate_row  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
MARKERS = {"idh_cns5": "IDH", "codel": "1p/19q", "cdkn_hd": "CDKN2A/B HD", "egfr_amp": "EGFR amp", "tertp": "TERTp", "chr710": "+7/-10"}


def classify(df: pd.DataFrame) -> dict:
    res = pd.DataFrame([adjudicate_row(r) for r in df.to_dict("records")], index=df.index)
    d = pd.concat([df[["y_hist", "idh_cns5"]], res], axis=1)
    d = d[d.type_axis != "excluded"]
    resolvable = d[~d.type_axis.isin(["unresolved"])]
    lgg_gbm = resolvable.type_axis.str.contains("historical LGG -> glioblastoma")
    gbm_lower = resolvable.type_axis.str.contains("historical GBM -> not glioblastoma") & ~resolvable.cns5_category.str.startswith("Astrocytoma, IDH-mutant, grade 4")
    naming = resolvable.type_axis.str.contains("historical GBM -> not glioblastoma") & resolvable.cns5_category.str.startswith("Astrocytoma, IDH-mutant, grade 4")
    n = len(resolvable)
    return dict(type_resolvable=n, biological_lgg_to_gbm=int(lgg_gbm.sum()), biological_gbm_to_lower=int(gbm_lower.sum()), naming_only=int(naming.sum()),
                biological_pct=100 * (lgg_gbm.sum() + gbm_lower.sum()) / n, naming_pct=100 * naming.sum() / n,
                unresolved=int((d.type_axis == "unresolved").sum()))


def main() -> int:
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    avail = A.groupby("cohort")[list(MARKERS)].agg(lambda s: s.notna().mean()).rename(columns=MARKERS)
    avail.to_csv(OUT / "cns5_marker_availability.csv")
    rows = []
    for cohort, g in A.groupby("cohort"):
        g = g.copy()
        if cohort == "TCGA":
            rows.append(dict(cohort=cohort, rule_set="full (cohort's own markers)", **classify(g)))
        c = g.copy()
        c["tertp"], c["chr710"] = False, False          # common marker set: TERTp and +7/-10 not used -> lower bound
        rows.append(dict(cohort=cohort, rule_set="common markers (IDH, 1p/19q, CDKN2A/B, EGFR amp)", **classify(c)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "cns5_common_markers.csv", index=False)
    print(avail.round(2).to_string())
    print(R.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
