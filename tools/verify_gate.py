"""Re-verify the gate facts from raw data with exact ids (never accepts numbers because they match a previous report).
Writes results/verification/: eligibility with ids per cohort, excluded-id lists per reason, discordant-id lists, a diff against the gate-time
patient file (plan_build/feasibility/results/gate_a/adjudication.csv, if present), and the reference-study reconstruction check.
Usage: python tools/verify_gate.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit import config  # noqa: E402
from gaudit.reference import reconstruct  # noqa: E402
from gaudit.cns5 import adjudicate, summarise  # noqa: E402
from gaudit.cohorts import build_all, overlap_report  # noqa: E402
from gaudit.steps.s1_prepare import check_counts  # noqa: E402


def main() -> int:
    out = ROOT / "results" / "verification"
    out.mkdir(parents=True, exist_ok=True)
    pats, elig = build_all()
    adj = adjudicate(pats)
    summ = summarise(adj)
    errs = check_counts(adj, elig, summ, config.load_json("expected_counts.json"))
    elig.to_csv(out / "eligibility_all_rows_with_ids.csv", index=False)
    for (c, reason), g in elig[~elig.included].groupby(["cohort", "reason"]):
        pass
    excl = elig[~elig.included][["cohort", "row_id", "patient_id", "reason"]].sort_values(["cohort", "reason", "row_id"])
    excl.to_csv(out / "excluded_ids_by_reason.csv", index=False)
    disc = adj[adj.type_axis.str.startswith("discordant") | adj.grade_axis.str.startswith("discordant")]
    disc[["cohort", "patient_id", "sample_id", "y_hist", "idh_cns5", "codel", "cdkn_hd", "egfr_amp", "tertp", "chr710", "cns5_category", "type_axis", "grade_axis", "review_flags"]] \
        .to_csv(out / "discordant_patient_ids.csv", index=False)
    adj[adj.cns5_category.str.startswith("UNRESOLVED")][["cohort", "patient_id", "cns5_category"]].to_csv(out / "unresolved_patient_ids.csv", index=False)
    diff = {}
    gate = ROOT / "plan_build" / "feasibility" / "results" / "gate_a" / "adjudication.csv"
    if gate.exists():
        g = pd.read_csv(gate)
        m = adj.merge(g, on=["cohort", "patient_id"], suffixes=("", "_gate"), how="outer", indicator=True)
        diff["patients_only_in_one_file"] = int((m["_merge"] != "both").sum())
        k = lambda s: s.astype(str).str.split(":").str[0].str.split(" ").str[0].replace({"consistent": "concordant", "consistent-type": "concordant"})
        both = m[m["_merge"] == "both"]
        changed = both[(k(both.type_axis) != k(both.type_axis_gate)) | (k(both.grade_axis) != k(both.grade_axis_gate))]
        changed[["cohort", "patient_id", "cns5_category", "cns5_category_gate", "type_axis", "type_axis_gate", "grade_axis", "grade_axis_gate"]].to_csv(out / "diff_vs_gate_time_file.csv", index=False)
        diff["patients_with_changed_axis"] = len(changed)
    rec = reconstruct()
    report = dict(count_check="PASS" if not errs else "FAIL", discrepancies=errs, summary=summ, overlap=overlap_report(adj), diff_vs_gate_file=diff,
                  rs_seed42_acc=rec["reconstructed"]["acc"], rs_seed42_correct=rec["reconstructed"]["tn"] + rec["reconstructed"]["tp"],
                  n_excluded_rows=int((~elig.included).sum()), n_discordant=len(disc))
    (out / "verification_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "summary"}, indent=1, default=str))
    return 0 if not errs else 2


if __name__ == "__main__":
    sys.exit(main())
