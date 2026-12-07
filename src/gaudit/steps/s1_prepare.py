"""S1: cohort eligibility + harmonisation + WHO CNS5 adjudication + frozen patient-level splits + data checks.
Every count is checked against configs/expected_counts.json; any discrepancy STOPS the step (exit 2) and is written to data_checks.json
— nothing is silently corrected. Outputs: data/processed/<full|smoke>/{patients,eligibility,adjudication}.csv, splits_<cohort>.json,
results/<mode>/S1/{data_checks.json, cns5_summary.json, overlap.json, run_record.json}."""
from __future__ import annotations

import json
import sys

from .. import config
from ..cns5 import RULES_VERSION, adjudicate, summarise
from ..cohorts import build_all, overlap_report
from ..runtime import environment_record
from ..splits import load_frozen, outer_splits, save_splits, to_frozen
from .common import hash_outputs, logger, parse, processed_dir, record_run, run_dir


def check_counts(pats, elig, summ, exp) -> list[str]:
    errs = []
    for c, n in exp["included"].items():
        got = int((pats.cohort == c).sum())
        if got != n:
            errs.append(f"{c}: included {got} != expected {n}")
        got = int(pats[pats.cohort == c].y_hist.sum())
        if got != exp["gbm"][c]:
            errs.append(f"{c}: GBM {got} != expected {exp['gbm'][c]}")
        got = int((elig.cohort == c).sum())
        if got != exp["source_rows"][c]:
            errs.append(f"{c}: source rows {got} != expected {exp['source_rows'][c]}")
        for k, v in exp["discordance"][c].items():
            if summ[c][k] != v:
                errs.append(f"{c}: {k} {summ[c][k]} != expected {v}")
    if pats.patient_id.duplicated().any():
        errs.append("duplicate patient ids across the harmonised table")
    excl = elig[~elig.included]
    if excl.patient_id.isna().any() or excl.reason.isna().any():
        errs.append("exclusion records without patient id or reason")
    return errs


def main():
    args = parse(__doc__)
    d = run_dir(args, "S1")
    lg = logger(d, "s1_prepare")
    out = processed_dir(args); out.mkdir(parents=True, exist_ok=True)
    pats, elig = build_all()
    adj = adjudicate(pats)
    summ = summarise(adj)
    exp = config.load_json("expected_counts.json")
    errs = check_counts(adj, elig, summ, exp)
    ov = overlap_report(adj)
    if any(ov["cross_cohort_shared_ids"].values()):
        errs.append(f"cross-cohort patient-id overlap: {ov['cross_cohort_shared_ids']}")
    pats.to_csv(out / "patients.csv", index=False); elig.to_csv(out / "eligibility.csv", index=False); adj.to_csv(out / "adjudication.csv", index=False)
    e = config.load_json("experiment.json")
    reps, folds = (1, 3) if args.smoke else (e["outer_repeats"], e["outer_folds"])
    hashes, split_source = {}, {}
    frozen_dir = config.CONFIGS / "splits"
    for c in config.COHORTS:
        cdf = adj[adj.cohort == c].reset_index(drop=True)
        fz = frozen_dir / f"{c}.json"
        if not args.smoke and fz.exists():          # full runs: always use the committed splits (identical on every machine)
            sp, h, probs = load_frozen(fz, cdf.patient_id)
            errs.extend(probs)
            split_source[c] = f"frozen ({fz.relative_to(config.ROOT)})"
        else:
            sp = outer_splits(cdf, n_splits=folds, n_repeats=reps, seed=config.MASTER_SEED)
            split_source[c] = "generated"
            if not args.smoke:                       # first full run: write the frozen file (must be committed)
                frozen_dir.mkdir(parents=True, exist_ok=True)
                env = environment_record()
                fz.write_text(json.dumps(to_frozen(sp, {"cohort": c, "n_repeats": reps, "n_splits": folds, "seed": config.MASTER_SEED,
                                                        "created_with": {k: env.get(k) for k in ("python", "sklearn", "numpy")}}), indent=0))
                lg.warning(f"{c}: frozen splits created at {fz} - COMMIT this file so every machine uses the same splits")
        hashes[c] = save_splits(sp, out / f"splits_{c}.json")
    (d / "cns5_summary.json").write_text(json.dumps(summ, indent=1))
    (d / "overlap.json").write_text(json.dumps(ov, indent=1))
    checks = dict(status="PASS" if not errs else "FAIL", discrepancies=errs, rules_version=RULES_VERSION, split_hashes=hashes, split_source=split_source,
                  eligibility_excluded={c: g[~g.included].reason.value_counts().to_dict() for c, g in elig.groupby("cohort")})
    (d / "data_checks.json").write_text(json.dumps(checks, indent=1))
    record_run(d, args, {"split_hashes": hashes})
    hash_outputs(d)
    for c, s in summ.items():
        lg.info(f"{c}: included {s['included']}, type discordant {s['type_discordant']}/{s['type_resolved']}, grade discordant {s['grade_discordant']}/{s['grade_resolved']}, unresolved {s['unresolved']}")
    if errs:
        lg.error("DATA CHECK FAILED - discrepancies (not corrected): " + "; ".join(errs))
        sys.exit(2)
    lg.info("DATA CHECKS PASS")


if __name__ == "__main__":
    main()
