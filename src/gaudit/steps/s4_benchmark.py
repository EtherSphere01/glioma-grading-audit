"""S4: full fair benchmark (25 models + 8 published pipelines in fair mode), nested CV on frozen splits per cohort.
Designed for Kaggle (GPU models: --device gpu). Resumable unit store; stops cleanly before the 11 h limit and ends NOT COMPLETE.
DO NOT run the full benchmark locally (approval required). Local use: --smoke only."""
from __future__ import annotations

import json
import sys

import pandas as pd

from .. import config
from ..metrics import clf_metrics
from ..models import NO_PROBA, registry
from ..pipelines import PIPELINES, SPEC_VERSION, build as build_pipeline, grid_for
from ..pipelines_a1 import A1_PIPELINES, A1_SPEC, a1_features, build_a1, grid_a1
from ..ablation import ABL_SPEC, build_variant, variant_id, variants
from ..protocol import nested_cv, smoke_grid
from ..runtime import out_of_time
from ..splits import load_splits
from .common import hash_outputs, load_patients, logger, parse, processed_dir, record_run, run_dir


def extra(ap):
    ap.add_argument("--cohorts", default="TCGA,MSK,GLASS")
    ap.add_argument("--models", default="all", help="comma list, 'all', 'pipelines' (P1-P8), 'a1' (addendum A1) or 'ablation' (A1 section 5; use with --cohorts TCGA)")
    ap.add_argument("--device", choices=["cpu", "gpu", "any"], default="any")


def main():
    args = parse(__doc__, extra)
    d = run_dir(args, "S4")
    lg = logger(d, "s4_benchmark")
    adj = load_patients(args)
    reg = registry()
    feats = config.SHARED_FEATURES
    names = (list(reg) + list(PIPELINES) if args.models == "all" else list(PIPELINES) if args.models == "pipelines"
             else list(A1_PIPELINES) if args.models == "a1" else [variant_id(n, c) for n, c in variants()] if args.models == "ablation"
             else args.models.split(","))
    abl = {variant_id(n, c): (n, c) for n, c in variants()}
    if args.smoke and args.models == "all":
        names = ["IDH_rule", "LR_age_IDH", "LR", "P6_oversampling_ensemble"]
    status, rows = {}, []
    for cohort in args.cohorts.split(","):
        df = adj[adj.cohort == cohort].reset_index(drop=True)
        splits, h = load_splits(processed_dir(args) / f"splits_{cohort}.json")
        if not args.smoke and len({sp["repeat"] for sp in splits}) < 3:
            lg.error("refusing full run with < 3 outer repeats (seed policy)"); sys.exit(1)
        for name in names:
            if out_of_time():
                status[f"{cohort}|{name}"] = "NOT COMPLETE (time budget)"; continue
            feats = config.SHARED_FEATURES
            spec_v = SPEC_VERSION.get(name, "")
            if name in abl:
                base, comp = abl[name]
                feats = a1_features(cohort, config.SHARED_FEATURES) if base in A1_PIPELINES else config.SHARED_FEATURES
                make, dev, spec_v = (lambda s, b=base, c=comp, f=feats: build_variant(b, c, s, f)[0]), "cpu", ABL_SPEC
                grid = build_variant(base, comp, 0, feats)[1]
                grid = smoke_grid(grid) if args.smoke else grid
            elif name in A1_PIPELINES:
                feats = a1_features(cohort, config.SHARED_FEATURES)
                make, dev, spec_v = (lambda s, n=name, f=feats: build_a1(n, s, f)[0]), "cpu", A1_SPEC
                grid = smoke_grid(grid_a1(name)) if args.smoke else grid_a1(name)
            elif name in PIPELINES:
                make, dev = (lambda s, n=name: build_pipeline(n, s, feats)[0]), "cpu"
                grid = grid_for(name, make(0))
                grid = smoke_grid(grid) if args.smoke else grid
            else:
                spec = reg[name]
                if not spec.enabled:
                    status[f"{cohort}|{name}"] = f"skipped: {spec.note}"; continue
                if not spec.is_available:
                    status[f"{cohort}|{name}"] = f"skipped: requires {spec.requires}"; continue
                make, grid, dev = (lambda s, sp=spec: sp.build(s, feats)), (smoke_grid(spec.grid) if args.smoke else spec.grid), spec.device
            if args.device != "any" and dev != args.device:
                continue
            try:
                pr = nested_cv(df, name, make, grid, splits, h, feats, d / "units" / cohort, spec=spec_v)
            except Exception as e:  # noqa: BLE001
                status[f"{cohort}|{name}"] = f"FAILED: {type(e).__name__}: {e}"; lg.error(f"{cohort}|{name} " + status[f"{cohort}|{name}"]); continue
            n_units = pr.groupby(["repeat", "fold"]).ngroups
            status[f"{cohort}|{name}"] = "complete" if n_units == len(splits) else f"partial {n_units}/{len(splits)}"
            for (rp, fo), g in pr.groupby(["repeat", "fold"]):
                rows.append(dict(cohort=cohort, model=name, repeat=rp, fold=fo, **clf_metrics(g.y, g.p, proba=name not in NO_PROBA)))
            pr.assign(cohort=cohort).to_csv(d / f"pred_{cohort}_{name}.csv", index=False)
    pd.DataFrame(rows).to_csv(d / "fold_metrics.csv", index=False)
    (d / "status.json").write_text(json.dumps(status, indent=1))
    complete = all(v in ("complete",) or v.startswith("skipped") for v in status.values())
    record_run(d, args, {"complete": complete})
    hash_outputs(d)
    lg.info("S4 " + ("COMPLETE" if complete else "NOT COMPLETE - re-run with the previous output attached to resume"))
    if not complete and any(v.startswith(("NOT COMPLETE", "partial")) for v in status.values()):
        sys.exit(3)  # NOT COMPLETE: resume by attaching this notebook's own output
    if any(v.startswith("FAILED") for v in status.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
