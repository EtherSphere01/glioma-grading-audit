"""S3b: CGGA as a 4th, fully independent cohort (historical LGG/GBM label; shared features: age, sex, 20 genes).

  transport   train on TCGA, MSK, GLASS (inner tuning on the source only) -> predict CGGA primary tumours (main) and all 195 samples
              (sensitivity, as used by P3); and CGGA primary -> each other cohort. Essential models + the P3 pipeline (its published CGGA
              AUC is 0.794 on all 195 samples).
  internal    nested CV inside CGGA primary tumours (frozen splits configs/splits/CGGA.json, 5 x 5, inner 4-fold) for the essential models
              and all eight published pipelines (P8 reports a within-CGGA CV accuracy of 0.797 on its own 286-patient extract).
No WHO CNS5 audit (markers not available). Exit codes: 0 complete, 3 not complete (time budget; resume by attaching the output)."""
from __future__ import annotations

import json
import sys

import pandas as pd

from .. import cgga, config
from ..analyses import transport_metrics
from ..metrics import clf_metrics
from ..models import ESSENTIAL, NO_PROBA, registry
from ..pipelines import PIPELINES, SPEC_VERSION, build as build_pipeline, grid_for
from ..protocol import external, nested_cv, smoke_grid
from ..runtime import out_of_time
from ..splits import load_frozen, outer_splits
from .common import hash_outputs, load_patients, logger, parse, record_run, run_dir

SOURCES = ["TCGA", "MSK", "GLASS"]
TRANSPORT_PIPELINES = ["P3_RFE_SMOTE_voting"]


def _maker(name, reg, feats):
    if name in PIPELINES:
        make = lambda s, n=name: build_pipeline(n, s, feats)[0]
        return make, grid_for(name, make(0)), SPEC_VERSION.get(name, "")
    spec = reg[name]
    return (lambda s, sp=spec: sp.build(s, feats)), spec.grid, ""


def main():
    args = parse(__doc__)
    d = run_dir(args, "S3b")
    lg = logger(d, "s3b_cgga")
    feats = config.SHARED_FEATURES
    reg = registry()
    adj = load_patients(args)
    cg = cgga.load()
    prim = cg[cg.primary].reset_index(drop=True)
    (d / "cgga_cohort.json").write_text(json.dumps(dict(all=len(cg), primary=len(prim), primary_gbm=int(prim.y_hist.sum()),
                                                        recurrent=int((~cg.primary).sum()), source=cgga.BASE + "s002/s003",
                                                        checksums={k: v[1] for k, v in cgga.FILES.items()}), indent=1))
    models = ["LR_age_IDH", "LR"] if args.smoke else ESSENTIAL
    status, rows, preds = {}, [], []
    tf, tpf = d / "transport_cgga.csv", d / "transport_cgga_predictions.csv"
    done = set()
    if tf.exists() and tpf.exists():  # resume: keep finished transport pairs
        old, oldp = pd.read_csv(tf), pd.read_csv(tpf)
        rows = old.to_dict("records"); preds = [oldp]
        done = set(zip(old.model, old.source, old.target))
    # ---------- transport ----------
    pairs = [(s, t) for s in SOURCES for t in ("CGGA_primary", "CGGA_all")] + [("CGGA_primary", t) for t in SOURCES]
    for name in models + ([] if args.smoke else TRANSPORT_PIPELINES):
        if name not in PIPELINES and not reg[name].is_available:
            continue
        make, grid, _ = _maker(name, reg, feats)
        grid = smoke_grid(grid) if args.smoke else grid
        for src, tgt in pairs:
            if name in PIPELINES and src != "TCGA":
                continue
            if (name, src, tgt) in done:
                status[f"transport|{name}|{src}->{tgt}"] = "complete"; continue
            if out_of_time():
                status[f"transport|{name}|{src}->{tgt}"] = "NOT COMPLETE (time budget)"; continue
            S = prim if src == "CGGA_primary" else adj[adj.cohort == src]
            T = prim if tgt == "CGGA_primary" else (cg if tgt == "CGGA_all" else adj[adj.cohort == tgt])
            r = external(S, T, make, grid, feats, seed=0)
            m = transport_metrics(T.y_hist.values, r["p"], seed=0)
            rows.append(dict(model=name, source=src, target=tgt, n_target=len(T), **{k: (list(v) if isinstance(v, tuple) else v) for k, v in m.items()}))
            preds.append(pd.DataFrame(dict(model=name, source=src, target=tgt, patient_id=T.patient_id.values, y=T.y_hist.values, p=r["p"])))
            status[f"transport|{name}|{src}->{tgt}"] = "complete"
            lg.info(f"transport {name} {src}->{tgt}: AUC {m['raw_auc']:.4f}")
    pd.DataFrame(rows).to_csv(tf, index=False)
    if preds:
        pd.concat(preds).to_csv(tpf, index=False)
    # ---------- nested CV inside CGGA primary ----------
    if args.smoke:
        splits = outer_splits(prim, n_splits=3, n_repeats=1, seed=config.MASTER_SEED)
        from ..splits import split_hash
        h = split_hash(splits)
    else:
        splits, h, probs = load_frozen(config.CONFIGS / "splits" / "CGGA.json", prim.patient_id)
        if probs:
            lg.error("frozen CGGA splits do not match the cohort: " + "; ".join(probs)); sys.exit(2)
    fold_rows = []
    internal = models + (["P6_oversampling_ensemble"] if args.smoke else list(PIPELINES))
    for name in internal:
        if name not in PIPELINES and not reg[name].is_available:
            continue
        if out_of_time():
            status[f"internal|{name}"] = "NOT COMPLETE (time budget)"; continue
        make, grid, spec = _maker(name, reg, feats)
        try:
            pr = nested_cv(prim, name, make, smoke_grid(grid) if args.smoke else grid, splits, h, feats, d / "units", spec=spec)
        except Exception as e:  # noqa: BLE001
            status[f"internal|{name}"] = f"FAILED: {type(e).__name__}: {e}"; lg.error(f"internal|{name} " + status[f"internal|{name}"]); continue
        n_units = pr.groupby(["repeat", "fold"]).ngroups
        status[f"internal|{name}"] = "complete" if n_units == len(splits) else f"partial {n_units}/{len(splits)}"
        for (rp, fo), g in pr.groupby(["repeat", "fold"]):
            fold_rows.append(dict(cohort="CGGA", model=name, repeat=rp, fold=fo, **clf_metrics(g.y, g.p, proba=name not in NO_PROBA)))
        pr.assign(cohort="CGGA").to_csv(d / f"pred_CGGA_{name}.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(d / "fold_metrics_cgga.csv", index=False)
    (d / "status.json").write_text(json.dumps(status, indent=1))
    complete = all(v == "complete" for v in status.values())
    record_run(d, args, {"complete": complete})
    hash_outputs(d)
    lg.info("S3b " + ("COMPLETE" if complete else "NOT COMPLETE"))
    if any(v.startswith("FAILED") for v in status.values()):
        sys.exit(1)
    if not complete:
        sys.exit(3)


if __name__ == "__main__":
    main()
