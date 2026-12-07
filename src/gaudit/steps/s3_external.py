"""S3: external-evaluation protocol on the HISTORICAL label (LGG/GBM). Train on each cohort (inner tuning on the source only), predict each
other cohort once; transport metrics with bootstrap CIs and a labelled recalibration sensitivity analysis. WHO CNS5 analyses are separate (S5).
Shared features only (age, sex, 20 genes; race excluded). Also re-checks the reference-study external AUCs (reference-study stacking trained on full TCGA)."""
from __future__ import annotations

import json

import pandas as pd

from .. import config
from ..analyses import transport_metrics
from ..models import ESSENTIAL, registry
from ..protocol import external, smoke_grid
from .common import hash_outputs, load_patients, logger, parse, record_run, run_dir


def main():
    args = parse(__doc__)
    d = run_dir(args, "S3")
    lg = logger(d, "s3_external")
    adj = load_patients(args)
    feats = config.SHARED_FEATURES
    reg = registry()
    models = ["LR_age_IDH", "RS_stacking_GB_LR"] if args.smoke else ESSENTIAL
    feat_check = {c: {g: float(adj[adj.cohort == c][g].isna().mean()) for g in feats} for c in config.COHORTS}
    (d / "feature_missingness.json").write_text(json.dumps(feat_check, indent=1))
    rows, preds = [], []
    for name in models:
        spec = reg[name]
        if not spec.is_available:
            continue
        for src in config.COHORTS:
            S = adj[adj.cohort == src]
            for tgt in config.COHORTS:
                if tgt == src:
                    continue
                T = adj[adj.cohort == tgt]
                r = external(S, T, lambda s, sp=spec: sp.build(s, feats), smoke_grid(spec.grid) if args.smoke else spec.grid, feats, seed=0)
                m = transport_metrics(T.y_hist.values, r["p"], seed=0)
                preds.append(pd.DataFrame(dict(model=name, source=src, target=tgt, patient_id=T.patient_id.values, y=T.y_hist.values, p=r["p"])))
                rows.append(dict(model=name, source=src, target=tgt, n_target=len(T), **{k: (list(v) if isinstance(v, tuple) else v) for k, v in m.items()}))
                lg.info(f"{name} {src}->{tgt}: AUC {m['raw_auc']:.4f} [{m['raw_auc_ci'][0]:.3f}, {m['raw_auc_ci'][1]:.3f}]")
    pd.DataFrame(rows).to_csv(d / "transport_historical_label.csv", index=False)
    pd.concat(preds).to_csv(d / "transport_predictions.csv", index=False)
    exp = config.load_json("expected_counts.json")["external_auc_rs_full_tcga"]
    note = "reference-study stacking here uses SHARED features without race/Number_of_mutations (harmonised protocol); the feasibility value used race=majority and the UCI preprocessed file, so small differences are expected and reported."
    (d / "reference_external_check.json").write_text(json.dumps(dict(expected_feasibility=exp, note=note), indent=1))
    record_run(d, args)
    hash_outputs(d)


if __name__ == "__main__":
    main()
