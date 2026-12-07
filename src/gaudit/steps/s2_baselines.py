"""S2: reproduction of the reference study + essential baselines under the nested protocol (TCGA).
Parts: (a) documented-implementation reconstruction, sensitivity grid, selection-on-test bound, resamples with seeded SHAP;
(b) essential models (IDH rule, LR age+IDH, LR, reference-study stacking, HistGB) nested CV on frozen TCGA splits.
Reproduction numbers are compared with configs/expected_counts.json; discrepancies are reported, not corrected."""
from __future__ import annotations

import json

import pandas as pd

from .. import config
from ..reference import all_models_on_split, reconstruct, resamples, sensitivity_grid
from ..metrics import clf_metrics
from ..models import ESSENTIAL, NO_PROBA, registry
from ..protocol import nested_cv, smoke_grid
from ..splits import load_splits
from .common import hash_outputs, load_patients, logger, parse, processed_dir, record_run, run_dir


def main():
    args = parse(__doc__, lambda ap: ap.add_argument("--part", choices=["all", "reproduction", "baselines"], default="all"))
    d = run_dir(args, "S2")
    lg = logger(d, "s2_baselines")
    exp = config.load_json("expected_counts.json")["rs_reconstruction"]
    disc = []
    if args.part in ("all", "reproduction"):
        rec = reconstruct()
        (d / "rs_reconstruction.json").write_text(json.dumps(rec, indent=1, default=float))
        if round(rec["reconstructed"]["acc"], 3) != exp["seed42_acc"]:
            disc.append(f"seed-42 accuracy {rec['reconstructed']['acc']:.4f} != expected {exp['seed42_acc']}")
        if not args.smoke:
            g = sensitivity_grid(); g.to_csv(d / "rs_sensitivity_grid.csv", index=False)
            a = all_models_on_split(); a.to_csv(d / "rs_all26_seed42.csv", index=False)
            if round(a.test_acc.max(), 3) != exp["best_of_26"]:
                disc.append(f"best-of-26 {a.test_acc.max():.4f} != expected {exp['best_of_26']}")
        r = resamples(n=3 if args.smoke else 25, with_shap=True)
        r.to_csv(d / "rs_resamples_shap.csv", index=False)
        if not args.smoke and (round(r.acc.mean(), 3) != exp["resample25_acc_mean"]):
            disc.append(f"25-split mean {r.acc.mean():.4f} != expected {exp['resample25_acc_mean']}")
        lg.info(f"reconstruction acc={rec['reconstructed']['acc']:.4f} (reported {rec['reported']['acc']}); resample mean {r.acc.mean():.4f}")
    if args.part in ("all", "baselines"):
        adj = load_patients(args)
        tc = adj[adj.cohort == "TCGA"].reset_index(drop=True)
        splits, h = load_splits(processed_dir(args) / "splits_TCGA.json")
        if not args.smoke and len({sp["repeat"] for sp in splits}) < 3:
            raise SystemExit("refusing full run with < 3 outer repeats (seed policy)")
        reg = registry()
        feats = config.SHARED_FEATURES
        rows, preds = [], []
        for name in ESSENTIAL:
            spec = reg[name]
            if not spec.is_available:
                lg.warning(f"{name}: unavailable locally ({spec.requires}) - skipped"); continue
            grid = smoke_grid(spec.grid) if args.smoke else spec.grid
            pr = nested_cv(tc, name, lambda s, sp=spec: sp.build(s, feats), grid, splits, h, feats, d / "units")
            preds.append(pr)
            for (rp, fo), g in pr.groupby(["repeat", "fold"]):
                rows.append(dict(model=name, repeat=rp, fold=fo, **clf_metrics(g.y, g.p, proba=name not in NO_PROBA)))
        pd.concat(preds).to_csv(d / "essential_predictions_TCGA.csv", index=False)
        m = pd.DataFrame(rows); m.to_csv(d / "essential_fold_metrics_TCGA.csv", index=False)
        lg.info("\n" + m.groupby("model")[["auc", "acc", "brier", "ece"]].agg(["mean", "std"]).round(4).to_string())
    (d / "discrepancies.json").write_text(json.dumps(disc, indent=1))
    if disc:
        lg.warning("REPRODUCTION DISCREPANCIES (reported, not corrected): " + "; ".join(disc))
    record_run(d, args, {"discrepancies": disc})
    hash_outputs(d)


if __name__ == "__main__":
    main()
