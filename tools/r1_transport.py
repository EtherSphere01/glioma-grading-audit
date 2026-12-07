"""Revision R1: cohort transport restricted to genes measured in every cohort (reviewer comment 23) with full calibration reporting
(comment 21).

MUC16, CSMD3 and FAT4 are on none of the MSK-IMPACT panels. In v1 they were filled with 0 ('not mutated') before modelling, so a
model trained on TCGA or GLASS saw false zeros in MSK. Here every source -> target pair is refitted twice on the same tuning protocol
as S3: (a) the v1 feature set (age, sex, 20 genes) and (b) the 17 genes measured in all cohorts. Metrics per pair: AUC, Brier score,
calibration intercept (calibration-in-the-large) and slope, each with a 2,000-resample patient bootstrap 95 % interval, raw and after
logistic recalibration on 20 % of the target (evaluated on the other 80 %).
Usage: python tools/r1_transport.py        Output: results/full/R1/transport_r1.csv, transport_r1_predictions.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from gaudit import config  # noqa: E402
from gaudit.analyses import recalibrate  # noqa: E402
from gaudit.models import ESSENTIAL, registry  # noqa: E402
from gaudit.protocol import external  # noqa: E402
from r1_stats import cal_int_slope  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
NOT_IN_MSK = ["MUC16", "CSMD3", "FAT4"]
FEATS = {"v1_20genes": config.SHARED_FEATURES, "shared_17genes": [f for f in config.SHARED_FEATURES if f not in NOT_IN_MSK]}


def metrics(y, p) -> dict:
    a, b = cal_int_slope(y, p)
    return dict(auc=roc_auc_score(y, p), brier=float(np.mean((p - y) ** 2)), cal_intercept=a, cal_slope=b)


def boot(y, p, n=2000, seed=0) -> dict:
    rs = np.random.RandomState(seed)
    vals = []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(metrics(y[i], p[i]))
    v = pd.DataFrame(vals)
    return {f"{k}_lo": float(v[k].quantile(0.025)) for k in v} | {f"{k}_hi": float(v[k].quantile(0.975)) for k in v}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    adj = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    reg = registry()
    rows, preds = [], []
    for fs, feats in FEATS.items():
        for name in ESSENTIAL:
            spec = reg[name]
            for src in config.COHORTS:
                S = adj[adj.cohort == src]
                for tgt in config.COHORTS:
                    if tgt == src:
                        continue
                    T = adj[adj.cohort == tgt]
                    r = external(S, T, lambda s, sp=spec: sp.build(s, feats), spec.grid, feats, seed=0)
                    y, p = T.y_hist.values.astype(int), np.asarray(r["p"], float)
                    i_cal, i_ev = train_test_split(np.arange(len(y)), test_size=0.8, stratify=y, random_state=0)
                    pr = recalibrate(p[i_cal], y[i_cal], p[i_ev])
                    row = dict(feature_set=fs, model=name, source=src, target=tgt, n_target=len(y), **metrics(y, p), **boot(y, p))
                    row.update({f"recal_{k}": v for k, v in metrics(y[i_ev], pr).items()})
                    rows.append(row)
                    preds.append(pd.DataFrame(dict(feature_set=fs, model=name, source=src, target=tgt, patient_id=T.patient_id.values, y=y, p=p)))
                    print(fs, name, src, "->", tgt, f"AUC {row['auc']:.4f} slope {row['cal_slope']:.2f} int {row['cal_intercept']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "transport_r1.csv", index=False)
    pd.concat(preds).to_csv(OUT / "transport_r1_predictions.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
