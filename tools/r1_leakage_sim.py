"""Revision R1: when do pre-split SMOTE and pre-split feature selection matter? (reviewer comment 20)

Semi-synthetic design on the TCGA table: for each target GBM prevalence (10, 20, 30, 42 = natural, 50 %) a stratified subsample of
n = 400 real patients is drawn, and k pure-noise binary features (Bernoulli 0.05, like a rare mutation) are appended (k = 0, 50, 200,
500, so p = 22 to 522 and p/n = 0.06 to 1.3). Each cell then runs the same paired comparisons as the H3 sensitivity analysis
(tools/h3_sensitivity.py: SMOTE before the split scored on real patients and on the resampled set; mutual-information SelectKBest(8)
before the split), 10 seeds, LR and RF. Outcome: dAUC = leaky - leakage-safe.
Usage: python tools/r1_leakage_sim.py [--seeds 10]     Output: results/full/R1/leakage_sim_runs.csv, leakage_sim_summary.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from gaudit import config  # noqa: E402
from h3_sensitivity import run_one  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
PREV = (0.10, 0.20, 0.30, 0.42, 0.50)
NOISE = (0, 50, 200, 500)
N = 400


def sample(A: pd.DataFrame, prev: float, k: int, seed: int):
    rs = np.random.RandomState(seed)
    pos, neg = A[A.y_hist == 1], A[A.y_hist == 0]
    n1 = int(round(prev * N))
    d = pd.concat([pos.sample(n1, random_state=rs), neg.sample(N - n1, random_state=rs)])
    X = d[config.SHARED_FEATURES].fillna(0).to_numpy(float)
    if k:
        X = np.hstack([X, (rs.rand(N, k) < 0.05).astype(float)])
    return X, d.y_hist.to_numpy(int)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", default="LR,RF")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    A = A[A.cohort == "TCGA"]
    rows = []
    path = OUT / "leakage_sim_runs.csv"
    for model in a.models.split(","):
        for prev in PREV:
            for k in NOISE:
                for seed in range(a.seeds):
                    X, y = sample(A, prev, k, 7919 * seed + k)
                    for r in run_one(X, y, model, seed):
                        rows.append(dict(r, prevalence=prev, noise_features=k, p=X.shape[1], n=N))
                pd.DataFrame(rows).to_csv(path, index=False)
                print(model, prev, k, "done", flush=True)
    R = pd.DataFrame(rows)
    S = (R.groupby(["model", "practice", "prevalence", "noise_features"]).delta_auc
         .agg(mean="mean", sd="std", n="size").reset_index())
    S["ci95_lo"] = S["mean"] - 1.96 * S.sd / np.sqrt(S.n)
    S["ci95_hi"] = S["mean"] + 1.96 * S.sd / np.sqrt(S.n)
    S.to_csv(OUT / "leakage_sim_summary.csv", index=False)
    print(S.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
