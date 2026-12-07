"""Revision R1: Rashomon Importance Distribution with finer age coding (reviewer comment 30).

v1 binarised age at 40 and 60 years for TreeFARMS (which needs binary inputs), which can understate age. Here age is thermometer-coded
at its cohort quantiles (deciles by default: AGE_ge_q10 ... AGE_ge_q90), and age importance is the model reliance when ALL age bins are
permuted jointly (so it is not split across bins). Same TreeFARMS settings as v1 (configs/experiment.json 'rid').
Usage: python tools/r1_rid.py [--q 10] [--boot 20]      Output: results/full/R1/rid_age_q<q>_<cohort>.csv
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit import config  # noqa: E402
from gaudit.analyses import _silence_fd  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"


def binarise(df: pd.DataFrame, q: int) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    cuts = sorted(set(np.round(np.quantile(df.AGE.dropna(), np.arange(1, q) / q), 1)))
    for c in cuts:
        X[f"AGE_ge_{c:g}"] = (df.AGE >= c).astype(int)
    X["SEX_M"] = df.SEX_M.fillna(0).astype(int)
    for g in config.GENES20:
        if df[g].notna().any():
            X[g] = df[g].fillna(0).astype(int)
    return X


def rid(df: pd.DataFrame, q: int, n_boot: int, cfg: dict, seed: int = 0, max_trees: int = 200) -> pd.DataFrame:
    from treefarms import TREEFARMS
    rs = np.random.RandomState(seed)
    X = binarise(df, q).reset_index(drop=True)
    y = df.y_hist.astype(int).reset_index(drop=True)
    age_cols = [c for c in X if c.startswith("AGE_ge_")]
    groups = {c: [c] for c in X if c not in age_cols} | {"AGE (all bins)": age_cols}
    rows = []
    for b in range(n_boot):
        idx = rs.randint(0, len(X), len(X))
        Xb, yb = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
        tcfg = {"regularization": cfg.get("regularization", 0.02), "rashomon_bound_multiplier": cfg.get("rashomon_multiplier", 0.05),
                "depth_budget": cfg.get("depth", 3), "verbose": False}
        with _silence_fd(), contextlib.redirect_stdout(io.StringIO()):
            m = TREEFARMS(tcfg)
            m.fit(Xb, yb)
            n = m.get_tree_count()
        pick = rs.choice(n, size=min(n, max_trees), replace=False)
        for t_i in pick:
            t = m[int(t_i)]
            base = float(np.mean(np.asarray(t.predict(Xb)) != yb.values))
            for name, cols in groups.items():
                Xp = Xb.copy()
                perm = rs.permutation(len(Xp))
                Xp[cols] = Xb[cols].values[perm]
                rows.append(dict(boot=b, n_trees=n, weight=1.0 / len(pick), feature=name,
                                 model_reliance=float(np.mean(np.asarray(t.predict(Xp)) != yb.values)) - base))
        print(f"boot {b}: {n} trees", flush=True)
    r = pd.DataFrame(rows)
    out = []
    for f, g in r.groupby("feature"):
        v, wt = g.model_reliance.values, g.weight.values / g.weight.values.sum()
        o = np.argsort(v)
        cdf = np.cumsum(wt[o])
        qf = lambda a: float(v[o][min(np.searchsorted(cdf, a), len(v) - 1)])  # noqa: E731
        out.append(dict(feature=f, rid_mean=float(np.sum(v * wt)), rid_p2_5=qf(0.025), rid_p97_5=qf(0.975), prob_positive=float(np.sum(wt[v > 0])),
                        n_boot=n_boot, median_rashomon_size=float(g.groupby("boot").n_trees.first().median())))
    return pd.DataFrame(out).sort_values("rid_mean", ascending=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=10)
    ap.add_argument("--boot", type=int, default=20)
    ap.add_argument("--cohorts", default="TCGA,MSK,GLASS")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "experiment.json").read_text()).get("rid", {})
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    for c in a.cohorts.split(","):
        r = rid(A[A.cohort == c], a.q, a.boot, cfg)
        r.insert(0, "cohort", c)
        r.to_csv(OUT / f"rid_age_q{a.q}_{c}.csv", index=False)
        print(r.head(8).round(4).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
