"""Revision analysis (second review, comment 17): can any reasonable reading of P1's documented split reproduce 0.941?

P1 documents a stratified 80/20 split with random_state=42. A scikit-learn split also depends on the input file, the row order, the
label coding, de-duplication and whether 'stratify' was set. Grid (all with the documented model: stacking GB + LR, documented settings):
  input file   InfoWithGrade (839 rows) | Mutations_all after removing '--' / 'not reported' rows (839)
  dedup        yes | no
  row order    as distributed | reversed | sorted by label | 5 random shuffles
  stratify     on | off
  label coding GBM = 1 | GBM = 0
  test size    0.2 | 168
Output: results/full/R1/p1_split_grid.csv and p1_split_grid.json (distribution of seed-42 accuracies; share >= 0.9405).
Only the installed scikit-learn version was used (recorded in the output); other versions were not tested.
Usage: python tools/r1_p1_split_grid.py
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit.config import GENES20  # noqa: E402
from gaudit.reference import load, stacking  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
REPORTED = 0.9405


def one(source, dedup, order, stratify, coding, test_size):
    d = load(source)
    d = d.drop_duplicates().reset_index(drop=True) if dedup else d.reset_index(drop=True)
    if order == "reversed":
        d = d.iloc[::-1].reset_index(drop=True)
    elif order == "sorted by label":
        d = d.sort_values("Grade", kind="stable").reset_index(drop=True)
    elif order.startswith("shuffle"):
        d = d.sample(frac=1, random_state=int(order.split()[-1])).reset_index(drop=True)
    d["Number_of_mutations"] = d[GENES20].sum(axis=1) / len(GENES20) * 100
    y = d.Grade if coding == "GBM=1" else 1 - d.Grade
    X = [c for c in d.columns if c != "Grade"]
    tr, te, ytr, yte = train_test_split(d[X], y, test_size=test_size, stratify=y if stratify else None, random_state=42)
    tr, te = tr.copy(), te.copy()
    cols = ["Age_at_diagnosis", "Number_of_mutations"]
    sc = StandardScaler().fit(tr[cols])
    tr[cols], te[cols] = sc.transform(tr[cols]), sc.transform(te[cols])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = stacking(["GB", "LR"], 42).fit(tr, ytr)
    acc = float((m.predict(te) == yte.values).mean())
    return dict(source=source, dedup=dedup, order=order, stratify=stratify, coding=coding, test_size=test_size, n=len(d), n_test=len(te), acc=acc,
                correct=int(round(acc * len(te))))


def main() -> int:
    grid = list(itertools.product(["InfoWithGrade", "Mutations_all"], [True, False],
                                  ["as distributed", "reversed", "sorted by label"] + [f"shuffle {s}" for s in range(5)],
                                  [True, False], ["GBM=1", "GBM=0"], [0.2, 168]))
    rows = Parallel(n_jobs=6)(delayed(one)(*g) for g in grid)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "p1_split_grid.csv", index=False)
    s = dict(n_configurations=len(R), sklearn=sklearn.__version__, acc_min=float(R.acc.min()),
             acc_median=float(R.acc.median()), acc_max=float(R.acc.max()), share_ge_reported=float((R.acc >= REPORTED - 1e-9).mean()),
             n_ge_reported=int((R.acc >= REPORTED - 1e-9).sum()), reported=REPORTED,
             documented_reading=R[(R.source == "InfoWithGrade") & R.dedup & (R.order == "as distributed") & R.stratify & (R.coding == "GBM=1")
                                  & (R.test_size == 0.2)].acc.tolist(),
             by_factor={f: R.groupby(f).acc.agg(["min", "median", "max"]).round(4).to_dict(orient="index") for f in ("source", "dedup", "order", "stratify", "coding", "test_size")})
    (OUT / "p1_split_grid.json").write_text(json.dumps(s, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "by_factor"}, indent=1, default=str))
    print(R.acc.describe().round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
