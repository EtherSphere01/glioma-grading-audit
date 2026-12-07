"""Second review (comment 46): one table of every tuning grid and search space, read from the code so it cannot drift from it.

Sources: gaudit.models.registry() (the 23 standard models and the two clinical comparators; Spec.grid), gaudit.pipelines.grid_for
(P1-P8, fair mode), gaudit.pipelines_a1.grid_a1 (A1 pipelines; fixed settings unless stated) and tools/r1_pipelines.SPACES (the
200-configuration random-search check). Grids are searched exhaustively by inner 4-fold CV (AUC) on the outer training folds.
Output: results/full/R2/hyperparameter_grids.csv   Usage: python tools/r2_grid_table.py (needs interpret for the P2 grid)
"""
from __future__ import annotations

import sys
from math import prod
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from gaudit import config  # noqa: E402
from gaudit.models import registry  # noqa: E402
from gaudit.pipelines import PIPELINES, build, grid_for  # noqa: E402
from gaudit.pipelines_a1 import A1_PIPELINES, grid_a1  # noqa: E402


def fmt_values(v) -> str:
    if hasattr(v, "dist"):                       # scipy frozen distribution
        n, a = v.dist.name, [float(x) for x in v.args]
        if n == "loguniform" or n == "reciprocal":
            return f"log-uniform [{a[0]:g}, {a[1]:g}]"
        if n == "randint":
            return f"integers {int(a[0])}--{int(a[1]) - 1}"
        if n == "uniform":
            return f"uniform [{a[0]:g}, {a[0] + a[1]:g}]"
        return f"{n}{tuple(a)}"
    return ", ".join("None" if x is None else (str(x) if not isinstance(x, tuple) else "(" + ",".join(map(str, x)) + ")") for x in v)


def param(p: str) -> str:
    return p.replace("clf__", "").replace("__", ".")


def main() -> int:
    rows = []
    for name, sp in registry().items():
        if not sp.enabled:
            continue
        group = "clinical comparator" if name in ("IDH_rule", "LR_age_IDH") else "standard model"
        n = prod(len(v) for v in sp.grid.values()) if sp.grid else 1
        if not sp.grid:
            rows.append(dict(group=group, model=name, parameter="(none)", values="fixed settings" + (f"; {sp.note}" if sp.note else ""), n_configs=1))
        for k, v in sp.grid.items():
            rows.append(dict(group=group, model=name, parameter=param(k), values=fmt_values(v), n_configs=n))
    for name in PIPELINES:
        g = grid_for(name, build(name, 0, config.SHARED_FEATURES)[0])
        n = prod(len(v) for v in g.values())
        for k, v in g.items():
            rows.append(dict(group="audited pipeline", model=name, parameter=param(k), values=fmt_values(v), n_configs=n))
    for name in A1_PIPELINES:
        g = grid_a1(name)
        if not g:
            rows.append(dict(group="audited pipeline", model=name, parameter="(none)", values="fixed published settings", n_configs=1))
        for k, v in g.items():
            rows.append(dict(group="audited pipeline", model=name, parameter=param(k), values=fmt_values(v), n_configs=prod(len(x) for x in g.values())))
    from r1_pipelines import SPACES
    for name, g in SPACES.items():
        for k, v in g.items():
            rows.append(dict(group="tuning-budget check (random search)", model=name, parameter=param(k), values=fmt_values(v), n_configs=200))
    # S002 (PyTorch) random search, as run in notebooks/revision/R1_S002_budget200.ipynb (tools/r1_make_s002_notebook.py)
    from scipy.stats import loguniform, randint, uniform
    S002_SPACE = {"n_genes": randint(5, 21), "lr": loguniform(1e-4, 1e-2), "weight_decay": loguniform(1e-6, 1e-3),
                  "dropout": uniform(0.1, 0.4), "lam": loguniform(1e-3, 1e-1), "batch": [16, 32, 64]}
    for k, v in S002_SPACE.items():
        rows.append(dict(group="tuning-budget check (random search)", model="A1_S002_gated_fusion", parameter=k, values=fmt_values(v), n_configs=200))
    D = pd.DataFrame(rows)
    out = ROOT / "results" / "full" / "R2"
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "hyperparameter_grids.csv", index=False)
    print(D.groupby("group").model.nunique().to_string())
    print(D.drop_duplicates("model")[["group", "model", "n_configs"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
