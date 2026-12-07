"""Leakage-safe evaluation protocols.

nested_cv: outer patient-level stratified K-fold x repeats (frozen splits, identical hash for every model); inner K-fold grid search on the
outer-training part only (equal budget <= 50 configurations); refit on outer-train; score the outer test fold once. Predictions saved per unit
(model x repeat x fold) in a UnitStore so Kaggle runs resume after the 11 h stop. External cohorts are never used here.
external: fit (with inner tuning) on the whole source cohort, predict the target cohort once; no tuning or model selection on the target."""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid

from .models import predict_score
from .runtime import UnitStore, out_of_time, seed_everything
from .splits import inner_cv

MAX_CONFIGS = 50


def _tune(est, grid: dict, X, y, seed: int, inner_folds: int = 4, scoring: str = "roc_auc"):
    if not grid:
        return clone(est).fit(X, y), {}
    n = len(ParameterGrid(grid))
    if n > MAX_CONFIGS:
        raise ValueError(f"grid has {n} > {MAX_CONFIGS} configurations (equal-budget rule)")
    gs = GridSearchCV(clone(est), grid, cv=inner_cv(inner_folds, seed), scoring=scoring, n_jobs=1, refit=True, error_score="raise")
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def smoke_grid(grid: dict) -> dict:
    """Smoke runs still exercise the tuning path (GridSearchCV + AUC scoring) with 2 configurations of the first parameter."""
    if not grid:
        return {}
    k = sorted(grid)[0]
    return {k: list(grid[k])[:2]}


def grid_sig(grid: dict, spec: str = "") -> str:
    """Fingerprint of a tuning grid (and of the model specification version, if any), stored with every unit so a changed grid
    or specification is never resumed from old units."""
    key = json.dumps(grid, sort_keys=True, default=str) + (f"|spec={spec}" if spec else "")
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def unit_matches(d: dict, grid: dict, spec: str = "") -> bool:
    """A stored unit belongs to this grid and specification. Units written before grid_sig existed match only if no specification
    version is required and they were tuned exactly when the grid is non-empty."""
    if "grid_sig" in d:
        return d["grid_sig"] == grid_sig(grid, spec)
    if spec:
        return False
    return bool(d.get("best_params")) == bool(grid)


def data_sig(idx: pd.DataFrame, rows: list, features: list[str], y: str) -> str:
    """Fingerprint of exactly what a unit trains and tests on: patient ids (in split order), feature names and order, label column
    and every value. Stored with each unit; a unit is reused only if this still matches (catches changed data, labels or features)."""
    f = idx.loc[rows, list(features) + [y]]
    h = hashlib.sha1(json.dumps([[str(r) for r in rows], list(features), y]).encode())
    h.update(np.ascontiguousarray(f.to_numpy(dtype="float64", na_value=np.nan)).tobytes())
    return h.hexdigest()[:16]


def unit_data_ok(d: dict, idx: pd.DataFrame, s: dict, features: list[str], y: str, sig: str) -> bool:
    """Units with a data fingerprint must match it. Older units (written before it existed) are reused only if their test patients
    are exactly this split's test patients and their stored labels equal the current labels; their feature values cannot be checked."""
    if "data_sig" in d:
        return d["data_sig"] == sig
    try:
        return list(map(str, d["patient_id"])) == list(map(str, s["test"])) and list(map(int, d["y"])) == idx.loc[s["test"], y].astype(int).tolist()
    except Exception:  # noqa: BLE001
        return False


def nested_cv(df: pd.DataFrame, name: str, make, grid: dict, splits: list[dict], split_hash: str, features: list[str], store_dir: Path,
              y: str = "y_hist", inner_folds: int = 4, max_units: int | None = None, spec: str = "") -> pd.DataFrame:
    """make(seed) -> estimator. Returns concatenated out-of-fold predictions (patient_id, y, p, repeat, fold)."""
    store = UnitStore(store_dir)
    idx = df.set_index("patient_id")
    done_now = reused = rejected = 0
    sigs = {}
    for s in splits:
        key = f"{name}|{split_hash}|r{s['repeat']}|f{s['fold']}"
        sig = data_sig(idx, list(s["train"]) + list(s["test"]), features, y)
        sigs[(s["repeat"], s["fold"])] = sig
        prev = store.get(key)
        if prev is not None and unit_matches(prev, grid, spec) and unit_data_ok(prev, idx, s, features, y, sig):
            reused += 1
            continue
        if prev is not None:
            rejected += 1
        if out_of_time() or (max_units is not None and done_now >= max_units):
            break
        seed = 1000 * s["repeat"] + s["fold"]
        seed_everything(seed)
        tr, te = idx.loc[s["train"]], idx.loc[s["test"]]
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, best = _tune(make(seed), grid, tr[features], tr[y].values, seed, inner_folds)
            p = predict_score(model, te[features])
        store.save(key, dict(model=name, repeat=s["repeat"], fold=s["fold"], split_hash=split_hash, grid_sig=grid_sig(grid, spec), data_sig=sig, best_params=best, seconds=time.time() - t0,
                             patient_id=te.index.tolist(), y=te[y].astype(int).tolist(), p=[float(v) for v in p]),
                   valid=bool(np.all(np.isfinite(p))))
        done_now += 1
    if reused or rejected:
        print(f"[units] {name}: {reused} reused (fingerprint verified), {rejected} rejected (old specification or changed data; recomputed)", flush=True)
    by_rf = {(s["repeat"], s["fold"]): s for s in splits}
    rows = []
    for d in store.load_all():
        rf = (d.get("repeat"), d.get("fold"))
        if (d.get("model") == name and d.get("split_hash") == split_hash and unit_matches(d, grid, spec) and rf in by_rf
                and unit_data_ok(d, idx, by_rf[rf], features, y, sigs.get(rf) or data_sig(idx, list(by_rf[rf]["train"]) + list(by_rf[rf]["test"]), features, y))):
            rows.append(pd.DataFrame(dict(patient_id=d["patient_id"], y=d["y"], p=d["p"], repeat=d["repeat"], fold=d["fold"], model=name)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["patient_id", "y", "p", "repeat", "fold", "model"])


def external(source: pd.DataFrame, target: pd.DataFrame, make, grid: dict, features: list[str], seed: int = 0, y: str = "y_hist") -> dict:
    seed_everything(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, best = _tune(make(seed), grid, source[features], source[y].values, seed)
        p_src = predict_score(model, source[features])
        p = predict_score(model, target[features])
    return dict(model=model, best_params=best, p=p, p_source_insample=p_src)
