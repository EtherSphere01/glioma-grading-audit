"""Patient-level, stratified, repeated splits with hashes (identical across all models).
One row = one patient in every cohort table, so stratified K-fold on rows is patient-level; we still group by patient_id and assert it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from .runtime import sha256_obj


def outer_splits(df: pd.DataFrame, y: str = "y_hist", n_splits: int = 5, n_repeats: int = 5, seed: int = 0) -> list[dict]:
    out = []
    for rep in range(n_repeats):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        for k, (tr, te) in enumerate(skf.split(df, df[y], groups=df["patient_id"])):
            out.append({"repeat": rep, "fold": k, "train": df.patient_id.iloc[tr].tolist(), "test": df.patient_id.iloc[te].tolist()})
    for s in out:
        assert not set(s["train"]) & set(s["test"]), "patient overlap between train and test"
    return out


def inner_cv(n_splits: int = 4, seed: int = 0) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def holdout_split_like_reference(df: pd.DataFrame, y: str = "Grade", seed: int = 42, test_size: float = 0.2):
    """The reference study's documented split: stratified 80/20, random_state=42."""
    return train_test_split(df, test_size=test_size, stratify=df[y], random_state=seed)


def split_hash(splits: list[dict]) -> str:
    return sha256_obj([{k: (sorted(v) if isinstance(v, list) else v) for k, v in s.items()} for s in splits])


def save_splits(splits: list[dict], path: Path) -> str:
    h = split_hash(splits)
    Path(path).write_text(json.dumps({"sha256": h, "splits": splits}))
    return h


def load_splits(path: Path) -> tuple[list[dict], str]:
    d = json.loads(Path(path).read_text())
    assert split_hash(d["splits"]) == d["sha256"], f"split file {path} was modified (hash mismatch)"
    return d["splits"], d["sha256"]


def random_splits(df: pd.DataFrame, y: str, n: int, seed: int, test_size: float = 0.2) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split lottery: n independent stratified 80/20 splits (seeded)."""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n):
        tr, te = train_test_split(np.arange(len(df)), test_size=test_size, stratify=df[y], random_state=rng.randint(0, 2**31 - 1))
        out.append((tr, te))
    return out


# ---------------- frozen splits (committed to the repository; identical on every machine) ----------------
def to_frozen(splits: list[dict], meta: dict) -> dict:
    """Compact form: per repeat, the outer-test fold of every patient. Independent of library versions once written."""
    assign: dict[str, dict[str, int]] = {}
    for s in splits:
        for pid in s["test"]:
            assign.setdefault(str(s["repeat"]), {})[pid] = int(s["fold"])
    return {"sha256": split_hash(splits), **meta, "assignment": assign}


def from_frozen(frozen: dict) -> list[dict]:
    out = []
    for rep in sorted(frozen["assignment"], key=int):
        a = frozen["assignment"][rep]
        for k in sorted(set(a.values())):
            test = sorted(p for p, f in a.items() if f == k)
            train = sorted(p for p, f in a.items() if f != k)
            out.append({"repeat": int(rep), "fold": int(k), "train": train, "test": test})
    return out


def load_frozen(path: Path, patient_ids) -> tuple[list[dict], str, list[str]]:
    """Load committed splits; returns (splits, hash, problems). Problems: hash mismatch or patient set differs from the cohort."""
    fr = json.loads(Path(path).read_text())
    sp = from_frozen(fr)
    probs = []
    h = split_hash(sp)
    if h != fr["sha256"]:
        probs.append(f"{Path(path).name}: frozen split hash mismatch")
    ids = set(patient_ids)
    for rep, a in fr["assignment"].items():
        if set(a) != ids:
            probs.append(f"{Path(path).name}: repeat {rep} patients differ from the cohort (missing {len(ids - set(a))}, extra {len(set(a) - ids)})")
    return sp, h, probs
