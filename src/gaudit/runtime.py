"""Runtime helpers: deterministic seeding, environment record, time budget (Kaggle 12 h limit -> stop at 11 h),
and a unit store so that interrupted runs resume without recomputing finished units."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np

START = time.time()
BUDGET_S = float(os.environ.get("GAUDIT_TIME_BUDGET_S", 11 * 3600))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def time_left() -> float:
    return BUDGET_S - (time.time() - START)


def out_of_time(margin_s: float = 600) -> bool:
    return time_left() < margin_s


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def environment_record() -> dict:
    rec = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()}
    for mod in ["numpy", "pandas", "scipy", "sklearn", "shap", "imblearn", "xgboost", "lightgbm", "catboost", "interpret", "tabpfn", "torch"]:
        try:
            m = __import__(mod)
            rec[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            rec[mod] = None
    try:
        import torch  # noqa: F401
        rec["cuda"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        rec["cuda"] = None
    return rec


class UnitStore:
    """One JSON 'done' marker + payload per finished unit (model x seed x fold ...). Resumes after interruption.
    Units whose marker records a discarded commit or a failed validation are ignored (recomputed)."""

    def __init__(self, root: Path, discarded_commits: set[str] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.discarded = discarded_commits or set()

    def _p(self, key: str) -> Path:
        return self.root / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")

    def get(self, key: str) -> dict | None:
        """The finished unit's record, or None if absent, unreadable, invalid or from a discarded commit."""
        p = self._p(key)
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return None
        return d if d.get("valid", False) and d.get("commit") not in self.discarded else None

    def done(self, key: str) -> bool:
        return self.get(key) is not None

    def save(self, key: str, payload: dict, valid: bool = True) -> None:
        d = {"key": key, "valid": bool(valid), "commit": os.environ.get("GAUDIT_COMMIT", "local"), "time": time.time(), **payload}
        tmp = self._p(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(d, default=str))
        tmp.replace(self._p(key))

    def load_all(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*.json")):
            try:
                d = json.loads(p.read_text())
            except Exception:  # noqa: BLE001
                continue
            if d.get("valid") and d.get("commit") not in self.discarded:
                out.append(d)
        return out
