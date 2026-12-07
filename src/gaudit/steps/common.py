"""Exit codes used by all steps (read by the Kaggle notebooks): 0 = STAGE COMPLETE, 3 = NOT COMPLETE (time budget; resume),
4 = WAITING FOR INPUT (attach the named input), anything else = FAILED.

Shared helpers for steps: argument parsing, run directory, logging of config/environment/hashes, loading processed data."""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd

from .. import config
from ..runtime import environment_record, sha256_file


def parse(desc: str, extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--results", default=str(config.RESULTS), help="results root (default: results/)")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run for code checks (not a result)")
    if extra:
        extra(ap)
    return ap.parse_args()


RESUMABLE = ("S2", "S3b", "S4")  # stages whose finished units are reused; the others always start clean


def run_dir(args, stage: str) -> Path:
    d = Path(args.results) / ("smoke" if args.smoke else "full") / stage
    d.mkdir(parents=True, exist_ok=True)
    if not args.smoke and stage in RESUMABLE:
        restore_attached(stage, d)
    return d


def _attached_stage_dirs(stage: str, root: Path, max_depth: int = 8) -> list[Path]:
    """Every `<...>/results/full/<stage>` under the attached-inputs root (Kaggle mounts notebook outputs several levels deep,
    e.g. /kaggle/input/notebooks/<user>/<notebook>/results). Cloned repos inside an attached output are skipped."""
    found = []
    for cur, dirs, _ in os.walk(root, followlinks=False):
        rel = Path(cur).relative_to(root)
        if len(rel.parts) >= max_depth or "repo" in rel.parts or "data" in rel.parts:
            dirs[:] = []
            continue
        if Path(cur).name == "results" and (Path(cur) / "full" / stage).is_dir():
            found.append(Path(cur) / "full" / stage)
            dirs[:] = []
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def restore_attached(stage: str, d: Path) -> list[str]:
    """Resume support: copy finished files of this stage from attached previous outputs into `d`. Never overwrites a file that
    already exists here (work done in this session always wins). No-op outside Kaggle unless GAUDIT_INPUT_ROOT is set."""
    root = Path(os.environ.get("GAUDIT_INPUT_ROOT", "/kaggle/input"))
    if not root.is_dir():
        return []
    import shutil
    used = []
    for src in _attached_stage_dirs(stage, root):
        if src.resolve() == d.resolve():
            continue
        n = 0
        for f in src.rglob("*"):
            t = d / f.relative_to(src)
            if f.is_file() and not t.exists():
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t); n += 1
        used.append(f"{src} ({n} files)")
    print(f"[resume] {stage}: " + ("; ".join(used) if used else f"no previous {stage} output found under {root}"), flush=True)
    return used


def logger(d: Path, name: str) -> logging.Logger:
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        for h in (logging.FileHandler(d / f"{name}.log"), logging.StreamHandler()):
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            lg.addHandler(h)
    return lg


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=config.ROOT).stdout.strip() or "n/a"
    except Exception:  # noqa: BLE001
        return "n/a"


def record_run(d: Path, args, extra: dict | None = None) -> None:
    rec = dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), args=vars(args), commit=git_commit(),
               env=environment_record(), configs={p.name: sha256_file(p) for p in sorted(config.CONFIGS.glob("*.json"))})
    rec.update(extra or {})
    (d / "run_record.json").write_text(json.dumps(rec, indent=1, default=str))


def hash_outputs(d: Path) -> None:
    # logs keep growing after hashing, so they are excluded; results/configs/predictions are hashed
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "OUTPUT_HASHES.json" and p.suffix != ".log")
    (d / "OUTPUT_HASHES.json").write_text(json.dumps({str(p.relative_to(d)): sha256_file(p) for p in files}, indent=1))


def processed_dir(args) -> Path:
    return Path(os.environ.get("GAUDIT_PROCESSED", config.PROCESSED)) / ("smoke" if args.smoke else "full")


def load_patients(args) -> pd.DataFrame:
    p = processed_dir(args) / "adjudication.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run `python -m gaudit.steps.s1_prepare` first")
    return pd.read_csv(p)
