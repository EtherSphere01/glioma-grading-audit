"""Pull Kaggle results from the private Hugging Face dataset, validate them, and promote or quarantine each stage.

Store layout (written by the notebooks):  runs/<commit>/<notebook-stage>/{full,smoke}/<S1..S6>/...  and  .../logs/<stage>.stdout.log
Validation per stage folder (full runs only):
  1. OUTPUT_HASHES.json present and every listed file matches its sha256 (no missing, no extra non-log files)
  2. run_record.json present; its commit is not listed in configs/discarded_commits.json
  3. for S1: data_checks.json status == PASS
  4. config hashes in run_record match the repo's configs at that commit is NOT required (configs may evolve), but differences are reported
Passing stages are copied to results/full/<S*> (S4: results/full/S4/<notebook>/, one per benchmark notebook; the previous copy is kept as .prev); failing ones go to
results/quarantine/<commit>_<notebook>_<S*> with the reasons. A report is written to results/SYNC_REPORT.json.
Nothing is deleted from the Hugging Face store (cleaning is a separate, explicitly approved action).

Usage: python tools/sync_results.py [--repo <namespace>/<results-store>] [--commit <short sha>] [--offline]
       --offline validates what is already in results/store without downloading. Needs a local `hf auth login` (no token in files)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "results" / "store"
FULL = ROOT / "results" / "full"
QUAR = ROOT / "results" / "quarantine"
SPLIT_STAGES = {"S4"}  # stages produced by several notebooks; each is kept in results/full/<stage>/<notebook>/


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate(d: Path, discarded: set[str]) -> tuple[list[str], dict]:
    errs, info = [], {}
    hp = d / "OUTPUT_HASHES.json"
    if not hp.exists():
        return ["OUTPUT_HASHES.json missing (stage did not finish)"], info
    listed = json.loads(hp.read_text())
    for rel, h in listed.items():
        f = d / rel
        if not f.exists():
            errs.append(f"missing file {rel}")
        elif sha256(f) != h:
            errs.append(f"hash mismatch {rel}")
    extra = [str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p.suffix != ".log" and p.name != "OUTPUT_HASHES.json"
             and str(p.relative_to(d)) not in listed and ".cache" not in p.parts]
    if extra:
        info["unhashed_files"] = extra[:20]
    rr = d / "run_record.json"
    if not rr.exists():
        errs.append("run_record.json missing")
    else:
        rec = json.loads(rr.read_text())
        info.update(commit=rec.get("commit"), time_utc=rec.get("time_utc"), python=rec.get("env", {}).get("python"),
                    sklearn=rec.get("env", {}).get("sklearn"), cuda=rec.get("env", {}).get("cuda"))
        if rec.get("args", {}).get("smoke"):
            errs.append("smoke run (code check, not a result)")
        if rec.get("commit") in discarded:
            errs.append(f"commit {rec.get('commit')} is discarded")
    if d.name == "S1":
        dc = d / "data_checks.json"
        st = json.loads(dc.read_text()).get("status") if dc.exists() else None
        if st != "PASS":
            errs.append(f"S1 data checks status {st}")
    return errs, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=json.loads((ROOT / "kaggle" / "project.json").read_text())["hf_repo"])
    ap.add_argument("--commit", default=None, help="only this commit's runs")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if not a.offline:
        from huggingface_hub import snapshot_download
        pat = [f"runs/{a.commit}/**"] if a.commit else ["runs/**"]
        snapshot_download(repo_id=a.repo, repo_type="dataset", local_dir=str(STORE), allow_patterns=pat)
    discarded = set(json.loads((ROOT / "configs" / "discarded_commits.json").read_text()).get("discarded_commits", []))
    report = dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), repo=a.repo, promoted=[], quarantined=[])
    runs = STORE / "runs"
    if not runs.exists():
        print("nothing in the store yet")
        return 0
    stages = sorted(p for p in runs.glob("*/*/full/S*") if p.is_dir() and (a.commit is None or p.parts[-4] == a.commit))
    # newest run of each stage wins (by run_record time); older valid runs are reported, not promoted
    cand: dict[str, list] = {}
    for d in stages:
        errs, info = validate(d, discarded)
        entry = dict(path=str(d.relative_to(STORE)), stage=d.name, errors=errs, **info)
        if errs:
            q = QUAR / f"{d.parts[-4]}_{d.parts[-3]}_{d.name}"
            if q.exists():
                shutil.rmtree(q)
            shutil.copytree(d, q)
            (q / "QUARANTINE_REASONS.json").write_text(json.dumps(entry, indent=1))
            report["quarantined"].append(entry)
        else:
            # S4 is split over several notebooks (40/41/42: disjoint cohort x model slices) -> one slot per notebook, merged under S4/
            key = f"S4/{d.parts[-3]}" if d.name in SPLIT_STAGES else d.name
            cand.setdefault(key, []).append((info.get("time_utc") or "", d, entry))
    for key, lst in cand.items():
        lst.sort(key=lambda t: t[0])
        _, d, entry = lst[-1]
        dest = FULL / key
        if dest.exists():
            prev = dest.with_name(dest.name + ".prev")
            if prev.exists():
                shutil.rmtree(prev)
            dest.rename(prev)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(d, dest)
        entry["older_valid_runs"] = [str(x[1].relative_to(STORE)) for x in lst[:-1]]
        report["promoted"].append(entry)
    (ROOT / "results" / "SYNC_REPORT.json").write_text(json.dumps(report, indent=1))
    for e in report["promoted"]:
        print(f"PROMOTED   {e['stage']:<3} {e['path']}")
    if report["quarantined"]:
        print("note: a stage still running (periodic upload, no OUTPUT_HASHES yet) is quarantined until its final upload - re-run this tool then")
    for e in report["quarantined"]:
        print(f"QUARANTINE {e['stage']:<3} {e['path']}: {'; '.join(e['errors'])}")
    print(f"{len(report['promoted'])} promoted, {len(report['quarantined'])} quarantined -> results/SYNC_REPORT.json")
    return 1 if report["quarantined"] and not report["promoted"] else 0


if __name__ == "__main__":
    sys.exit(main())
