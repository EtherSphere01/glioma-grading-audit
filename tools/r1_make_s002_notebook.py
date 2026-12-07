"""Build the Kaggle notebook for the S002 tuning-budget check (revision R1, reviewer comment 16).

S002 (gated two-stream neural network) needs PyTorch, so it runs on Kaggle. The notebook is self-contained: the runner code is
embedded, and it imports only modules already on the repository's main branch (gaudit.pipelines_a1, gaudit.splits, gaudit.models).
Same protocol as tools/r1_pipelines.py --budget: frozen 5 x 5 TCGA splits, model seed 1000 * repeat + fold, RandomizedSearchCV with
200 configurations and 4 stratified inner folds (AUC), refit on the outer training fold, scored on the outer test fold.
Resumable: every finished fold is appended to /kaggle/working/r1_s002_budget200_folds.csv and skipped on a re-run (attach the
previous version's output as input data, or keep the session). REPEATS lets two accounts share the work (e.g. "0,1,2" and "3,4").
Usage: python tools/r1_make_s002_notebook.py   ->  notebooks/revision/R1_S002_budget200.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = json.loads((ROOT / "kaggle" / "project.json").read_text())


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


SETTINGS = f'''# ---- settings ----
REPO = "{PROJECT["repo_https"]}"
BRANCH = "{PROJECT["branch"]}"
GITHUB_SECRET = "GITHUB_TOKEN"     # Add-ons -> Secrets (read-only token for this repository)
REPEATS = "0,1,2,3,4"               # split across two accounts if you like: "0,1,2" on one, "3,4" on the other
N_ITER = 200                         # random-search configurations per outer fold
TIME_LIMIT_H = 11.0                  # stop scheduling new folds after this (Kaggle sessions end at 12 h)
OUT = "/kaggle/working/r1_s002_budget200_folds.csv"
'''

BOOT = '''# ---- bootstrap: clone main (token never printed), install ----
import os, sys, subprocess, time, shutil
from pathlib import Path
T0 = time.time()
R = Path("/kaggle/working/repo")
if not R.exists():
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret(GITHUB_SECRET)
    url = REPO.replace("https://", f"https://x-access-token:{tok}@")
    r = subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, url, str(R)], capture_output=True, text=True)
    del tok, url
    if r.returncode != 0:
        raise SystemExit("git clone failed: attach the GITHUB_TOKEN secret and switch Internet on (stderr hidden to protect the token)")
os.chdir(R)
# Use Kaggle's preinstalled numpy / pandas / scikit-learn / torch as they are: installing requirements files here would upgrade
# numpy under packages already loaded by the kernel and break imports. Only this project's own package is installed (no deps).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], check=True)
import numpy, pandas, sklearn, scipy, torch
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| scikit-learn", sklearn.__version__, "| scipy", scipy.__version__, "| torch", torch.__version__)
sys.path.insert(0, str(R / "src"))
print("repo commit:", subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
'''

DATA = '''# ---- data: fetch the public cohorts and build the patient table + frozen splits (S1 stops on any count mismatch) ----
for step in ("s0_fetch", "s1_prepare"):
    r = subprocess.run([sys.executable, "-m", f"gaudit.steps.{step}"], capture_output=True, text=True)
    print(step, "exit", r.returncode); print("\\n".join(r.stdout.splitlines()[-3:]))
    if r.returncode != 0:
        print(r.stderr[-2000:]); raise SystemExit(f"{step} failed")
'''

RUNNER = '''# ---- runner (identical protocol to tools/r1_pipelines.py --budget) ----
import json, warnings
import numpy as np, pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from joblib import Parallel, delayed
from gaudit import config
from gaudit.models import predict_score
from gaudit.pipelines_a1 import build_a1, a1_features
from gaudit.splits import inner_cv, load_splits

NAME = "A1_S002_gated_fusion"
SPACE = {"n_genes": randint(5, 21), "lr": loguniform(1e-4, 1e-2), "weight_decay": loguniform(1e-6, 1e-3),
         "dropout": uniform(0.1, 0.4), "lam": loguniform(1e-3, 1e-1), "batch": [16, 32, 64]}
A = pd.read_csv(R / "data/processed/full/adjudication.csv")
DF = A[A.cohort == "TCGA"].set_index("patient_id")
SPLITS, SPLIT_HASH = load_splits(R / "data/processed/full/splits_TCGA.json")
FEATS = a1_features("TCGA", config.SHARED_FEATURES)
print("patients", len(DF), "splits", len(SPLITS), "split hash", SPLIT_HASH[:12], "features", len(FEATS))

def fold_unit(s, n_iter):
    import torch
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    seed = 1000 * s["repeat"] + s["fold"]
    tr, te = DF.loc[s["train"]], DF.loc[s["test"]]
    est, _ = build_a1(NAME, seed, FEATS)
    t = time.time()
    cv = RandomizedSearchCV(est, SPACE, n_iter=n_iter, cv=inner_cv(4, seed), scoring="roc_auc", n_jobs=1, refit=True,
                            random_state=seed, error_score=np.nan).fit(tr[FEATS], tr.y_hist)
    p = predict_score(cv.best_estimator_, te[FEATS]); y = te.y_hist.values
    return dict(model=NAME, repeat=s["repeat"], fold=s["fold"], n_iter=n_iter, auc=roc_auc_score(y, p), acc=accuracy_score(y, p >= 0.5),
                inner_best=float(cv.best_score_), seconds=round(time.time() - t, 1), split_hash=SPLIT_HASH[:12],
                best_params=json.dumps({k: (v if isinstance(v, (int, float, str)) else float(v)) for k, v in cv.best_params_.items()}))
'''

SMOKE = '''# ---- smoke test (built in): 1 fold, 3 configurations; must give a sensible AUC before the full run ----
r = fold_unit(SPLITS[0], 3)
print({k: r[k] for k in ("repeat", "fold", "auc", "acc", "seconds")})
assert 0.75 < r["auc"] <= 1.0, "smoke AUC out of range: stop and report"
print("SMOKE PASS")
'''

FULL = '''# ---- full run: resumable, saves after every batch of folds ----
reps = {int(x) for x in REPEATS.split(",")}
done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["repeat", "fold"])
todo = [s for s in SPLITS if s["repeat"] in reps and not ((done["repeat"] == s["repeat"]) & (done["fold"] == s["fold"])).any()]
n_jobs = os.cpu_count() or 4
print(f"{len(todo)} folds to run on {n_jobs} cores ({len(done)} already done)")
while todo and (time.time() - T0) / 3600 < TIME_LIMIT_H:
    batch, todo = todo[:n_jobs], todo[n_jobs:]
    res = Parallel(n_jobs=n_jobs)(delayed(fold_unit)(s, N_ITER) for s in batch)
    done = pd.concat([done, pd.DataFrame(res)], ignore_index=True)
    done.to_csv(OUT, index=False)
    print(f"{len(done)} folds saved; elapsed {(time.time() - T0) / 3600:.2f} h", flush=True)
VERDICT = "COMPLETE" if not todo else "NOT COMPLETE (time limit): re-run this notebook with the output attached to resume"
print(VERDICT)
'''

SUMMARY = '''# ---- summary (share the CSV file with the corresponding author) ----
d = pd.read_csv(OUT)
print(f"folds: {len(d)}; mean AUC {d.auc.mean():.4f} (SD {d.auc.std():.4f}); mean accuracy {d.acc.mean():.4f}")
print("version-1 S002 (fixed settings, same splits): mean AUC 0.9134 on TCGA")
print(d[["repeat", "fold", "auc", "acc", "seconds"]].to_string(index=False))
'''


def main() -> int:
    cells = [md("# R1 — S002 tuning-budget check (200 configurations)\n\nRevision analysis for reviewer comment 16. Needs: **Internet on**, "
                "secret **GITHUB_TOKEN** attached (Add-ons → Secrets). CPU is enough (a GPU does not speed up this small network). "
                "About 7 h for all 25 folds on 4 cores; to finish faster, run on two accounts with `REPEATS = \"0,1,2\"` and `\"3,4\"`. "
                "Download `r1_s002_budget200_folds.csv` from the Output tab when it says COMPLETE. **Start from a fresh session** (Run → Factory reset) if an earlier version of this notebook already ran its install cell in the same session."),
             code(SETTINGS), code(BOOT), code(DATA), code(RUNNER), code(SMOKE), code(FULL), code(SUMMARY)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "revision" / "R1_S002_budget200.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
