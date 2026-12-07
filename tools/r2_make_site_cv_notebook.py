"""Build the Kaggle notebook for the site-grouped cross-validation (second review, comments 26 and Q6).

The runner tools/r2_site_cv.py is embedded in the notebook (written into the cloned repository at run time), so the notebook works
with the repository's main branch as it is: it needs only the committed package (gaudit.protocol, gaudit.pipelines,
gaudit.pipelines_a1, gaudit.models, gaudit.splits) and the data steps s0_fetch / s1_prepare.
Flow: clone main -> install the libraries the 12 pipelines need -> download the public data and build the patient table -> built-in
smoke test (2 folds, 6 models incl. S002 and S016) -> full run (14 models x 25 site-grouped folds, resumable) -> summary + zip.
Usage: python tools/r2_make_site_cv_notebook.py   ->  notebooks/revision/R2_site_grouped_cv.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = json.loads((ROOT / "kaggle" / "project.json").read_text())
RUNNER = (ROOT / "tools" / "r2_site_cv.py").read_text()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


INTRO = """# R2 — Site-grouped cross-validation of the 12 pipelines (TCGA)

Second-review analysis (comments 26 and Q6). In TCGA every tissue-source site sent tumours of one class only, so random folds can let
a model learn site. Here the outer folds are **grouped by site** (no site in both training and test; classes balanced across folds),
and the 12 audited pipelines plus LR(age + IDH1/2) and LR(all) are re-run with the main study's nested-CV code (same builders, grids,
inner tuning and seeds).

| Item | Value |
|---|---|
| Accelerator | **None (CPU)** — S002 and S016 are small; a GPU does not help |
| Internet | **On** (Settings → Internet) |
| Secret | `GITHUB_TOKEN` (Add-ons → Secrets → attach; read-only token for this repository) |
| Run time | about 2–3 h (14 models × 25 folds; P3, P2 and P1 take longest) |
| Inputs | none for a first run; to **resume**, *Add Input → Your Work → this notebook* (latest version) |

**How to run:** *Save Version → Save & Run All (Commit)*. Nothing needs editing. A smoke test (2 folds, 6 models, including S002 and
S016) runs first; the full run starts only if it prints `SMOKE PASS`.

**Last printed line:** `COMPLETE` → download **`R2_site_cv_output.zip`** from the Output tab and give it to the maintainers.
`NOT COMPLETE` → attach this notebook's own output as input and run again (finished folds are reused).
`FAILED` → send the log to the maintainers.
"""

SETTINGS = f'''# ---- settings ----
REPO = "{PROJECT["repo_https"]}"
BRANCH = "{PROJECT["branch"]}"
GITHUB_SECRET = "GITHUB_TOKEN"     # Add-ons -> Secrets (read-only token for this repository)
JOBS = 2                           # models run in parallel (each uses 2 threads; Kaggle CPU sessions have 4 cores)
MODELS = ""                        # "" = all 14; or a comma list to split the work across accounts
'''

BOOT = '''# ---- bootstrap: clone main (token never printed), install, restore an attached earlier output ----
import os, sys, glob, json, shutil, subprocess, time
from pathlib import Path
T0 = time.time()
W = Path("/kaggle/working"); R = W / "repo"
VERDICT, NOTE = None, ""
if R.exists():
    shutil.rmtree(R)
try:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret(GITHUB_SECRET)
except Exception:
    tok = None
url = REPO.replace("https://", f"https://x-access-token:{tok}@") if tok else REPO
r = subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, url, str(R)], capture_output=True, text=True)
del tok, url
if r.returncode != 0:
    VERDICT, NOTE = "FAILED", "git clone failed: attach the GITHUB_TOKEN secret and switch Internet on (stderr hidden to protect the token)"
else:
    os.chdir(R)
    COMMIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print("repo commit:", COMMIT)
    # Same libraries as the main-study pipeline runs (notebook 44): the base requirements plus the three the A1 pipelines need.
    # Every step below runs in a fresh Python process, so upgrades cannot break the already-loaded kernel.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt", "interpret", "qiskit==2.6.2", "mlxtend==0.25.0"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], check=True)
    os.environ.update(GAUDIT_RESULTS=str(W / "results"), GAUDIT_RAW=str(W / "data/raw"), GAUDIT_PROCESSED=str(W / "data/processed"),
                      GAUDIT_COMMIT=COMMIT, GAUDIT_TIME_BUDGET_S=str(11 * 3600), OMP_NUM_THREADS="2", PYTHONWARNINGS="ignore")
    restored = []
    for prev in glob.glob("/kaggle/input/*/results"):
        shutil.copytree(prev, W / "results", dirs_exist_ok=True); restored.append(prev)
    print("restored earlier output from:", restored or "nothing attached (first run)")
    v = subprocess.run([sys.executable, "-c", "import sklearn, imblearn, numpy, torch, xgboost, lightgbm, interpret, qiskit, mlxtend; "
                        "print('scikit-learn', sklearn.__version__, '| imblearn', imblearn.__version__, '| numpy', numpy.__version__, "
                        "'| torch', torch.__version__, '| xgboost', xgboost.__version__, '| lightgbm', lightgbm.__version__, '| qiskit', qiskit.__version__)"],
                       capture_output=True, text=True)
    print(v.stdout.strip() or v.stderr[-1500:])
'''

WRITE_RUNNER = "# ---- the runner (tools/r2_site_cv.py, embedded so the notebook does not depend on unpushed code) ----\n" \
               f"RUNNER = {RUNNER!r}\n" \
               "if VERDICT is None:\n" \
               "    (R / 'tools' / 'r2_site_cv.py').write_text(RUNNER)\n" \
               "    print('runner written:', len(RUNNER.splitlines()), 'lines')\n"

RUN = '''# ---- data -> smoke test -> full run (all output also archived to results/logs) ----
LOG = W / "results" / "logs"; LOG.mkdir(parents=True, exist_ok=True)
def run_logged(cmd):
    print(">>", cmd, flush=True)
    with open(LOG / "R2_site_cv.stdout.log", "a") as fh:
        fh.write(f"\\n>> {cmd}\\n")
        pr = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in pr.stdout:
            if "Warning" in line or "warnings.warn" in line:
                fh.write(line); continue
            print(line, end=""); fh.write(line)
        return pr.wait()
if VERDICT is None:
    for step in ("s0_fetch", "s1_prepare"):
        if run_logged(f"python -m gaudit.steps.{step}") != 0:
            VERDICT, NOTE = "FAILED", f"{step} failed (data download or Stage 1 checks)"; break
if VERDICT is None:
    shutil.rmtree(W / "results" / "smoke" / "R2_SITE", ignore_errors=True)
    if run_logged("python tools/r2_site_cv.py --smoke --jobs 3") != 0:
        VERDICT, NOTE = "FAILED", "SMOKE TEST FAILED: the full run was not started"
    else:
        print("smoke test passed - starting the full run", flush=True)
if VERDICT is None:
    rc = run_logged(f"python tools/r2_site_cv.py --jobs {JOBS}" + (f" --models {MODELS}" if MODELS else ""))
    VERDICT = {0: "COMPLETE", 3: "NOT COMPLETE"}.get(rc, "FAILED")
    if VERDICT == "FAILED":
        NOTE = f"runner exited with code {rc}"
print(f"elapsed {(time.time() - T0) / 3600:.2f} h")
'''

PACK = '''# ---- package the output (download R2_site_cv_output.zip from the Output tab) ----
O = W / "results" / "full" / "R2_SITE"
if O.exists():
    if (W / "results" / "logs" / "R2_site_cv.stdout.log").exists():
        shutil.copy(W / "results" / "logs" / "R2_site_cv.stdout.log", O / "R2_site_cv.stdout.log")
    (O / "run_info.json").write_text(json.dumps(dict(commit=globals().get("COMMIT"), verdict=VERDICT, hours=round((time.time() - T0) / 3600, 2)), indent=1))
    shutil.make_archive(str(W / "R2_site_cv_output"), "zip", root_dir=W / "results" / "full", base_dir="R2_SITE")
    print("wrote", W / "R2_site_cv_output.zip")
    s = O / "site_cv_summary.csv"
    if s.exists():
        import pandas as pd
        d = pd.read_csv(s)
        cols = [c for c in ("model", "auc_pooled_mean", "gain_vs_LR_age_IDH", "ci95_lo", "ci95_hi", "equiv_0.02") if c in d]
        print(d[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
if NOTE:
    print("note:", NOTE)
if VERDICT == "NOT COMPLETE":
    print("next: Add Input -> Your Work -> this notebook (latest version), then Save & Run All again")
print(VERDICT or "FAILED")
'''


def main() -> int:
    cells = [md(INTRO), code(SETTINGS), code(BOOT), code(WRITE_RUNNER), code(RUN), code(PACK)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "revision" / "R2_site_grouped_cv.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
