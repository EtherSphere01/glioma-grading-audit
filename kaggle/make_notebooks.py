"""Generate the Kaggle notebooks (skill anatomy: header run-card -> settings -> bootstrap -> GPU check -> run + verdict) and kaggle/ACCOUNT_PLAN.md.

Notebook anatomy (do not hand-edit generated notebooks; edit this file and re-run `python kaggle/make_notebooks.py`):
  1. Header: title, purpose, table (account, accelerator, expected run time, internet, secret, previous outputs, share-as name),
     datasets to attach, how to run, what to do on NOT COMPLETE, meaning of the last printed line.
  2. Settings: repo URL, branch, secret names, commands, REQUIRE_GPU, share-as name.
  3. Bootstrap: clone latest main (token only via URL credential, never printed), discarded-commit guard, install, restore attached outputs.
  4. GPU check (GPU notebooks): no GPU -> verdict WAITING FOR INPUT with the exact fix (never silently runs on CPU).
  5. Run: s0_fetch + s1_prepare (count checks) + the stage's commands; exit codes 0/3/4/other -> STAGE COMPLETE / NOT COMPLETE / WAITING FOR INPUT / FAILED.
  6. Optional upload to the private Hugging Face dataset (HF_TOKEN), only for STAGE COMPLETE / NOT COMPLETE.
  7. Verdict: the LAST printed line is exactly one of STAGE COMPLETE, NOT COMPLETE, WAITING FOR INPUT, FAILED.
Secrets (Kaggle > Add-ons > Secrets): GITHUB_TOKEN (read-only, this private repo; one token for accounts A-E), HF_TOKEN (optional)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = json.loads((ROOT / "kaggle" / "project.json").read_text())
PRE = PROJECT["slug_prefix"]

SPECS = [
    dict(file="00_any_account_env_check", account="any", gpu=False, hours="5-10 min",
         title="Stage 0 - environment and data check",
         purpose="Clones the repository, installs dependencies, downloads the public data (UCI + cBioPortal) and runs the Stage 1 data checks "
                 "(cohort counts, WHO CNS5 adjudication counts, patient overlap). Run it once on every account to confirm the setup.",
         cmds=[], attach=[], share=None, resume=False),
    dict(file="01_any_account_gpu_smoke_test", account="any", gpu=True, hours="10-20 min",
         title="Stage 0b - GPU smoke test",
         purpose="Runs the whole pipeline on tiny settings (S1 -> S6), confirms that a GPU and CUDA are visible, and runs the GPU models "
                 "(TabPFN v2, FT-Transformer) on a tiny split. It must print `SMOKE PASSED`, `cuda True` and end with `STAGE COMPLETE`. Send the log to the maintainers before any large run. "
                 "**TabPFN: no token needed** - the code pins the TabPFN v2 weights (open licence). Do NOT add a TabPFN token. If the TabPFN line in the status table says `failed`, send the log to the maintainers.",
         cmds=["python -m gaudit.steps.smoke", "python -c \"import torch; print('cuda', torch.cuda.is_available())\"",
               "python -m gaudit.steps.s4_benchmark --smoke --cohorts TCGA --device gpu --models TabPFNv2,FT_Transformer"], attach=[], share=None, resume=False),
    dict(file="10_account_A_prepare_S1", account="A", gpu=False, hours="5-10 min",
         title="Stage 1 - cohorts, WHO CNS5 adjudication and frozen splits",
         purpose="Builds the three cohorts (one primary tumour per patient), the rule-based WHO CNS5 reclassification table, and the frozen "
                 "patient-level splits with SHA-256 hashes. Stops with FAILED if any count differs from `configs/expected_counts.json`.",
         cmds=[], attach=[], share=f"{PRE}-s1-prepare", resume=False),
    dict(file="20_account_B_baselines_S2", account="B", gpu=False, hours="0.5-1.5 h",
         title="Stage 2 - reproduction of the reference study and essential baselines",
         purpose="Reconstructs the reference study under its documented implementation (seed-42 split, 13 implementation variants, best-of-26 bound, "
                 "25 resamples with seeded SHAP) and runs the essential baselines (IDH rule, LR age+IDH, LR, reference-study stacking, HistGB) in nested CV on TCGA.",
         cmds=["python -m gaudit.steps.s2_baselines"], attach=[], share=f"{PRE}-s2-baselines", resume=True),
    dict(file="30_account_B_external_S3", account="B", gpu=False, hours="0.5-1 h",
         title="Stage 3 - external evaluation on the historical label",
         purpose="Trains each essential model on one cohort (tuning on that cohort only) and predicts the other two once: AUC with bootstrap CI, "
                 "calibration, and a labelled recalibration analysis. WHO CNS5 analyses are separate (Stage 5).",
         cmds=["python -m gaudit.steps.s3_external"], attach=[], share=f"{PRE}-s3-external", resume=False),
    dict(file="40_account_C_benchmark_TCGA_cpu", account="C", gpu=False, hours="4-8 h",
         title="Stage 4a - fair benchmark on TCGA (CPU models and published pipelines)",
         purpose="Nested cross-validation (5 folds x 5 repeats, inner 4-fold tuning with an equal budget) of all CPU models and the eight published "
                 "pipelines in fair mode on the frozen TCGA splits.",
         cmds=["python -m gaudit.steps.s4_benchmark --cohorts TCGA --device cpu"], attach=[], share=f"{PRE}-s4-tcga-cpu", resume=True),
    dict(file="41_account_D_benchmark_MSK_GLASS_cpu", account="D", gpu=False, hours="4-8 h",
         title="Stage 4b - fair benchmark on MSK and GLASS (CPU models and published pipelines)",
         purpose="Same protocol as Stage 4a on the MSK and GLASS cohorts.",
         cmds=["python -m gaudit.steps.s4_benchmark --cohorts MSK,GLASS --device cpu"], attach=[], share=f"{PRE}-s4-msk-glass-cpu", resume=True),
    dict(file="42_account_D_benchmark_gpu", account="D", gpu=True, hours="2-4 h GPU",
         title="Stage 4c - fair benchmark, GPU models (TabPFN v2, FT-Transformer)",
         purpose="Same protocol for the GPU models on all three cohorts. NAIM is skipped until vendoring its code is authorised. "
                 "**TabPFN: no token needed** (the code pins the open TabPFN v2 weights; do not add a TabPFN token). Run only after `01` printed SMOKE PASSED.",
         cmds=["python -m gaudit.steps.s4_benchmark --cohorts TCGA,MSK,GLASS --device gpu"], attach=[], share=f"{PRE}-s4-gpu", resume=True),
    dict(file="43_account_A_cgga_S3b", account="A", gpu=False, hours="0.5-1.5 h", smoke_first=True,
         title="Stage 3b - CGGA as a 4th independent cohort",
         purpose="Downloads the CGGA clinical + 20-gene table published as supplementary data of P3 (CC BY; checked against pinned SHA-256 values and "
                 "against the uncoded table), keeps primary tumours (129; all 195 as a sensitivity analysis), and runs (1) transport TCGA/MSK/GLASS -> CGGA "
                 "and CGGA -> each cohort, (2) nested CV inside CGGA for the essential models and all eight published pipelines. "
                 "**Built-in smoke test:** the notebook first runs this stage on tiny settings in a separate folder; if that fails it stops with FAILED "
                 "before the full run. **No tokens beyond GITHUB_TOKEN (and optional HF_TOKEN) are needed.**",
         cmds=["python -m gaudit.steps.s3b_cgga"], attach=[], share=f"{PRE}-s3b-cgga", resume=True),
    dict(file="44_account_A_a1_pipelines", account="A", gpu=False, hours="1-2 h", smoke_first=True,
         title="Stage 4d - addendum A1: the Q1-venue pipelines from the systematic review",
         purpose="Preregistration addendum A1 (docs/PREREG_ADDENDUM_EXTENDED.md): the four Q1-journal pipelines not in P1-P8 (S045 weighted "
                 "LASSO+mRMR selection + SVM, S080 logistic regression, S002 gated fusion network, S016 simulated 5-qubit variational classifier), "
                 "specified from their full texts (plan_build/13_PRISMA/A1_SPECS.md), nested CV on the frozen splits of TCGA, MSK and GLASS. "
                 "**Built-in smoke test:** runs this stage on tiny settings in a separate folder first; FAILED before the full run if it fails. "
                 "**No tokens beyond GITHUB_TOKEN (and optional HF_TOKEN) are needed.**",
         cmds=["python -m gaudit.steps.s4_benchmark --models a1 --cohorts TCGA,MSK,GLASS"], attach=[], share=f"{PRE}-s4-a1", resume=True),
    dict(file="45_account_B_ablation", account="B", gpu=False, hours="4-8 h", smoke_first=True,
         title="Stage 4e - addendum A1: component ablation of the published pipelines (TCGA)",
         purpose="Preregistration addendum A1 section 5: for P1-P8 and the A1 pipelines, one variant per component (no oversampling, no feature "
                 "selection, no tuning, best single ensemble member, logistic regression as final model), nested CV on the frozen TCGA splits. "
                 "Descriptive. **Built-in smoke test** first. **No tokens beyond GITHUB_TOKEN (and optional HF_TOKEN) are needed.**",
         cmds=["python -m gaudit.steps.s4_benchmark --models ablation --cohorts TCGA"], attach=[], share=f"{PRE}-s4-ablation", resume=True),
    dict(file="50_account_E_analyses_S5", account="E", gpu=False, hours="2-4 h",
         title="Stage 5 - explanation reliability and dataset audits",
         purpose="Explanation stability across near-equally accurate models, seeds, IDH strata and cohorts (seeded SHAP, permutation, label-permutation "
                 "sanity check); TCGA site-label structure; survival validity; leakage optimism (leaky by design); split lottery of the reference "
                 "pipeline (1,000 splits); robustness; exploratory WHO CNS5 label task.",
         cmds=["python -m gaudit.steps.s5_analyses"], attach=[], share=f"{PRE}-s5-analyses", resume=False),
    dict(file="90_account_E_report_S6", account="E", gpu=False, hours="10-30 min",
         title="Stage 6 - statistics, tables and figures",
         purpose="Reads the saved predictions and summaries of Stages 2-5 (never refits models): AUC with CIs, DeLong and TOST against LR(age+IDH) "
                 "with Holm correction, Friedman-Nemenyi, and the main tables and figures (vector PDF + 600-dpi PNG).",
         cmds=["python -m gaudit.steps.s6_report"],
         attach=[f"{PRE}-s2-baselines", f"{PRE}-s3-external", f"{PRE}-s4-tcga-cpu", f"{PRE}-s4-msk-glass-cpu", f"{PRE}-s4-gpu", f"{PRE}-s5-analyses"],
         share=f"{PRE}-s6-final-results", resume=False),
]
MERGE_ACCOUNT = "E"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def header(s):
    acc = "**GPU T4 x1** (or P100)" if s["gpu"] else "**None (CPU)**"
    prev = ("only when resuming: *Add Input -> Your Work -> this notebook* (its latest version)" if s["resume"] else "not needed")
    share = (f"`{s['share']}` (share with account {MERGE_ACCOUNT})" if s["share"] else "do not share")
    attach = "\n".join(f"- `{a}`" for a in s["attach"]) if s["attach"] else "- none (the notebook downloads the public data itself)"
    lines = [f"# {s['title']}", "", s["purpose"], "",
             "| Item | Value |", "|---|---|",
             f"| Account | {s['account'] if s['account'] != 'any' else 'any (run once on each of A-E)'} |",
             f"| Accelerator | {acc} |",
             f"| Expected run time | about {s['hours']} |",
             "| Internet | **On** (Settings -> Internet; needs a phone-verified account) |",
             "| Secret | `GITHUB_TOKEN` (Add-ons -> Secrets -> attach; read-only, this repository). Optional: `HF_TOKEN` |",
             f"| Previous outputs | {prev} |",
             f"| Share the output as | {share} |", "",
             "**Datasets to attach**", "", attach, "",
             "**How to run:** attach the inputs, check the accelerator, then *Save Version -> Save & Run All (Commit)*. Nothing needs editing.", ""]
    if s["resume"]:
        lines += ["**If the session stops (12 h limit) or the last line says `NOT COMPLETE`:** open this notebook, *Add Input -> Your Work -> this notebook* "
                  "(its latest version), and *Save & Run All* again. Finished units are found in the attached output and skipped; work continues where it stopped.", ""]
    lines += ["**Last printed line:** `STAGE COMPLETE` (share the output as named above), `NOT COMPLETE` (run again as above), "
              "`WAITING FOR INPUT` (attach the named input or switch on the GPU, then run again) or `FAILED` (send the log to the maintainers; do not share the output)."]
    if s["share"]:
        lines += ["", f"**After STAGE COMPLETE:** saved version -> *Output* -> *New Dataset* (private) named `{s['share']}` -> share it with account {MERGE_ACCOUNT}."]
    return "\n".join(lines) + "\n"


SETTINGS = '''# ---- settings (generated) ----
REPO_URL = "{repo}"
BRANCH = "{branch}"
GITHUB_SECRET = "GITHUB_TOKEN"     # read-only token for this private repository (Kaggle secret)
HF_SECRET = "HF_TOKEN"             # optional: upload results to the private Hugging Face dataset
HF_REPO = "{hf_repo}"
STAGE = "{stage}"
COMMANDS = {cmds}
REQUIRE_GPU = {gpu}
SHARE_AS = {share}
VERDICT = None                     # set to STAGE COMPLETE / NOT COMPLETE / WAITING FOR INPUT / FAILED
NOTE = ""
'''

BOOT = '''# ---- bootstrap: clone latest main (token never printed), guard discarded commits, install, restore attached outputs ----
import os, sys, json, glob, shutil, subprocess, pathlib
W = pathlib.Path("/kaggle/working"); R = W / "repo"
token = None
try:
    from kaggle_secrets import UserSecretsClient
    try:
        token = UserSecretsClient().get_secret(GITHUB_SECRET)
    except Exception:
        token = None
except ImportError:
    pass
url = REPO_URL.replace("https://", f"https://x-access-token:{token}@") if token else REPO_URL
if R.exists():
    shutil.rmtree(R)
r = subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, url, str(R)], capture_output=True, text=True)
del token, url
if r.returncode != 0:
    VERDICT, NOTE = "WAITING FOR INPUT", f"git clone failed: attach the secret {GITHUB_SECRET} (Add-ons -> Secrets) and switch Internet on. (stderr hidden to protect the token)"
else:
    os.chdir(R)
    COMMIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print("commit", COMMIT)
    if COMMIT in json.load(open("configs/discarded_commits.json"))["discarded_commits"]:
        VERDICT, NOTE = "FAILED", f"commit {COMMIT} is registered as discarded - refusing to run"
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], check=True)
        os.environ.update(GAUDIT_RESULTS=str(W / "results"), GAUDIT_RAW=str(W / "data/raw"), GAUDIT_PROCESSED=str(W / "data/processed"),
                          GAUDIT_COMMIT=COMMIT, GAUDIT_TIME_BUDGET_S=str(11 * 3600), OMP_NUM_THREADS="4")
        restored = []
        for prev in glob.glob("/kaggle/input/*/results"):
            shutil.copytree(prev, W / "results", dirs_exist_ok=True); restored.append(prev)
        print("restored outputs from:", restored or "nothing attached")
'''

GPU = '''# ---- GPU check: never runs a GPU stage on CPU ----
if VERDICT is None and REQUIRE_GPU:
    try:
        import torch
        ok = torch.cuda.is_available()
    except Exception:
        ok = False
    if not ok:
        VERDICT, NOTE = "WAITING FOR INPUT", "No GPU visible: Settings -> Accelerator -> GPU T4 x1 (phone-verified account), then Save & Run All again."
    else:
        print("GPU:", torch.cuda.get_device_name(0))
'''

HELPERS = '''# ---- helpers: Hugging Face upload (periodic + final) and stdout archive ----
import threading, time as _time
LOG = W / "results" / "logs"; LOG.mkdir(parents=True, exist_ok=True)
STDOUT_LOG = LOG / f"{STAGE}.stdout.log"
def hf_upload(tag):
    """Upload /kaggle/working/results to the private HF dataset (skipped without HF_TOKEN). Never prints the token."""
    try:
        from kaggle_secrets import UserSecretsClient
        from huggingface_hub import HfApi
        try:
            hf = UserSecretsClient().get_secret(HF_SECRET)
        except Exception:
            hf = None
        if not hf:
            print(f"[{tag}] Hugging Face upload skipped: no HF_TOKEN secret attached (optional; results stay in /kaggle/working/results)"); return
        api = HfApi(token=hf); del hf
        who = api.whoami()
        ns, name = HF_REPO.split("/", 1)
        repo_id = f"{who['name']}/{name}" if ns == "auto" else HF_REPO
        if ns not in ("auto", who["name"]) and ns not in [o.get("name") for o in who.get("orgs", [])]:
            print(f"  warning: HF_TOKEN belongs to '{who['name']}', not '{ns}'")
        api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(W / "results"), path_in_repo=f"runs/{COMMIT}/{STAGE}",
                          commit_message=f"{STAGE} {tag}")
        print(f"[{tag}] uploaded results to {repo_id} (account {who['name']})")
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        print(f"[{tag}] Hugging Face upload skipped:", type(e).__name__, f"(HTTP {status})" if status else "", (str(e).splitlines() or [""])[0][:300])
        if status == 401:
            print("  -> the token was not accepted: re-copy it into the HF_TOKEN secret or create a new one")
        elif status == 403:
            print("  -> permission refused: the token needs write access to HF_REPO's namespace")
        elif status == 404:
            print("  -> namespace not found: check HF_REPO")
'''

RUN = '''# ---- run: data download + Stage 1 checks + this stage; stdout archived; periodic upload every 45 min; exit codes -> verdict ----
CODES = {0: None, 3: "NOT COMPLETE", 4: "WAITING FOR INPUT"}
def run_logged(cmd):
    print(">>", cmd, flush=True)
    with open(STDOUT_LOG, "a") as fh:
        fh.write(f"\\n>> {cmd}\\n")
        pr = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        last = _time.time()
        for line in pr.stdout:
            print(line, end=""); fh.write(line)
            if _time.time() - last > 45 * 60:
                fh.flush(); threading.Thread(target=hf_upload, args=("progress",), daemon=True).start(); last = _time.time()
        return pr.wait()
if VERDICT is None:
    for cmd in ["python -m gaudit.steps.s0_fetch", "python -m gaudit.steps.s1_prepare"] + COMMANDS:
        rc = run_logged(cmd)
        if rc != 0:
            VERDICT = CODES.get(rc) or "FAILED"
            NOTE = f"`{cmd}` exited with code {rc}" + (" (Stage 1 data checks failed - see results/full/S1/data_checks.json)" if "s1_prepare" in cmd else "")
            break
    else:
        VERDICT = "STAGE COMPLETE"
'''

_RUN_DEFS, _RUN_LOOP = RUN.split("if VERDICT is None:\n    for cmd in", 1)
RUN_SMOKE_FIRST = _RUN_DEFS.replace("# ---- run: data download", "# ---- run (with built-in smoke test): data download") + '''# built-in smoke test: this notebook's own commands on tiny settings in a fresh folder; the full run starts only if it passes
import shutil as _sh
SMOKE_DIR = W / "smoke_check"
if VERDICT is None:
    if run_logged("python -m gaudit.steps.s0_fetch") != 0:
        VERDICT, NOTE = "FAILED", "data download failed"
if VERDICT is None:
    _sh.rmtree(SMOKE_DIR, ignore_errors=True)
    for cmd in ["python -m gaudit.steps.s1_prepare --smoke"] + [c + " --smoke" for c in COMMANDS]:
        rc = run_logged(f"GAUDIT_RESULTS={SMOKE_DIR} " + cmd)
        if rc != 0:
            VERDICT, NOTE = "FAILED", f"SMOKE TEST FAILED (`{cmd}` exited with code {rc}); the full run was not started - send the log to the maintainers"
            break
    else:
        print("SMOKE TEST PASSED - starting the full run", flush=True)
# full run (data already downloaded above)
if VERDICT is None:
    for cmd in''' + _RUN_LOOP.replace('["python -m gaudit.steps.s0_fetch", "python -m gaudit.steps.s1_prepare"] + COMMANDS', '["python -m gaudit.steps.s1_prepare"] + COMMANDS')
assert '"python -m gaudit.steps.s1_prepare"] + COMMANDS' in RUN_SMOKE_FIRST

UPLOAD = '''# ---- final upload to the private Hugging Face dataset (only for STAGE COMPLETE / NOT COMPLETE) ----
if VERDICT in ("STAGE COMPLETE", "NOT COMPLETE"):
    hf_upload("final")
'''

VERDICT_CELL = '''# ---- verdict (the LAST printed line) ----
if NOTE:
    print("note:", NOTE)
if VERDICT == "STAGE COMPLETE" and SHARE_AS:
    print(f"next: Output -> New Dataset (private) named {SHARE_AS}, share with account {merge}")
print(VERDICT or "FAILED")
'''


def build(s):
    cells = [md(header(s)),
             code(SETTINGS.format(repo=PROJECT["repo_https"], branch=PROJECT["branch"], hf_repo=PROJECT["hf_repo"], stage=s["file"],
                                  cmds=repr(s["cmds"]), gpu=s["gpu"], share=repr(s["share"]))),
             code(BOOT)]
    if s["gpu"]:
        cells.append(code(GPU))
    cells += [code(HELPERS), code(RUN_SMOKE_FIRST if s.get("smoke_first") else RUN), code(UPLOAD), code(VERDICT_CELL.replace("{merge}", MERGE_ACCOUNT))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4" if s["gpu"] else "none", "isInternetEnabled": True, "isGpuEnabled": s["gpu"]}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks"
    (out / f"{s['file']}.ipynb").write_text(json.dumps(nb, indent=1))
    (out / s["file"]).mkdir(parents=True, exist_ok=True)
    user = PROJECT["kaggle_users"].get(s["account"].lower(), PROJECT["kaggle_users"]["a"])
    (out / s["file"] / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{PRE}-{s['file'].replace('_', '-').lower()}", "title": f"{PRE} {s['file']}", "code_file": f"../{s['file']}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": s["gpu"], "enable_internet": True,
        "dataset_sources": [], "kernel_sources": [], "competition_sources": []}, indent=1))


def main():
    out = ROOT / "notebooks"
    for old in out.glob("*.ipynb"):
        old.unlink()
    for d in [p for p in out.iterdir() if p.is_dir()]:
        for f in d.glob("*"):
            f.unlink()
        d.rmdir()
    for s in SPECS:
        build(s)
    lines = ["# Kaggle account plan (generated by kaggle/make_notebooks.py)", "",
             "Secrets on every account: `GITHUB_TOKEN` (read-only, this private repository; the same token on A-E) and optionally `HF_TOKEN`.",
             "Run nothing beyond `00`/`01` before the user authorises large runs. The last printed line of every notebook is the verdict.", "",
             "| Notebook | Account | Accelerator | Expected time | Attach | Share the output as |", "|---|---|---|---|---|---|"]
    for s in SPECS:
        att = "; ".join(s["attach"]) if s["attach"] else ("its own previous version only when resuming" if s["resume"] else "-")
        lines.append(f"| `{s['file']}` | {s['account']} | {'GPU' if s['gpu'] else 'CPU'} | {s['hours']} | {att} | {s['share'] or '-'} |")
    lines += ["", "## Order", "1. `00_any_account_env_check` on each account; `01_any_account_gpu_smoke_test` once (must print SMOKE PASSED, cuda True).",
              "2. After approval: `10` (A) -> `20`, `30` (B) -> `40` (C), `41`, `42` (D) -> `50` (E) -> `90` (E, with all shared outputs attached).",
              f"3. After each STAGE COMPLETE: Output -> New Dataset (private) with the share name -> share with account {MERGE_ACCOUNT}.",
              "4. NOT COMPLETE: Add Input -> Your Work -> this notebook (latest version) -> Save & Run All again."]
    (ROOT / "kaggle" / "ACCOUNT_PLAN.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(SPECS)} notebooks and kaggle/ACCOUNT_PLAN.md")


if __name__ == "__main__":
    main()
