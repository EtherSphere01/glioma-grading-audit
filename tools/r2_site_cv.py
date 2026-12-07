"""Second review (comments 26 and Q6): site-grouped cross-validation of the 12 audited pipelines and the two logistic baselines in TCGA.

In TCGA every tissue-source site contributed tumours of one class only (the site code is part of the barcode), so random folds put
patients from the same site in training and test. Here the outer folds are grouped by site:
  splits   5 folds x 5 repeats grouped by site and balanced by class (site_splits; sklearn StratifiedGroupKFold left one-class folds) -> splits_TCGA_site.json (hashed);
           no site appears in both the training and the test part of any fold (asserted).
  runner   the main study's nested CV unchanged (gaudit.protocol.nested_cv): same pipeline builders, grids, inner 4-fold tuning on the
           training part, model seed 1000 * repeat + fold. The inner tuning folds are not grouped (as in the main study).
  metric   a test fold can hold few sites, so the primary metric is the AUC of the pooled out-of-fold predictions of each repeat (as the
           leave-site-out check in r1_project_confound.py); per-fold AUCs are kept where both classes are present.
  gain     pooled AUC of a pipeline minus that of LR(age + IDH1/2) in the same repeat, averaged over the 5 repeats; 95% and 90% intervals
           by a paired patient bootstrap (2,000 resamples, the same patients for both models and all repeats).
Modes
  (default)   run all 14 models (resumable unit store; stops cleanly before the time budget, GAUDIT_TIME_BUDGET_S)
  --smoke     2 folds of repeat 0, reduced grids, 6 models, separate folder: checks that everything runs
  --compare   local, after the Kaggle output is copied back: site-grouped vs random folds (the main study's predictions in results/full/S4)
Output: <results>/full/R2_SITE/ splits_TCGA_site.json, pred_<model>.csv, site_cv_repeat_auc.csv, site_cv_summary.csv, status.json
        (--compare) results/full/R2_SITE/site_vs_random.csv
Usage: python tools/r2_site_cv.py [--jobs 2] [--models P6_oversampling_ensemble,...] | --smoke | --compare
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit import config  # noqa: E402
from gaudit.splits import load_splits, save_splits  # noqa: E402

BASE = "LR_age_IDH"
PIPES = ["P1_stacking_GB_LR", "P2_GAM", "P3_RFE_SMOTE_voting", "P4_LASSO_XGBoost", "P5_LightGBM", "P6_oversampling_ensemble",
         "P7_XGBoost", "P8_voting_FS_ensemble", "A1_S045_weighted_FS_SVM", "A1_S080_LR", "A1_S002_gated_fusion", "A1_S016_VQC"]
MODELS = [BASE, "LR"] + PIPES
# longest first (main-study TCGA run times), so parallel workers finish together
ORDER = ["P3_RFE_SMOTE_voting", "P2_GAM", "P1_stacking_GB_LR", "A1_S016_VQC", "P8_voting_FS_ensemble", "P6_oversampling_ensemble",
         "P4_LASSO_XGBoost", "A1_S045_weighted_FS_SVM", "P5_LightGBM", "P7_XGBoost", "A1_S002_gated_fusion", "LR", "A1_S080_LR", BASE]
SMOKE_MODELS = [BASE, "LR", "P6_oversampling_ensemble", "A1_S080_LR", "A1_S002_gated_fusion", "A1_S016_VQC"]


def out_dir(smoke: bool) -> Path:
    res = Path(os.environ.get("GAUDIT_RESULTS", ROOT / "results"))
    return res / ("smoke" if smoke else "full") / "R2_SITE"


def patients() -> pd.DataFrame:
    p = Path(os.environ.get("GAUDIT_PROCESSED", ROOT / "data" / "processed")) / "full" / "adjudication.csv"
    A = pd.read_csv(p, dtype={"site": str})
    return A[A.cohort == "TCGA"].reset_index(drop=True)


def site_splits(T: pd.DataFrame, n_rep: int = 5, k: int = 5) -> list[dict]:
    """Class-stratified site grouping. Every TCGA site holds one class, so sklearn's StratifiedGroupKFold can leave a test fold with one
    class. Instead, within each class the sites are put in a random order (seeded by the repeat) and each is assigned to the fold with
    the fewest patients of that class so far: every fold gets about 1/k of the LGG and 1/k of the GBM patients, no site is split."""
    out = []
    size = T.groupby("site").size()
    cls = T.groupby("site").y_hist.agg(lambda v: int(v.mean() >= 0.5))  # every TCGA site is single-class
    for rep in range(n_rep):
        rng = np.random.default_rng(rep)
        fold_of = {}
        for c in (0, 1):
            sites = list(cls[cls == c].index)
            rng.shuffle(sites)
            fill = np.zeros(k)
            for s in sites:
                f = int(np.argmin(fill))
                fold_of[s] = f
                fill[f] += size[s]
        fo = T.site.map(fold_of).values
        for f in range(k):
            te, tr = np.where(fo == f)[0], np.where(fo != f)[0]
            out.append({"repeat": rep, "fold": f, "train": T.patient_id.iloc[tr].tolist(), "test": T.patient_id.iloc[te].tolist()})
            assert not set(T.site.iloc[tr]) & set(T.site.iloc[te]), "a site is in both training and test"
    return out


def maker(name: str, cohort: str = "TCGA"):
    """Same branches as gaudit.steps.s4_benchmark: (make(seed), grid, spec version, features)."""
    from gaudit.models import registry
    from gaudit.pipelines import PIPELINES, SPEC_VERSION, build as build_pipeline, grid_for
    from gaudit.pipelines_a1 import A1_PIPELINES, A1_SPEC, a1_features, build_a1, grid_a1
    feats = config.SHARED_FEATURES
    if name in A1_PIPELINES:
        f = a1_features(cohort, config.SHARED_FEATURES)
        return (lambda s: build_a1(name, s, f)[0]), grid_a1(name), A1_SPEC, f
    if name in PIPELINES:
        make = lambda s: build_pipeline(name, s, feats)[0]  # noqa: E731
        return make, grid_for(name, make(0)), SPEC_VERSION.get(name, ""), feats
    spec = registry()[name]
    return (lambda s: spec.build(s, feats)), spec.grid, "", feats


def run_model(name: str, splits: list[dict], h: str, store: Path, smoke: bool) -> tuple[str, pd.DataFrame, float]:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        import torch
        torch.set_num_threads(2)
    except ImportError:
        pass
    from gaudit.protocol import nested_cv, smoke_grid
    T = patients()
    make, grid, spec, feats = maker(name)
    t0 = time.time()
    pr = nested_cv(T, name, make, smoke_grid(grid) if smoke else grid, splits, h, feats, store, spec=spec)
    return name, pr, time.time() - t0


def pooled(pred: pd.DataFrame) -> pd.Series:
    return pred.groupby("repeat").apply(lambda g: roc_auc_score(g.y, g.p), include_groups=False)


def summarise(preds: dict[str, pd.DataFrame], n_boot: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-repeat pooled AUC and the paired-bootstrap gain over LR(age + IDH)."""
    rows = []
    for m, p in preds.items():
        for r, a in pooled(p).items():
            g = p[p.repeat == r]
            fa = [roc_auc_score(x.y, x.p) for _, x in g.groupby("fold") if x.y.nunique() == 2]
            rows.append(dict(model=m, repeat=int(r), auc_pooled=float(a), auc_fold_mean=float(np.mean(fa)) if fa else np.nan,
                             folds_two_classes=len(fa), n=len(g)))
    R = pd.DataFrame(rows)
    if BASE not in preds:
        return R, pd.DataFrame()
    # wide matrices: patient x repeat, for the bootstrap
    def wide(p):
        return p.pivot_table(index="patient_id", columns="repeat", values="p")
    b = wide(preds[BASE])
    y = preds[BASE].drop_duplicates("patient_id").set_index("patient_id").y.loc[b.index].values
    reps = list(b.columns)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    idx = [i for i in idx if y[i].min() != y[i].max()]

    def mean_auc(P, i=None):
        yy = y if i is None else y[i]
        return np.mean([roc_auc_score(yy, P[:, j] if i is None else P[i, j]) for j in range(P.shape[1])])

    B = b[reps].values
    S = []
    for m, p in preds.items():
        w = wide(p).reindex(index=b.index, columns=reps)
        if w.isna().any().any():
            S.append(dict(model=m, status=f"incomplete ({int(w.notna().all(axis=0).sum())}/{len(reps)} repeats)"))
            continue
        P = w.values
        d0 = mean_auc(P) - mean_auc(B)
        bs = np.array([mean_auc(P, i) - mean_auc(B, i) for i in idx]) if m != BASE else np.zeros(1)
        rr = R[R.model == m]
        S.append(dict(model=m, status="complete", repeats=len(reps), auc_pooled_mean=float(rr.auc_pooled.mean()),
                      auc_pooled_min=float(rr.auc_pooled.min()), auc_pooled_max=float(rr.auc_pooled.max()),
                      gain_vs_LR_age_IDH=float(d0), ci95_lo=float(np.percentile(bs, 2.5)), ci95_hi=float(np.percentile(bs, 97.5)),
                      ci90_lo=float(np.percentile(bs, 5)), ci90_hi=float(np.percentile(bs, 95)),
                      **{f"equiv_{e}": bool(-e < np.percentile(bs, 5) and np.percentile(bs, 95) < e) for e in (0.01, 0.02, 0.03)}))
    return R, pd.DataFrame(S)


def run(args) -> int:
    smoke = args.smoke
    O = out_dir(smoke)
    O.mkdir(parents=True, exist_ok=True)
    T = patients()
    sp_path = O / "splits_TCGA_site.json"
    if not sp_path.exists():
        save_splits(site_splits(T), sp_path)
    splits, h = load_splits(sp_path)
    ids = set(T.patient_id)
    for r in {s["repeat"] for s in splits}:
        test = [p for s in splits if s["repeat"] == r for p in s["test"]]
        assert len(test) == len(set(test)) and set(test) == ids, f"repeat {r} does not cover the cohort exactly once"
    fs = pd.DataFrame([dict(repeat=s["repeat"], fold=s["fold"], n_test=len(s["test"]),
                            gbm_share=float(T.set_index("patient_id").loc[s["test"], "y_hist"].mean()),
                            sites_test=int(T.set_index("patient_id").loc[s["test"], "site"].nunique())) for s in splits])
    fs.to_csv(O / "site_cv_fold_sizes.csv", index=False)
    print(f"TCGA {len(T)} patients, {T.site.nunique()} sites; split hash {h[:12]}; GBM share per test fold "
          f"{fs.gbm_share.min():.2f}-{fs.gbm_share.max():.2f}; sites per test fold {fs.sites_test.min()}-{fs.sites_test.max()}", flush=True)
    if smoke:
        splits = [s for s in splits if s["repeat"] == 0][:2]
    names = args.models.split(",") if args.models else (SMOKE_MODELS if smoke else MODELS)
    names = sorted(names, key=lambda n: ORDER.index(n) if n in ORDER else 0)
    res = Parallel(n_jobs=args.jobs, backend="loky")(delayed(run_model)(n, splits, h, O / "units", smoke) for n in names)
    status, preds = {}, {}
    for n, pr, sec in res:
        u = pr.groupby(["repeat", "fold"]).ngroups if len(pr) else 0
        status[n] = "complete" if u == len(splits) else f"partial {u}/{len(splits)}"
        print(f"{n}: {status[n]} ({sec / 60:.1f} min)", flush=True)
        if len(pr):
            pr.to_csv(O / f"pred_{n}.csv", index=False)
            preds[n] = pr
    if not smoke:
        R, S = summarise(preds)
        R.to_csv(O / "site_cv_repeat_auc.csv", index=False)
        S.to_csv(O / "site_cv_summary.csv", index=False)
        if len(S):
            print(S.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    (O / "status.json").write_text(json.dumps(dict(split_hash=h, status=status), indent=1))
    complete = all(v == "complete" for v in status.values()) and len(status) == len(names)
    if smoke:
        for n, pr in preds.items():
            a = roc_auc_score(pr.y, pr.p)
            print(f"smoke {n}: pooled AUC over {pr.groupby(['repeat', 'fold']).ngroups} folds = {a:.3f}")
            assert 0.6 < a <= 1.0, f"smoke AUC for {n} out of range"
        print("SMOKE PASS" if complete else "SMOKE FAILED")
        return 0 if complete else 1
    print("COMPLETE" if complete else "NOT COMPLETE")
    return 0 if complete else 3


def compare() -> int:
    """Site-grouped vs random folds: same models, same pooled-per-repeat metric (main-study predictions from the S4 Kaggle runs)."""
    O = out_dir(False)
    site = {Path(f).stem[5:]: pd.read_csv(f) for f in glob.glob(str(O / "pred_*.csv"))}
    rnd = {}
    for m in MODELS:
        fs = sorted(glob.glob(str(ROOT / "results" / "full" / "S4" / "*" / f"pred_TCGA_{m}.csv")))
        fs = [f for f in fs if ".prev" not in f]
        if fs:
            rnd[m] = pd.read_csv(fs[0])
    Rs, Ss = summarise(site)
    Rr, Sr = summarise(rnd)
    M = Ss.merge(Sr, on="model", suffixes=("_site", "_random"))
    M["auc_site_minus_random"] = M.auc_pooled_mean_site - M.auc_pooled_mean_random
    M["gain_site_minus_random"] = M.gain_vs_LR_age_IDH_site - M.gain_vs_LR_age_IDH_random
    M.to_csv(O / "site_vs_random.csv", index=False)
    cols = ["model", "auc_pooled_mean_random", "auc_pooled_mean_site", "auc_site_minus_random", "gain_vs_LR_age_IDH_random",
            "gain_vs_LR_age_IDH_site", "ci95_lo_site", "ci95_hi_site", "equiv_0.02_site"]
    print(M[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    return compare() if a.compare else run(a)


if __name__ == "__main__":
    raise SystemExit(main())
