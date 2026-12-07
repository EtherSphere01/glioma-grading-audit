"""Revision R1: attribution sign stability with a within-model null, prevalence filter, grouped and IDH-conditional explanations
(reviewer comments 29 and part of 18).

Design (per cohort, seeds 0-4 = the same stratified 75/25 splits as v1 S5; families as v1: LR, HistGB, RF, GB, ExtraTrees, reference-
style stacking):
- 'between' runs: each family fitted with model seed = split seed (as v1);
- 'within' (null) runs: the same family on the same split refitted with 3 further model seeds, each explained with a different SHAP
  sampling seed. Sign flips among these runs of ONE model are the chance level for flips;
- explanations per run: KernelSHAP (500 samples, 30-cluster k-means background; v1 used 200 / 15) direction = mean SHAP of mutated
  minus wild-type carriers; deterministic toggle direction = mean change in predicted P(GBM) when the gene is set 1 vs 0
  (all patients, and within IDH-mutant and IDH-wildtype strata = conditional-on-IDH effects); grouped permutation importance (AUC drop
  when a whole marker group is permuted jointly: astrocytoma IDH1/IDH2/ATRX/TP53, oligodendroglioma CIC/FUBP1/NOTCH1, GBM-like
  EGFR/PTEN/NF1/RB1/PIK3CA/PIK3R1/PDGFRA, age, other genes).
Near-equal = within 0.01 AUC of the best family on that split (v1 rule). Genes are judged only with >= 15 mutated patients in the cohort.
Usage: python tools/r1_attribution.py [--jobs 6]   Output: results/full/R1/attr_runs.csv, attr_sign_summary.csv, attr_groups.csv
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gaudit import config  # noqa: E402
from gaudit.models import predict_score, registry  # noqa: E402

OUT = ROOT / "results" / "full" / "R1"
FAMILIES = ["LR", "HistGB", "RF", "GB", "ExtraTrees", "RS_stacking_GB_LR"]
GENES = config.GENES20
GROUPS = {"astrocytoma markers": ["IDH1", "IDH2", "ATRX", "TP53"], "oligodendroglioma markers": ["CIC", "FUBP1", "NOTCH1"],
          "GBM-like markers": ["EGFR", "PTEN", "NF1", "RB1", "PIK3CA", "PIK3R1", "PDGFRA"], "age": ["AGE"]}
MIN_MUT = 15
TOL = 0.01


def kshap_dirs(m, Xtr: pd.DataFrame, Xex: pd.DataFrame, seed: int) -> dict:
    import shap
    np.random.seed(seed)
    cols = list(Xex.columns)
    f = lambda Z: predict_score(m, pd.DataFrame(Z, columns=cols))  # noqa: E731
    bg = shap.kmeans(Xtr.fillna(0).values, 30)
    with contextlib.redirect_stderr(io.StringIO()):
        sv = np.asarray(shap.KernelExplainer(f, bg).shap_values(Xex.fillna(0).values, nsamples=500, silent=True))
    out = {}
    for j, c in enumerate(cols):
        if c in GENES:
            mk = Xex[c].fillna(0).values > 0.5
            out[f"shap_{c}"] = float(sv[mk, j].mean() - sv[~mk, j].mean()) if mk.any() and (~mk).any() else np.nan
    return out


def toggle_dirs(m, X: pd.DataFrame, idh_wt: np.ndarray) -> dict:
    out = {}
    for g in GENES:
        if g not in X or X[g].isna().all():
            continue
        a1, a0 = X.copy(), X.copy()
        a1[g], a0[g] = 1, 0
        d = predict_score(m, a1) - predict_score(m, a0)
        out[f"tog_{g}"] = float(d.mean())
        if g not in ("IDH1", "IDH2"):
            out[f"togwt_{g}"] = float(d[idh_wt].mean()) if idh_wt.any() else np.nan
            out[f"togmut_{g}"] = float(d[~idh_wt].mean()) if (~idh_wt).any() else np.nan
    return out


def group_perm(m, X: pd.DataFrame, y, seed: int, reps: int = 20) -> dict:
    rs = np.random.RandomState(seed)
    base = roc_auc_score(y, predict_score(m, X))
    other = [g for g in GENES if not any(g in v for v in GROUPS.values())]
    out = {}
    for name, cols in list(GROUPS.items()) + [("other genes", other)]:
        cols = [c for c in cols if c in X]
        drops = []
        for _ in range(reps):
            Xp = X.copy()
            idx = rs.permutation(len(X))
            Xp[cols] = X[cols].values[idx]          # joint permutation keeps within-group correlation
            drops.append(base - roc_auc_score(y, predict_score(m, Xp)))
        out[f"grp_{name}"] = float(np.mean(drops))
    return out


def one(cohort: str, df: pd.DataFrame, split_seed: int, fam: str, model_seed: int, kind: str) -> dict:
    warnings.simplefilter("ignore")
    feats = config.SHARED_FEATURES
    tr, te = train_test_split(df, test_size=0.25, stratify=df.y_hist, random_state=split_seed)
    m = registry()[fam].build(model_seed, feats).fit(tr[feats], tr.y_hist)
    auc = roc_auc_score(te.y_hist, predict_score(m, te[feats]))
    ex = te.sample(min(168, len(te)), random_state=split_seed)
    row = dict(cohort=cohort, split_seed=split_seed, model=fam, model_seed=model_seed, kind=kind, auc=auc)
    row.update(kshap_dirs(m, tr[feats], ex[feats], seed=model_seed))
    row.update(toggle_dirs(m, te[feats], (te.idh_cns5 == "wildtype").values))
    row.update(group_perm(m, te[feats], te.y_hist.values, seed=model_seed))
    return row


def unstable_share(v: pd.Series, t: float) -> bool:
    s = (v.dropna() > 0).mean()
    return bool(t < s < 1 - t)


def summarise(R: pd.DataFrame, mut: dict) -> pd.DataFrame:
    rows = []
    for (cohort,), g in R.groupby(["cohort"]):
        best = g[g.kind == "between"].groupby("split_seed").auc.transform("max")
        bet = g[g.kind == "between"][(best - g[g.kind == "between"].auc) <= TOL]
        near_fams = set(bet.model)
        wit = g[g.model.isin(near_fams)]
        for g_ in GENES:
            if mut.get((cohort, g_), 0) < MIN_MUT:
                continue
            for meas in ("shap", "tog", "togwt", "togmut"):
                col = f"{meas}_{g_}"
                if col not in g:
                    continue
                r = dict(cohort=cohort, gene=g_, n_mutated=mut[(cohort, g_)], measure=meas, n_between=int(bet[col].notna().sum()),
                         share_pos_between=float((bet[col].dropna() > 0).mean()) if bet[col].notna().any() else np.nan)
                # within-model null: per (split, family) the share of runs (4 model seeds) that disagree with their own majority sign
                dis = []
                for _, w in wit.groupby(["split_seed", "model"]):
                    v = w[col].dropna()
                    if len(v) >= 2:
                        sp = (v > 0).mean()
                        dis.append(min(sp, 1 - sp))
                r["within_model_flip_rate"] = float(np.mean(dis)) if dis else np.nan
                for t in (0.10, 0.20, 0.30):
                    r[f"unstable_between_{int(t*100)}"] = unstable_share(bet[col], t) if bet[col].notna().sum() >= 2 else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--splits", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    tasks = []
    for cohort in config.COHORTS:
        df = A[A.cohort == cohort].reset_index(drop=True)
        for s in range(a.splits):
            for fam in FAMILIES:
                tasks.append((cohort, df, s, fam, s, "between"))
                for k in (1, 2, 3):
                    tasks.append((cohort, df, s, fam, 100 * k + s, "within"))
    rows = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(*t) for t in tasks)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "attr_runs.csv", index=False)
    mut = {(c, g): int((A[A.cohort == c][g] == 1).sum()) for c in config.COHORTS for g in GENES}
    S = summarise(R, mut)
    S.to_csv(OUT / "attr_sign_summary.csv", index=False)
    grp = R[R.kind == "between"].groupby(["cohort", "model"])[[c for c in R if c.startswith("grp_")]].mean().reset_index()
    grp.to_csv(OUT / "attr_groups.csv", index=False)
    pd.set_option("display.width", 220)
    print(S[S.measure.isin(["shap", "tog"])].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
