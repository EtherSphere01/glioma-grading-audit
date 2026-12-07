"""Revision analysis (second review, comment 10): is gene-direction instability due to the model family or to the training split?

The saved attribution runs (tools/r1_attribution.py -> results/full/R1/attr_runs.csv) form a fully crossed design per cohort:
5 stratified 75/25 splits x 6 model families x 4 model/SHAP seeds. The earlier contrast compared different families on different splits
with refits of one family on one split, so split variation was not separated. Here, per gene and measure:
  - the sign indicator (+1 = mutation raises P(GBM), -1 = lowers it) is decomposed by a balanced two-way random-effects ANOVA into
    split, family, split x family and seed (residual) variance components;
  - three direct disagreement rates are reported: same family across splits, near-equal families on the same split, same family and
    split across seeds (the earlier null).
Near-equal families are now defined on cross-validated AUC (mean of the 25 outer folds, within 0.01 of the best family), not on one split.
Genes with >= 15 mutated patients in the cohort; IDH1/IDH2 excluded from the 'non-IDH' denominator.
Output: results/full/R1/attr_decomposition.csv, attr_decomposition_summary.json
Usage: python tools/r1_attr_decompose.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "full" / "R1"
FAMILIES = ["LR", "HistGB", "RF", "GB", "ExtraTrees", "RS_stacking_GB_LR"]
MIN_MUT, TOL = 15, 0.01


def anova_components(Y: np.ndarray) -> dict:
    """Y: splits x families x reps. Balanced two-way random-effects ANOVA (method of moments, negative estimates set to 0)."""
    a, b, n = Y.shape
    gm = Y.mean()
    mA, mB, mAB = Y.mean(axis=(1, 2)), Y.mean(axis=(0, 2)), Y.mean(axis=2)
    ssA = b * n * ((mA - gm) ** 2).sum()
    ssB = a * n * ((mB - gm) ** 2).sum()
    ssAB = n * ((mAB - mA[:, None] - mB[None, :] + gm) ** 2).sum()
    ssE = ((Y - mAB[:, :, None]) ** 2).sum()
    msA, msB = ssA / (a - 1), ssB / (b - 1)
    msAB, msE = ssAB / ((a - 1) * (b - 1)), ssE / (a * b * (n - 1))
    v = dict(seed=msE, split_x_family=max(0.0, (msAB - msE) / n), split=max(0.0, (msA - msAB) / (b * n)), family=max(0.0, (msB - msAB) / (a * n)))
    tot = sum(v.values())
    return {f"share_{k}": (x / tot if tot > 0 else np.nan) for k, x in v.items()} | {"total_var": tot}


def minority(v: np.ndarray) -> float:
    s = (v > 0).mean()
    return float(min(s, 1 - s))


def main() -> int:
    R = pd.read_csv(OUT / "attr_runs.csv")
    A = pd.read_csv(ROOT / "data" / "processed" / "full" / "adjudication.csv")
    cv = pd.read_csv(OUT / "fold_auc_brier.csv")
    cv = cv[cv.model.isin(FAMILIES)].groupby(["cohort", "model"]).auc.mean()
    genes = [c[5:] for c in R if c.startswith("shap_")]
    rows, near = [], {}
    for cohort, g in R.groupby("cohort"):
        c = cv.loc[cohort]
        ne = sorted(c[c >= c.max() - TOL].index)
        near[cohort] = {"families": ne, "cv_auc": c.round(4).to_dict()}
        g = g.copy()
        g["rep"] = g.groupby(["split_seed", "model"]).cumcount()
        splits = sorted(g.split_seed.unique())
        for gene in genes:
            n_mut = int((A[A.cohort == cohort][gene] == 1).sum())
            if n_mut < MIN_MUT:
                continue
            for meas in ("shap", "tog"):
                col = f"{meas}_{gene}"
                piv = g.pivot_table(index=["split_seed", "model", "rep"], values=col).reset_index()
                Y = np.full((len(splits), len(FAMILIES), 4), np.nan)
                for r in piv.itertuples():
                    Y[splits.index(r.split_seed), FAMILIES.index(r.model), r.rep] = np.sign(getattr(r, col))
                if np.isnan(Y).any():
                    continue
                comp = anova_components(Y)
                fi = [FAMILIES.index(f) for f in ne]
                across_splits = np.mean([minority(Y[:, f, 0]) for f in range(len(FAMILIES))])          # same family, seed rank 0
                across_fam_ne = np.mean([minority(Y[s, fi, 0]) for s in range(len(splits))]) if len(fi) > 1 else np.nan
                across_seeds = np.mean([minority(Y[s, f, :]) for s in range(len(splits)) for f in range(len(FAMILIES))])
                pooled_ne = Y[:, fi, :].ravel()
                rows.append(dict(cohort=cohort, gene=gene, n_mutated=n_mut, measure=meas, **comp,
                                 disagree_same_family_across_splits=across_splits, disagree_nearequal_families_same_split=across_fam_ne,
                                 disagree_same_model_across_seeds=across_seeds, share_pos_nearequal_cv=float((pooled_ne > 0).mean()),
                                 unstable20_nearequal_cv=bool(0.2 < (pooled_ne > 0).mean() < 0.8)))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "attr_decomposition.csv", index=False)
    summ = {"near_equal_on_cv": near}
    for (cohort, meas), d in D.groupby(["cohort", "measure"]):
        non = d[~d.gene.isin(["IDH1", "IDH2"])]
        u = d[d.unstable20_nearequal_cv]
        summ[f"{cohort}_{meas}"] = dict(
            n_genes=int(len(d)), n_non_idh=int(len(non)), n_unstable20_nearequal_cv=int(d.unstable20_nearequal_cv.sum()),
            unstable_genes=u.gene.tolist(),
            mean_shares_unstable_genes={k: float(u[f"share_{k}"].mean()) for k in ("split", "family", "split_x_family", "seed")} if len(u) else None,
            n_unstable_family_dominant=int((u.share_family > u.share_split).sum()),
            n_unstable_split_dominant=int((u.share_split >= u.share_family).sum()),
            mean_disagree_across_splits=float(non.disagree_same_family_across_splits.mean()),
            mean_disagree_families_same_split=float(non.disagree_nearequal_families_same_split.mean()),
            mean_disagree_seeds=float(non.disagree_same_model_across_seeds.mean()))
    (OUT / "attr_decomposition_summary.json").write_text(json.dumps(summ, indent=1, default=float) + "\n")
    pd.set_option("display.width", 250)
    show = D[D.measure == "shap"][["cohort", "gene", "n_mutated", "share_split", "share_family", "share_split_x_family", "share_seed",
                                   "disagree_same_family_across_splits", "disagree_nearequal_families_same_split", "disagree_same_model_across_seeds",
                                   "unstable20_nearequal_cv"]]
    print(show.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "near_equal_on_cv"}, indent=1, default=float))
    print(json.dumps(near, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
