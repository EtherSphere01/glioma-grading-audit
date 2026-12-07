"""EXPLORATORY (post hoc, not preregistered; added after the S6 results): why do genes add more beyond age + IDH in MSK?

For each cohort: cross-validated AUC of LR(age + IDH) vs LR(age + IDH + all genes), the gain of each single gene added to age + IDH,
and how well age separates the historical GBM / LGG label within IDH-wildtype patients. Light CPU (logistic regression only).
Output: results/full/EXPLORATORY/cohort_gap.csv and cohort_gap_genes.csv. Usage: python tools/explore_cohort_gap.py"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gaudit import config

BASE = ["AGE", "IDH1", "IDH2"]
REPS = 5
MIN_CARRIERS = 5


def cv_auc(df: pd.DataFrame, cols: list[str]) -> float:
    X, y = df[cols].fillna(0).values, df.y_hist.values
    aucs = []
    for r in range(REPS):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000))
        p = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r), method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, p))
    return float(np.mean(aucs))


def main():
    warnings.simplefilter("ignore")
    adj = pd.read_csv(config.PROCESSED / "full" / "adjudication.csv")
    genes = [g for g in config.SHARED_FEATURES if g not in BASE + ["SEX_M"]]
    rows, gene_rows = [], []
    for c in config.COHORTS:
        df = adj[adj.cohort == c].reset_index(drop=True)
        base, full = cv_auc(df, BASE), cv_auc(df, BASE + genes)
        wt = df[(df.IDH1.fillna(0) + df.IDH2.fillna(0)) == 0]
        mut = df[(df.IDH1.fillna(0) + df.IDH2.fillna(0)) > 0]
        rows.append(dict(cohort=c, n=len(df), gbm_share=df.y_hist.mean(), auc_age_idh=base, auc_all=full, gain_all=full - base,
                         n_idh_wt=len(wt), gbm_share_idh_wt=wt.y_hist.mean(), age_auc_within_idh_wt=roc_auc_score(wt.y_hist, wt.AGE),
                         gbm_share_idh_mut=mut.y_hist.mean()))
        for g in genes:
            if df[g].notna().any() and df[g].fillna(0).sum() >= MIN_CARRIERS:
                gene_rows.append(dict(cohort=c, gene=g, carriers=int(df[g].fillna(0).sum()), gain_over_age_idh=cv_auc(df, BASE + [g]) - base))
    out = config.RESULTS / "full" / "EXPLORATORY"
    out.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(rows)
    gdf = pd.DataFrame(gene_rows).sort_values(["cohort", "gain_over_age_idh"], ascending=[True, False])
    s.to_csv(out / "cohort_gap.csv", index=False)
    gdf.to_csv(out / "cohort_gap_genes.csv", index=False)
    print("EXPLORATORY (post hoc)")
    print(s.round(3).to_string(index=False))
    print(gdf.groupby("cohort").head(3).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
