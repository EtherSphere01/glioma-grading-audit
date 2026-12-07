"""
Independent re-implementation of LR(age+IDH), P1 (stacking), P5 (LightGBM), and P7 (XGBoost)
on the UCI Glioma Grading Clinical and Mutation Features dataset (ID 759).
"""

import io
import os
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/759/"
    "glioma+grading+clinical+and+mutation+features+dataset.zip"
)

GENES = [
    "IDH1", "TP53", "ATRX", "PTEN", "EGFR", "CIC", "MUC16", "PIK3CA",
    "NF1", "PIK3R1", "FUBP1", "RB1", "NOTCH1", "BCOR", "CSMD3",
    "SMARCA4", "GRIN2A", "IDH2", "FAT4", "PDGFRA",
]
ALL_22 = ["AGE", "SEX_M"] + GENES
P7_8 = ["IDH1", "AGE", "PIK3CA", "ATRX", "PTEN", "CIC", "EGFR", "TP53"]


def parse_age(val):
    s = str(val).strip()
    m = re.match(r"(\d+)\s+years?(?:\s+(\d+)\s+days?)?", s)
    if not m:
        raise ValueError(f"Unexpected age format: {s}")
    yrs = int(m.group(1))
    days = int(m.group(2)) if m.group(2) else 0
    return yrs + days / 365.25


def load_uci_data(cache_dir):
    csv_path = os.path.join(cache_dir, "TCGA_GBM_LGG_Mutations_all.csv")
    if not os.path.exists(csv_path):
        print("Downloading UCI dataset 759...")
        req = urllib.request.urlopen(UCI_ZIP_URL, timeout=60)
        with zipfile.ZipFile(io.BytesIO(req.read())) as zf:
            for name in zf.namelist():
                if name.endswith("TCGA_GBM_LGG_Mutations_all.csv"):
                    with open(csv_path, "wb") as out:
                        out.write(zf.read(name))
                    break

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    # Remove any row where any cell is '--', '-', or 'not reported'
    bad_vals = {"--", "-", "not reported", "Not Reported"}
    mask_bad = df.apply(lambda col: col.astype(str).str.strip().isin(bad_vals)).any(axis=1)
    df = df.loc[~mask_bad].copy().reset_index(drop=True)
    assert len(df) == 839, f"Expected 839 rows, got {len(df)}"

    df["y"] = (df["Grade"].str.strip() == "GBM").astype(int)
    assert df["y"].sum() == 352 and (df["y"] == 0).sum() == 487

    df["AGE"] = df["Age_at_diagnosis"].apply(parse_age)
    df["SEX_M"] = (df["Gender"].str.strip() == "Male").astype(int)
    for g in GENES:
        df[g] = (df[g].str.strip() == "MUTATED").astype(int)

    return df.set_index("Case_ID")


def build_grid(pipeline_name, seed):
    cv_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    if pipeline_name == "LR_age_IDH":
        est = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
        grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    elif pipeline_name == "P1_stacking_GB_LR":
        gb = GradientBoostingClassifier(max_depth=3, random_state=seed)
        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=10, solver="liblinear", random_state=seed)),
        ])
        est = StackingClassifier(
            estimators=[("gb", gb), ("lr", lr_pipe)],
            final_estimator=LogisticRegression(max_iter=1000, random_state=seed),
            cv=5,
            stack_method="predict_proba",
        )
        grid = {
            "gb__learning_rate": [0.01, 0.1],
            "gb__n_estimators": [100, 200],
            "final_estimator__C": [0.1, 1, 10],
        }
    elif pipeline_name == "P5_LightGBM":
        est = LGBMClassifier(
            n_estimators=450,
            subsample=0.46,
            subsample_freq=1,
            colsample_bytree=0.26,
            random_state=seed,
            verbose=-1,
        )
        grid = {
            "max_depth": [2, 3, 5],
            "learning_rate": [0.03, 0.1],
        }
    elif pipeline_name == "P7_XGBoost":
        est = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=seed)),
        ])
        grid = {
            "clf__max_depth": [2, 3, 5],
            "clf__learning_rate": [0.03, 0.1],
        }
    else:
        raise ValueError(f"Unknown pipeline: {pipeline_name}")

    return GridSearchCV(est, grid, scoring="roc_auc", cv=cv_inner, refit=True, n_jobs=-1)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    df = load_uci_data(here)
    folds = pd.read_csv(os.path.join(here, "tcga_frozen_fold_assignment.csv"))
    tmpl = pd.read_csv(os.path.join(here, "independent_results_TEMPLATE.csv"))

    feat_map = {
        "LR_age_IDH": ["AGE", "IDH1", "IDH2"],
        "P1_stacking_GB_LR": ALL_22,
        "P5_LightGBM": ALL_22,
        "P7_XGBoost": P7_8,
    }

    rows = []
    for _, row in tmpl.iterrows():
        pname = row["pipeline"]
        r = int(row["repeat"])
        k = int(row["fold"])
        seed = 1000 * r + k

        rep_df = folds[folds["repeat"] == r]
        test_ids = rep_df.loc[rep_df["test_fold"] == k, "patient_id"].tolist()
        train_ids = rep_df.loc[rep_df["test_fold"] != k, "patient_id"].tolist()
        assert set(train_ids).isdisjoint(set(test_ids))

        cols = feat_map[pname]
        X_train, y_train = df.loc[train_ids, cols], df.loc[train_ids, "y"].values
        X_test, y_test = df.loc[test_ids, cols], df.loc[test_ids, "y"].values

        gs = build_grid(pname, seed)
        gs.fit(X_train, y_train)

        prob = gs.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        auc = roc_auc_score(y_test, prob)
        acc = accuracy_score(y_test, pred)

        rows.append({
            "pipeline": pname,
            "repeat": r,
            "fold": k,
            "auc": round(float(auc), 6),
            "accuracy": round(float(acc), 6),
            "n_test": len(test_ids),
            "notes": f"best={gs.best_params_}",
        })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(here, "independent_results_SA.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df)} rows)")
    print(out_df.groupby("pipeline")[["auc", "accuracy"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
