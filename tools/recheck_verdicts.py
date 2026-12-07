"""Independent recheck of the H1-H6 numbers from the raw saved results.

Independence: this script does not import the `gaudit` package. AUC, bootstrap, Nadeau-Bengio interval, Harrell C and the sign
rule are re-implemented here from their textbook definitions and the wording in plan_build/05_PAPER_PLAN.md / PREREGISTRATION.md.
Inputs are the raw per-fold units (S4 `units/*/*.json`), raw per-split accuracies (S5), raw transport predictions (S3), raw
explanation runs (S5) and the processed patient table (S1). Nothing is read from the S6 report tables.

Output: results/full/RECHECK/recheck.json and recheck.md (each number next to the value stated in docs/RESULTS_VERDICT.md).
Usage: python tools/recheck_verdicts.py [--boot 2000]"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as t_dist

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
PROC = ROOT / "data" / "processed" / "full"
OUT = FULL / "RECHECK"
REF = "LR_age_IDH"
MARGIN = 0.02
PUBLISHED = ["P1_stacking_GB_LR", "P2_GAM", "P3_RFE_SMOTE_voting", "P4_LASSO_XGBoost", "P5_LightGBM", "P6_oversampling_ensemble",
             "P7_XGBoost", "P8_voting_FS_ensemble"]


# ---------------- independent primitives ----------------
def auc(y, p) -> float:
    """Mann-Whitney AUC with mid-ranks for ties."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    n1, n0 = y.sum(), len(y) - y.sum()
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def harrell_c(t, e, risk) -> float:
    """Comparable pairs: i had the event and t_i < t_j. Concordant if risk_i > risk_j; risk ties count 1/2."""
    t, e, r = (np.asarray(v, float) for v in (t, e, risk))
    ev = np.where(e == 1)[0]
    comp = t[ev][:, None] < t[None, :]
    conc = (r[ev][:, None] > r[None, :]) + 0.5 * (r[ev][:, None] == r[None, :])
    return float((conc * comp).sum() / comp.sum())


def nb_interval(d: np.ndarray, n_test: float, n_train: float, level=0.90):
    """Nadeau-Bengio corrected resampled t interval for the mean of J fold differences."""
    J = len(d)
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    q = t_dist.ppf(0.5 + level / 2, J - 1)
    return float(d.mean() - q * se), float(d.mean() + q * se)


# ---------------- loading raw units ----------------
def load_units() -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(FULL / "S4" / "*" / "units" / "*" / "*.json")):
        if ".prev" in f:
            continue
        d = json.loads(Path(f).read_text())
        if not d.get("valid"):
            continue
        rows.append(dict(nb=Path(f).parts[-4], cohort=Path(f).parts[-2], model=d["model"], repeat=d["repeat"], fold=d["fold"],
                         grid_sig=d.get("grid_sig"), pid=d["patient_id"], y=d["y"], p=d["p"]))
    return pd.DataFrame(rows)


def check_units(u: pd.DataFrame, adj: pd.DataFrame) -> dict:
    """Integrity: one unit per (cohort, model, repeat, fold); one grid signature per (cohort, model); 25 units; labels equal S1."""
    issues = []
    dup = u.groupby(["cohort", "model", "repeat", "fold"]).size()
    if (dup > 1).any():
        issues.append(f"duplicate units: {dup[dup > 1].index.tolist()[:5]}")
    sigs = u.groupby(["cohort", "model"]).grid_sig.nunique()
    if (sigs > 1).any():
        issues.append(f"mixed grid signatures: {sigs[sigs > 1].index.tolist()}")
    n = u.groupby(["cohort", "model"]).size()
    if (n != 25).any():
        issues.append(f"not 25 units: {n[n != 25].to_dict()}")
    lab = {(c, str(p)): int(y) for c, p, y in adj[["cohort", "patient_id", "y_hist"]].itertuples(index=False)}
    bad = sum(int(lab.get((r.cohort, str(pid)), -1) != int(yy)) for r in u.itertuples() for pid, yy in zip(r.pid, r.y))
    if bad:
        issues.append(f"{bad} unit labels differ from the S1 table")
    for (c, m, rep), g in u.groupby(["cohort", "model", "repeat"]):
        ids = [i for l in g.pid for i in l]
        if len(ids) != len(set(ids)):
            issues.append(f"{c} {m} repeat {rep}: a patient is tested twice")
            break
    return dict(n_units=len(u), n_models=int(u.groupby(["cohort", "model"]).ngroups), issues=issues or ["none"])


# ---------------- H2 ----------------
def h2(u: pd.DataFrame, n_boot: int, seed: int = 2026, models: list[str] | None = None) -> pd.DataFrame:
    rs = np.random.RandomState(seed)
    out = []
    for cohort, gc in u.groupby("cohort"):
        if REF not in set(gc.model):
            continue
        r0 = gc[gc.repeat == 0]
        pooled = {m: pd.DataFrame(dict(pid=[i for l in g.pid for i in l], y=[i for l in g.y for i in l], p=[i for l in g.p for i in l])).set_index("pid")
                  for m, g in r0.groupby("model")}
        ref = pooled[REF]
        idx = [rs.randint(0, len(ref), len(ref)) for _ in range(n_boot)]
        fold_auc = {m: {(r.repeat, r.fold): auc(r.y, r.p) for r in g.itertuples()} for m, g in gc.groupby("model")}
        n_test = gc[gc.model == REF].pid.map(len).mean()
        n_all = len(ref)
        for m in (models or PUBLISHED):
            if m not in pooled:
                continue
            x = pooled[m].loc[ref.index]
            y, pm, pr = ref.y.values, x.p.values, ref.p.values
            delta = auc(y, pm) - auc(y, pr)
            bs = np.array([auc(y[i], pm[i]) - auc(y[i], pr[i]) for i in idx if 0 < y[i].sum() < len(i)])
            lo, hi = np.percentile(bs, [5, 95])
            keys = sorted(fold_auc[REF])
            d = np.array([fold_auc[m][k] - fold_auc[REF][k] for k in keys])
            flo, fhi = nb_interval(d, n_test, n_all - n_test)
            out.append(dict(cohort=cohort, model=m, auc=auc(y, pm), delta_pooled=delta, ci90_lo=lo, ci90_hi=hi,
                            equivalent=bool(lo > -MARGIN and hi < MARGIN), delta_fold_mean=float(d.mean()), fold_ci90_lo=flo, fold_ci90_hi=fhi,
                            fold_equivalent=bool(flo > -MARGIN and fhi < MARGIN), folds_better=int((d > 0).sum())))
    return pd.DataFrame(out)


A1 = ["A1_S045_weighted_FS_SVM", "A1_S080_LR", "A1_S002_gated_fusion", "A1_S016_VQC"]


def ablation(u: pd.DataFrame) -> pd.DataFrame:
    """Component ablation recomputed from raw units: AUC(variant) - AUC(full pipeline) per TCGA fold; NB 90 % interval."""
    t = u[u.cohort == "TCGA"]
    fa = {(r.model, r.repeat, r.fold): auc(r.y, r.p) for r in t.itertuples()}
    ntest = {(r.model, r.repeat, r.fold): len(r.y) for r in t.itertuples()}
    out = []
    for v in sorted({m for m in t.model if "__" in m}):
        base, comp = v.split("__", 1)
        keys = sorted({(r, f) for (m, r, f) in fa if m == v} & {(r, f) for (m, r, f) in fa if m == base})
        if not keys:
            continue
        d = np.array([fa[(v, r, f)] - fa[(base, r, f)] for r, f in keys])
        nt = np.mean([ntest[(base, r, f)] for r, f in keys])
        n_all = sum(ntest[(base, keys[0][0], f)] for (r, f) in keys if r == keys[0][0])
        lo, hi = nb_interval(d, nt, n_all - nt)
        out.append(dict(pipeline=base, ablation=comp, n=len(d), delta=float(d.mean()), ci90_lo=lo, ci90_hi=hi, beyond_0_01=bool(abs(d.mean()) > 0.01)))
    return pd.DataFrame(out)


# ---------------- H1 ----------------
def h1() -> pd.DataFrame:
    d = pd.read_csv(FULL / "S5" / "split_lottery_accs.csv")
    rows = []
    for p, g in d.groupby("pipeline"):
        rep = float(g.reported.iloc[0])
        a = g.acc.to_numpy()
        rows.append(dict(pipeline=p, n_splits=len(a), reported=rep, percentile=float((a < rep).mean() * 100),
                         at_or_above=int((a >= rep - 1e-9).sum()), mean_acc=float(a.mean()), passes=bool((a < rep).mean() > 0.95)))
    rec = json.loads((FULL / "S2" / "rs_reconstruction.json").read_text())["reconstructed"]
    rows.append(dict(pipeline="P1 on its documented split (S2)", n_splits=1, reported=0.9405,
                     mean_acc=(rec["tn"] + rec["tp"]) / rec["n"], at_or_above=int((rec["tn"] + rec["tp"]) / rec["n"] >= 0.9405)))
    return pd.DataFrame(rows)


# ---------------- H3 (raw table only; the sensitivity analysis is tools/h3_sensitivity.py) ----------------
def h3() -> pd.DataFrame:
    d = pd.read_csv(FULL / "S5" / "leakage_optimism_LEAKY_BY_DESIGN.csv")
    d["delta_auc_recomputed"] = d.auc_leaky - d.auc_safe
    return d[["practice", "auc_safe", "auc_leaky", "delta_auc_recomputed"]]


# ---------------- H4 ----------------
def h4(adj: pd.DataFrame) -> dict:
    out = {}
    for c, g in adj.groupby("cohort"):
        for axis in ("type_axis", "grade_axis"):
            res = g[~g[axis].isin(["unresolved", "excluded"])]
            k = int(res[axis].str.startswith("discordant").sum())
            out[f"{c}_{axis}"] = dict(discordant=k, resolved=len(res), share=k / len(res))
        s = g[g.OS_T.notna() & (g.OS_T > 0) & g.OS_E.notna() & (g.idh_cns5 == "wildtype")]
        out[f"{c}_IDHwt_C_label"] = dict(n=len(s), events=int(s.OS_E.sum()), C=harrell_c(s.OS_T, s.OS_E, s.y_hist), C_age=harrell_c(s.OS_T, s.OS_E, s.AGE))
    return out


# ---------------- H5 ----------------
def h5() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(FULL / "S5" / "xai_runs_*.csv"))):
        x = pd.read_csv(f)
        x = x[(x.method == "kernel_shap") & (x.subset == "all") & x.near_equal]
        dirs = [c for c in x if c.startswith("dir_") and c[4:] not in ("IDH1", "IDH2")]
        per_type = x.groupby("model")[dirs].mean()
        unstable_runs = [c[4:] for c in dirs if x[c].notna().any() and 0.2 <= (x[c].dropna() > 0).mean() <= 0.8]
        unstable_types = [c[4:] for c in dirs if per_type[c].notna().sum() >= 2 and 0 < (per_type[c].dropna() > 0).mean() < 1]
        rows.append(dict(cohort=x.cohort.iloc[0], near_equal_runs=len(x), model_types=", ".join(sorted(x.model.unique())),
                         n_model_types=x.model.nunique(), unstable_by_runs=", ".join(unstable_runs), n_by_runs=len(unstable_runs),
                         unstable_by_model_type=", ".join(unstable_types), n_by_model_type=len(unstable_types)))
    return pd.DataFrame(rows)


# ---------------- H6 ----------------
def h6() -> pd.DataFrame:
    t = pd.read_csv(FULL / "S3" / "transport_predictions.csv")
    a = {k: auc(g.y, g.p) for k, g in t.groupby(["model", "source", "target"])}
    rows = [dict(source=s, target=tg, auc_all_genes=a[("LR", s, tg)], auc_age_idh=a[(REF, s, tg)], delta=a[("LR", s, tg)] - a[(REF, s, tg)])
            for (_, s, tg) in a if (REF, s, tg) in a and ("LR", s, tg) in a and _ == "LR"]
    d = pd.DataFrame(rows)
    d["below_0.02"] = d.delta < MARGIN
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    adj = pd.read_csv(PROC / "adjudication.csv")
    u = load_units()
    res = dict(integrity=check_units(u, adj), H1=h1(), H2=h2(u, a.boot), H3=h3(), H4=h4(adj), H5=h5(), H6=h6(),
               A1_vs_ref=h2(u, a.boot, models=A1), ABLATION=ablation(u))
    md = ["# Independent recheck of H1-H6 (tools/recheck_verdicts.py; no gaudit code used)", ""]
    for k, v in res.items():
        md += [f"## {k}", "", "```\n" + v.round(4).to_string(index=False) + "\n```" if isinstance(v, pd.DataFrame) else "```\n" + json.dumps(v, indent=1, default=float) + "\n```", ""]
    (OUT / "recheck.md").write_text("\n".join(md))
    (OUT / "recheck.json").write_text(json.dumps({k: (v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v) for k, v in res.items()}, indent=1, default=float))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
