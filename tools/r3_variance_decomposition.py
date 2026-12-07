"""Post hoc analysis (pre-submission review): how much of the spread of published accuracies is model, and how much is evaluation?

For every re-implemented pipeline with a headline claim, the published value is split exactly into two parts:

    reported = standardised estimate (what the model reaches under one protocol: mean of 25 TCGA outer folds)
             + gap (everything else: the evaluation protocol, the chance of a single split, selective reporting and any
                    re-implementation shortfall).

Then Var(reported) = Var(standardised) + Var(gap) + 2 Cov(standardised, gap). The share of Var(reported) carried by each part is
reported, with a percentile bootstrap over claims (10,000 resamples). The bootstrap ratio share_gap = Var(gap) / (Var(std) + Var(gap))
avoids the covariance term, which is unstable with 8-10 claims. Sensitivity: without P1 (not reproducible) and S016 (the lowest
claim), and for AUC headline claims. Context: the spread of all published headline accuracies on this task against the spread of
the 37 models' standardised AUCs under one protocol.

Inputs: results/full/R1/gap_headline.csv, gap_all_studies.csv, fold_auc_brier.csv
Output: results/full/R3/variance_decomposition.csv, variance_decomposition.json
Usage: python tools/r3_variance_decomposition.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / "results" / "full" / "R1"
OUT = ROOT / "results" / "full" / "R3"
B = 10_000
SEED = 20261126


def decompose(d: pd.DataFrame, rng: np.random.Generator) -> dict:
    s, g = d.fair_tcga_fold_mean.to_numpy(), d.gap_reported_minus_fair.to_numpy()
    r = s + g
    vr, vs, vg = r.var(ddof=1), s.var(ddof=1), g.var(ddof=1)
    cov = np.cov(s, g, ddof=1)[0, 1]
    boot = []
    n = len(d)
    for _ in range(B):
        i = rng.integers(0, n, n)
        bs, bg = s[i].var(ddof=1), g[i].var(ddof=1)
        if bs + bg > 0:
            boot.append(bg / (bs + bg))
    boot = np.array(boot)
    return dict(n=n, sd_reported=float(np.sqrt(vr)), sd_standardised=float(np.sqrt(vs)), sd_gap=float(np.sqrt(vg)),
                share_standardised=float(vs / vr), share_gap=float(vg / vr), share_2cov=float(2 * cov / vr),
                share_gap_of_parts=float(vg / (vs + vg)), share_gap_of_parts_ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                range_standardised=[float(s.min()), float(s.max())], range_reported=[float(r.min()), float(r.max())],
                pipelines=d.pipeline.tolist())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    G = pd.read_csv(R1 / "gap_headline.csv")
    h = G[G.headline]
    acc, auc = h[h.metric == "acc"], h[h.metric == "auc"]
    sets = {
        "acc_all": acc,
        "acc_without_P1_S016": acc[~acc.pipeline.isin(["P1_stacking_GB_LR", "A1_S016_VQC"])],
        "acc_without_P1": acc[acc.pipeline != "P1_stacking_GB_LR"],
        "auc_all": auc,
        "auc_without_P1": auc[auc.pipeline != "P1_stacking_GB_LR"],
    }
    res = {k: decompose(v, rng) for k, v in sets.items()}
    # context: all published headline accuracies on the LGG/GBM task vs the 37 models under one protocol
    A = pd.read_csv(R1 / "gap_all_studies.csv")
    pa = A[A.metric == "acc"].reported
    F = pd.read_csv(R1 / "fold_auc_brier.csv")
    m = F[F.cohort == "TCGA"].groupby("model").auc.mean()
    pipes = m[m.index.str.match(r"^(P\d|A1_)")]
    res["context"] = dict(n_published_acc=int(len(pa)), sd_published_acc=float(pa.std(ddof=1)),
                          range_published_acc=[float(pa.min()), float(pa.max())],
                          sd_auc_37_models_tcga=float(m.std(ddof=1)), sd_auc_12_pipelines_tcga=float(pipes.std(ddof=1)),
                          range_auc_12_pipelines_tcga=[float(pipes.min()), float(pipes.max())])
    rows = [dict(set=k, **{x: (json.dumps(y) if isinstance(y, list) else y) for x, y in v.items()}) for k, v in res.items() if k != "context"]
    pd.DataFrame(rows).to_csv(OUT / "variance_decomposition.csv", index=False)
    (OUT / "variance_decomposition.json").write_text(json.dumps(dict(bootstrap=B, seed=SEED, **res), indent=2))
    for k, v in res.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items() if x != "pipelines"})
    # LaTeX macros for the manuscript (never type numbers by hand)
    pct = lambda x: f"{100 * x:.0f}"  # noqa: E731
    mac = {}
    for key, tag in (("acc_all", "Acc"), ("acc_without_P1_S016", "AccNoOut"), ("auc_all", "Auc"), ("auc_without_P1", "AucNoPone")):
        v = res[key]
        mac[f"vd{tag}N"] = str(v["n"])
        mac[f"vd{tag}SdRep"] = f"{v['sd_reported']:.3f}"
        mac[f"vd{tag}SdStd"] = f"{v['sd_standardised']:.3f}"
        mac[f"vd{tag}SdGap"] = f"{v['sd_gap']:.3f}"
        mac[f"vd{tag}ShareGap"] = pct(v["share_gap_of_parts"])
        mac[f"vd{tag}ShareStd"] = pct(1 - v["share_gap_of_parts"])
        mac[f"vd{tag}ShareGapLo"] = pct(v["share_gap_of_parts_ci95"][0])
        mac[f"vd{tag}ShareGapHi"] = pct(v["share_gap_of_parts_ci95"][1])
    c = res["context"]
    mac["vdPubN"] = str(c["n_published_acc"])
    mac["vdPubSd"] = f"{c['sd_published_acc']:.3f}"
    mac["vdPipeAucSd"] = f"{c['sd_auc_12_pipelines_tcga']:.3f}"
    mac["vdModelsAucSd"] = f"{c['sd_auc_37_models_tcga']:.3f}"
    tex = "% written by tools/r3_variance_decomposition.py from results/full/R3/variance_decomposition.json; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items())
    (ROOT / "paper_build" / "manuscript" / "numbers_r3.tex").write_text(tex)
    print("wrote numbers_r3.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
