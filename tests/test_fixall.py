"""Tests for the deep-audit fixes: pipeline grids, disabled models, metrics for score-only models, figure helpers,
results sync validation, preregistration and names guards, S6 assets on smoke outputs (CPU only, no network)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from gaudit import config
from gaudit.metrics import clf_metrics
from gaudit.models import NO_PROBA, registry
from gaudit.pipelines import PIPELINES, build, grid_for
from gaudit.report import fig_bars, fig_dca, fig_km, fig_reliability, kaplan_meier
from gaudit.metrics import net_benefit

ROOT = config.ROOT


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "tools"))
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("pid", list(PIPELINES))
def test_pipeline_grid_valid_and_within_budget(pid):
    try:
        est, _ = build(pid, 0, config.SHARED_FEATURES)
    except ImportError as e:  # boosting libraries are Kaggle-only locally
        pytest.skip(f"library missing: {e}")
    g = grid_for(pid, est)
    assert g, f"{pid} has no fair-mode grid"
    n = len(ParameterGrid(g))
    assert 1 < n <= 50
    for params in ParameterGrid(g):
        est.set_params(**params)  # raises if a name is invalid


def test_naim_disabled_and_ridge_score_only():
    reg = registry()
    if "NAIM" in reg:
        assert reg["NAIM"].enabled is False and not reg["NAIM"].is_available
    assert "Ridge" in NO_PROBA and "IDH_rule" in NO_PROBA


def test_score_only_metrics_have_no_calibration():
    y = np.array([0, 1] * 20)
    m = clf_metrics(y, np.linspace(-3, 3, 40), proba=False)
    assert np.isnan(m["ece"]) and np.isnan(m["brier"]) and "auc" in m


def test_figure_helpers_write_pdf_and_png(tmp_path):
    rs = np.random.RandomState(0)
    y = rs.randint(0, 2, 200); p = np.clip(y * 0.6 + rs.rand(200) * 0.4, 0, 1)
    out = fig_reliability({"A": (y, p)}, tmp_path / "rel")
    out += fig_dca({"A": net_benefit(y, p)}, tmp_path / "dca")
    t, e = rs.exponential(20, 60), rs.randint(0, 2, 60)
    km_t, km_s = kaplan_meier(t, e)
    assert np.all(np.diff(km_s) <= 1e-12) and km_s[0] <= 1
    out += fig_km({"c": {"a": (t[:30], e[:30]), "b": (t[30:], e[30:])}}, tmp_path / "km")
    out += fig_bars(pd.DataFrame({"x": [0.7, 0.8], "y": ["a", "b"]}), "x", "y", tmp_path / "bars", "AUC", ref=0.5)
    suffixes = {Path(p).suffix for p in out}
    assert {".pdf", ".png"} <= suffixes and all(Path(p).exists() for p in out)


def _fake_stage(d: Path, smoke=False, commit="abc1234"):
    d.mkdir(parents=True)
    (d / "a.csv").write_text("x\n1\n")
    (d / "run_record.json").write_text(json.dumps(dict(commit=commit, time_utc="", args=dict(smoke=smoke), env={})))
    from gaudit.steps.common import hash_outputs
    hash_outputs(d)


def test_sync_validation_promote_and_quarantine(tmp_path):
    sync = _tool("sync_results")
    good, smoke, bad, gone = tmp_path / "g" / "S2", tmp_path / "s" / "S2", tmp_path / "b" / "S2", tmp_path / "d" / "S2"
    _fake_stage(good); _fake_stage(smoke, smoke=True); _fake_stage(bad); _fake_stage(gone, commit="dead000")
    (bad / "a.csv").write_text("tampered\n")
    assert sync.validate(good, set())[0] == []
    assert any("smoke" in e for e in sync.validate(smoke, set())[0])
    assert any("hash mismatch" in e for e in sync.validate(bad, set())[0])
    assert any("discarded" in e for e in sync.validate(gone, {"dead000"})[0])
    assert sync.validate(tmp_path / "missing", set())[0]


def test_prereg_unchanged():
    if not (ROOT / "tools" / "verify_prereg.py").exists():
        pytest.skip("internal preregistration check; not shipped in the public code package")
    m = _tool("verify_prereg")
    stored = {k: v for k, v in json.loads(m.STORE.read_text()).items() if not k.startswith("_")}
    assert stored == m.current(), "frozen plan parts changed: log a deviation, then re-record"


def test_names_guard_clean_and_detects():
    if not (ROOT / "tools" / "names_guard.py").exists():
        pytest.skip("internal project guard; not shipped in the public code package")
    g = _tool("names_guard")
    names = g.banned()
    assert names, "reference entry must be found in the bibliography"
    assert g.find("the reference study reported 94 %", names) == []
    assert g.find("x\n" + next(iter(names)).title() + " et al.", names) == [2]


SMOKE_S6 = ROOT / "results" / "smoke" / "S6" / "assets_index.json"


@pytest.mark.skipif(not SMOKE_S6.exists(), reason="run the smoke chain first")
def test_s6_smoke_assets_complete():
    idx = json.loads(SMOKE_S6.read_text())
    tables = {k.split("_")[0].rstrip("abcd") for k in idx["tables"] if k.startswith("M-T")}
    figs = {k.split("_")[0] for k in idx["figures"] if k.startswith("F")}
    assert {"M-T1", "M-T2", "M-T3", "M-T4", "M-T5", "M-T6", "M-T7"} <= tables
    assert {"F1", "F4", "F7", "F10", "F13", "F16", "F19"} <= figs  # F20 waits for >= 2 pipelines with extracted claims
    assert set(idx["skipped"]) <= {"F20/M-T7d"}


def test_ftt_grid_valid_and_tabpfn_untuned():
    reg = registry()
    ft = reg["FT_Transformer"]
    n = len(ParameterGrid(ft.grid))
    assert 1 < n <= 50
    est = ft.build(0, config.SHARED_FEATURES)  # torch is only imported in fit, so building works on CPU
    for params in ParameterGrid(ft.grid):
        est.set_params(**params)
    assert reg["TabPFNv2"].grid == {}


def test_unit_resume_respects_grid(tmp_path):
    from gaudit.protocol import grid_sig, unit_matches
    g = {"clf__lr": [1e-4, 1e-3]}
    assert not unit_matches({"best_params": {}}, g)              # legacy untuned unit is not reused for a tuned model
    assert unit_matches({"best_params": {"clf__lr": 1e-4}}, g)  # legacy tuned unit is reused
    assert unit_matches({"best_params": {}}, {})
    assert unit_matches({"grid_sig": grid_sig(g), "best_params": {}}, g)
    assert not unit_matches({"grid_sig": grid_sig({"clf__lr": [1e-4]}), "best_params": {"clf__lr": 1e-4}}, g)


def test_qda_grid_has_no_unregularised_setting():
    assert min(registry()["QDA"].grid["clf__reg_param"]) > 0


def test_every_model_is_a_classifier_for_sklearn():
    """Tuning scores AUC via predict_proba, which sklearn only allows for classifiers (mixin must come before BaseEstimator)."""
    from sklearn.base import is_classifier
    for name, spec in registry().items():
        try:
            est = spec.build(0, config.SHARED_FEATURES)
        except ImportError:
            continue
        assert is_classifier(est), name
    for pid in PIPELINES:
        try:
            est, _ = build(pid, 0, config.SHARED_FEATURES)
        except ImportError:
            continue
        assert is_classifier(est), pid


def test_ftt_tuning_path_runs_without_torch():
    """Runs the exact GridSearchCV + roc_auc path used on Kaggle, with FT-Transformer's training replaced by a logistic fit."""
    from sklearn.linear_model import LogisticRegression
    from gaudit import neural
    from gaudit.models import _pipe
    from gaudit.protocol import _tune

    class FakeFTT(neural.FTTransformerClassifier):
        def fit(self, X, y):
            self.classes_ = np.array([0, 1]); self.m_ = LogisticRegression(C=self.lr * 1e4).fit(X, y); return self

        def predict_proba(self, X):
            return self.m_.predict_proba(X)

    rs = np.random.RandomState(0)
    X = pd.DataFrame(rs.rand(120, 3), columns=["AGE", "IDH1", "IDH2"]); y = (X.AGE + rs.rand(120) * 0.5 > 0.7).astype(int).values
    model, best = _tune(_pipe(FakeFTT(), ["AGE", "IDH1", "IDH2"], True), registry()["FT_Transformer"].grid, X, y, 0)
    assert set(best) == {"clf__lr", "clf__weight_decay"} and model.predict_proba(X).shape == (120, 2)


def test_spec_version_blocks_resume_of_old_pipeline_units():
    from gaudit.pipelines import SPEC_VERSION
    from gaudit.protocol import grid_sig, unit_matches
    g = {"clf__max_depth": [2, 3]}
    spec = SPEC_VERSION["P7_XGBoost"]
    assert not unit_matches({"best_params": {"clf__max_depth": 2}}, g, spec)          # legacy unit of the old P7 specification
    assert not unit_matches({"grid_sig": grid_sig(g), "best_params": {}}, g, spec)   # same grid, old specification
    assert unit_matches({"grid_sig": grid_sig(g, spec), "best_params": {}}, g, spec)
    assert "P1_stacking_GB_LR" not in SPEC_VERSION and "P4_LASSO_XGBoost" not in SPEC_VERSION


def test_fulltext_pipelines_follow_documented_steps():
    from gaudit.pipelines import P7_FEATURES, build
    p2, _ = build("P2_GAM", 0, config.SHARED_FEATURES)
    assert "BCOR" not in p2.named_steps["select_cols"].cols
    p7, _ = build("P7_XGBoost", 0, config.SHARED_FEATURES)
    assert list(p7.named_steps["select_cols"].cols) == P7_FEATURES
    p8, _ = build("P8_voting_FS_ensemble", 0, config.SHARED_FEATURES)
    assert [n for n, _ in p8.named_steps["clf"].estimators] == ["svm", "rf", "ada"]
    rs = np.random.RandomState(0)
    X = rs.rand(150, 6); y = (X[:, 0] + 0.3 * rs.rand(150) > 0.6).astype(int)
    from gaudit.pipelines import FourWayVoteSelect, RFEIntersect
    assert RFEIntersect(3, 0).fit(X, y).get_support().sum() >= 1
    assert FourWayVoteSelect(1, 0).fit(X, y).get_support()[0]


@pytest.mark.skipif(not (config.RAW / "cgga" / "cgga_coded.csv").exists(), reason="CGGA files not downloaded (run the S3b stage once)")
def test_cgga_cohort_and_frozen_splits():
    from gaudit import cgga
    from gaudit.splits import load_frozen
    d = cgga.load()
    p = d[d.primary]
    assert (len(d), len(p), int(p.y_hist.sum())) == (195, 129, 54)
    assert set(d.columns) >= set(config.SHARED_FEATURES)
    sp, h, probs = load_frozen(config.CONFIGS / "splits" / "CGGA.json", p.patient_id)
    assert probs == [] and len(sp) == 25


def test_notebook_43_has_builtin_smoke_step_before_full_run():
    nb = json.loads((ROOT / "notebooks" / "43_account_A_cgga_S3b.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    i_def, i_smoke, i_full = src.index("def run_logged"), src.index('c + " --smoke"'), src.index('["python -m gaudit.steps.s1_prepare"] + COMMANDS')
    assert i_def < i_smoke < i_full and "SMOKE TEST FAILED" in src
    old = json.loads((ROOT / "notebooks" / "41_account_D_benchmark_MSK_GLASS_cpu.ipynb").read_text())
    assert "SMOKE TEST" not in "\n".join("".join(c["source"]) for c in old["cells"])  # earlier notebooks unchanged


def test_restore_finds_deeply_mounted_outputs(tmp_path, monkeypatch):
    """Kaggle mounts notebook outputs several levels deep; finished units must be found and never overwrite new work."""
    from argparse import Namespace
    from gaudit.steps import common
    inp = tmp_path / "input"
    old = inp / "notebooks" / "someone" / "40-benchmark" / "results" / "full" / "S4" / "units"
    old.mkdir(parents=True)
    (old / "a.json").write_text("old-a"); (old / "b.json").write_text("old-b")
    decoy = inp / "notebooks" / "someone" / "40-benchmark" / "repo" / "results" / "full" / "S4"
    decoy.mkdir(parents=True); (decoy / "decoy.json").write_text("x")
    monkeypatch.setenv("GAUDIT_INPUT_ROOT", str(inp))
    res = tmp_path / "work" / "results"
    (res / "full" / "S4" / "units").mkdir(parents=True)
    (res / "full" / "S4" / "units" / "b.json").write_text("new-b")
    d = common.run_dir(Namespace(results=str(res), smoke=False), "S4")
    assert (d / "units" / "a.json").read_text() == "old-a"          # restored
    assert (d / "units" / "b.json").read_text() == "new-b"          # not overwritten
    assert not (d / "decoy.json").exists()                          # cloned repo skipped
    d5 = common.run_dir(Namespace(results=str(res), smoke=False), "S5")
    assert not any(d5.iterdir())                                    # non-resumable stage starts clean


def test_unit_reuse_requires_matching_data(tmp_path, capsys):
    """A stored unit is reused only if its data fingerprint matches; changed features or labels force recomputation. Legacy units
    (no fingerprint) are reused only if their test patients and labels still match."""
    import json as _json
    from sklearn.linear_model import LogisticRegression
    from gaudit.protocol import nested_cv
    rs = np.random.RandomState(0)
    n = 60
    df = pd.DataFrame(dict(patient_id=[f"p{i}" for i in range(n)], a=rs.randn(n), b=rs.randint(0, 2, n), y_hist=np.r_[np.zeros(30), np.ones(30)].astype(int)))
    ids = df.patient_id.tolist()
    splits = [dict(repeat=0, fold=k, train=[i for j, i in enumerate(ids) if j % 3 != k], test=[i for j, i in enumerate(ids) if j % 3 == k]) for k in range(3)]
    make = lambda seed: LogisticRegression()
    store = tmp_path / "u"
    nested_cv(df, "LR", make, {}, splits, "h", ["a", "b"], store)
    capsys.readouterr()
    nested_cv(df, "LR", make, {}, splits, "h", ["a", "b"], store)
    assert "3 reused" in capsys.readouterr().out
    df2 = df.copy(); df2.loc[0, "a"] += 1.0                       # one feature value changed: every unit touching p0 is stale
    nested_cv(df2, "LR", make, {}, splits, "h", ["a", "b"], store)
    assert "0 reused" in capsys.readouterr().out
    # legacy unit (written before data_sig): reused only if test patients and labels still match
    for f in store.glob("*.json"):
        d = _json.loads(f.read_text()); d.pop("data_sig", None); f.write_text(_json.dumps(d))
    nested_cv(df2, "LR", make, {}, splits, "h", ["a", "b"], store)
    assert "3 reused" in capsys.readouterr().out
    for f in store.glob("*.json"):
        d = _json.loads(f.read_text()); d.pop("data_sig", None); f.write_text(_json.dumps(d))
    df3 = df2.copy(); df3.loc[0, "y_hist"] = 1                    # label changed for p0 (test patient of fold 0)
    out = nested_cv(df3, "LR", make, {}, splits, "h", ["a", "b"], store)
    msg = capsys.readouterr().out
    assert "2 reused" in msg and "1 rejected" in msg
    assert int(out.loc[out.patient_id == "p0", "y"].iloc[0]) == 1    # collected predictions use the recomputed unit


def test_survival_validity_reports_cis():
    from gaudit.analyses import survival_validity
    rs = np.random.RandomState(1)
    n = 80
    df = pd.DataFrame(dict(cohort="X", idh_cns5=np.where(rs.rand(n) < 0.5, "wildtype", "mutant"), y_hist=rs.randint(0, 2, n), AGE=rs.uniform(20, 80, n),
                           OS_T=rs.exponential(500, n) + 1, OS_E=rs.randint(0, 2, n)))
    r = survival_validity(df, n_boot=50)
    for c in ("C_label_lo", "C_label_hi", "C_age_lo", "C_age_hi", "C_label_minus_age_lo", "censored_share", "events"):
        assert c in r
    assert (r.C_label_lo <= r.C_label + 1e-9).all() and (r.C_label <= r.C_label_hi + 1e-9).all()


def test_sign_share_ignores_missing_directions():
    """A gene whose direction is missing for some runs must not be counted as negative there (GLASS BCOR/GRIN2A false flags)."""
    from gaudit.analyses import stability_summary
    rows = pd.DataFrame(dict(model=["A", "A", "B", "B", "C"], imp_X=[.3, .2, .1, .4, .2], imp_Y=[.1, .3, .2, .1, .3],
                             dir_G=[0.1, np.nan, 0.2, np.nan, 0.3],      # always positive where defined
                             dir_H=[0.1, 0.2, -0.1, -0.2, 0.1]))         # model types disagree
    s = stability_summary(rows)
    assert s["share_positive"]["G"] == 1.0 and "G" not in s["sign_unstable_genes"]
    assert "H" in s["sign_unstable_genes"] and s["sign_unstable_by_model_type"] == ["H"] and s["n_model_types"] == 3
    rows["dir_K"] = [np.nan, np.nan, np.nan, 0.1, -0.1]                  # defined in 2 of 5 runs: too little data to judge
    s = stability_summary(rows)
    assert "K" not in s["sign_unstable_genes"] and s["sign_too_little_data"] == ["K"]


def _a1_toy(n=120, seed=0):
    rs = np.random.RandomState(seed)
    g = {c: rs.binomial(1, 0.2, n) for c in config.GENES20}
    df = pd.DataFrame(dict(AGE=rs.uniform(20, 80, n), SEX_M=rs.randint(0, 2, n), RACE=rs.choice([0, 0, 0, 1, 2], n), **g))
    y = ((df.AGE > 50).astype(int) ^ df.IDH1).values
    return df, y


def test_vqc_simulator_matches_qiskit():
    pytest.importorskip("qiskit"); pytest.importorskip("torch")
    import torch
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import TwoLocal
    from qiskit.quantum_info import Statevector
    from gaudit.pipelines_a1 import _StatevectorVQC, _qiskit_gate_list
    n = 5
    gates, nw = _qiskit_gate_list(n)
    x = ParameterVector("x", n)
    fm = QuantumCircuit(n)
    for i in range(n):
        fm.rx(x[i], i)
    for i in range(n - 1):
        fm.cx(i, i + 1)
    an = TwoLocal(n, ["ry", "rz"], "cy", entanglement="full", reps=3)
    rs = np.random.RandomState(3)
    xs, w = rs.rand(6, n), rs.uniform(0, 2 * np.pi, nw)
    ref = []
    for xv in xs:
        bind = {**{x[i]: xv[i] for i in range(n)}, **{p: w[i] for i, p in enumerate(an.parameters)}}
        pr = Statevector(fm.compose(an).assign_parameters(bind)).probabilities()
        ref.append(pr[np.arange(2 ** n) % 2 == 1].sum())
    mine = _StatevectorVQC(gates, n).prob_q0(torch.tensor(xs), torch.tensor(w)).numpy()
    assert nw == 40 and np.abs(np.array(ref) - mine).max() < 1e-10


def test_a1_pipelines_fit_predict_and_are_deterministic():
    pytest.importorskip("torch")
    from gaudit.pipelines_a1 import A1_PIPELINES, EnsembleFSVQC, build_a1, a1_features
    df, y = _a1_toy()
    feats = a1_features("TCGA", config.SHARED_FEATURES)
    assert "RACE" in feats and "RACE" not in a1_features("MSK", config.SHARED_FEATURES)
    for name in A1_PIPELINES:
        est = build_a1(name, 0, feats)[0]
        if isinstance(est, EnsembleFSVQC):
            est.maxiter = 5
        p1 = est.fit(df, y).predict_proba(df)[:, 1]
        est2 = build_a1(name, 0, feats)[0]
        if isinstance(est2, EnsembleFSVQC):
            est2.maxiter = 5
        p2 = est2.fit(df, y).predict_proba(df)[:, 1]
        assert p1.shape == (len(y),) and np.all((p1 >= 0) & (p1 <= 1)), name
        assert np.allclose(p1, p2), f"{name} not deterministic for a fixed seed"


def test_weighted_fs_prefers_fewer_features_on_ties():
    from gaudit.pipelines_a1 import WeightedFSSVM
    df, y = _a1_toy(200, 1)
    m = WeightedFSSVM(cols=list(df.columns), seed=0).fit(df, y)
    assert m.weights_.max() <= 15 and len(m.selected_) >= 1
    assert set(m.selected_) == {c for c, w in zip(df.columns, m.weights_) if w >= m.min_weight_}
