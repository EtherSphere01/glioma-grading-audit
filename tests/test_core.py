"""Unit tests (CPU, no PyTorch, no network). Real-data tests are marked `realdata` and skipped when data/raw is absent."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import roc_auc_score

from gaudit import config
from gaudit.cns5 import adjudicate_row
from gaudit.metrics import bootstrap_ci, delong, ece, holm, tost_auc, harrell_c, calibration_intercept_slope
from gaudit.models import IDHRule, registry, ESSENTIAL
from gaudit.runtime import UnitStore
from gaudit.splits import load_splits, outer_splits, save_splits, split_hash

HAS_DATA = (config.RAW / "cbio" / "genes.json").exists() and (config.RAW / "uci" / "raw" / "TCGA_InfoWithGrade.csv").exists()
realdata = pytest.mark.skipif(not HAS_DATA, reason="raw data not present")


def row(**kw):
    base = dict(y_hist=0, AGE=50, idh_cns5="wildtype", codel=None, cdkn_hd=None, tertp=None, egfr_amp=None, chr710=None, h3_status="wildtype", braf_v600e=False)
    base.update(kw)
    return base


# ---------------- WHO CNS5 rules ----------------
def test_cns5_oligodendroglioma_concordant_with_lgg():
    r = adjudicate_row(row(idh_cns5="mutant", codel=True, cdkn_hd=True))   # CDKN2A in oligodendroglioma does NOT make grade 4
    assert r["cns5_category"].startswith("Oligodendroglioma") and r["type_axis"] == "concordant" and r["grade_axis"] == "concordant"


def test_cns5_idh_mutant_gbm_is_type_not_grade_discordant():
    r = adjudicate_row(row(y_hist=1, idh_cns5="mutant", codel=False, cdkn_hd=False))
    assert "Astrocytoma, IDH-mutant, grade 4" in r["cns5_category"]
    assert r["type_axis"].startswith("discordant") and r["grade_axis"] == "concordant"


def test_cns5_lgg_idhwt_with_molecular_marker_is_gbm():
    r = adjudicate_row(row(egfr_amp=True))
    assert r["cns5_category"].startswith("Glioblastoma, IDH-wildtype (molecular") and r["grade_axis"].startswith("discordant")


def test_cns5_missing_markers_unresolved_not_discordant():
    r = adjudicate_row(row(tertp=False, egfr_amp=None, chr710=None))
    assert r["cns5_category"].startswith("UNRESOLVED") and r["type_axis"] == "unresolved"
    r = adjudicate_row(row(idh_cns5=None))
    assert r["cns5_category"].startswith("UNRESOLVED")
    r = adjudicate_row(row(idh_cns5=float("nan")))  # regression test for the gate-script bug (NaN IDH must not become wild-type)
    assert r["cns5_category"].startswith("UNRESOLVED")


def test_cns5_astrocytoma_cdkn_not_profiled_unresolved():
    r = adjudicate_row(row(idh_cns5="mutant", codel=False, cdkn_hd=None))
    assert r["grade_axis"] == "unresolved"


def test_cns5_scope_exclusions():
    assert adjudicate_row(row(h3_status="altered"))["type_axis"] == "excluded"
    assert adjudicate_row(row(AGE=15))["type_axis"] == "excluded"


def test_cns5_nec_when_all_negative():
    r = adjudicate_row(row(tertp=False, egfr_amp=False, chr710=False))
    assert "NEC" in r["cns5_category"] and r["grade_axis"] == "concordant"


# ---------------- splits ----------------
def _toy(n=120, seed=0):
    rs = np.random.RandomState(seed)
    return pd.DataFrame({"patient_id": [f"P{i}" for i in range(n)], "y_hist": rs.randint(0, 2, n)})


def test_outer_splits_patient_disjoint_and_complete(tmp_path):
    df = _toy()
    sp = outer_splits(df, n_splits=5, n_repeats=2, seed=1)
    assert len(sp) == 10
    for rep in (0, 1):
        tests = [p for s in sp if s["repeat"] == rep for p in s["test"]]
        assert sorted(tests) == sorted(df.patient_id)
    h = save_splits(sp, tmp_path / "s.json")
    assert load_splits(tmp_path / "s.json")[1] == h == split_hash(sp)


def test_split_tamper_detected(tmp_path):
    sp = outer_splits(_toy(), n_splits=3, n_repeats=1, seed=0)
    save_splits(sp, tmp_path / "s.json")
    d = json.loads((tmp_path / "s.json").read_text())
    d["splits"][0]["test"].append(d["splits"][0]["train"].pop())
    (tmp_path / "s.json").write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        load_splits(tmp_path / "s.json")


# ---------------- metrics ----------------
def test_delong_matches_auc_and_detects_difference():
    rs = np.random.RandomState(0)
    y = rs.randint(0, 2, 400)
    good = y + rs.normal(0, 0.6, 400)
    bad = y + rs.normal(0, 2.5, 400)
    r = delong(y, good, bad)
    assert abs(r["auc1"] - roc_auc_score(y, good)) < 1e-9 and abs(r["auc2"] - roc_auc_score(y, bad)) < 1e-9
    assert r["p"] < 0.001
    assert delong(y, good, good)["p"] > 0.99


def test_ece_and_calibration_perfect():
    rs = np.random.RandomState(1)
    p = rs.uniform(0, 1, 20000)
    y = (rs.uniform(0, 1, 20000) < p).astype(int)
    assert ece(y, p) < 0.02
    c = calibration_intercept_slope(y, p)
    assert abs(c["cal_slope"] - 1) < 0.1 and abs(c["cal_intercept"]) < 0.1


def test_holm_and_tost():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rs = np.random.RandomState(2)
    y = rs.randint(0, 2, 500); s = y + rs.normal(0, 1, 500)
    t = tost_auc(y, s, s + rs.normal(0, 1e-6, 500), margin=0.02, n=300)
    assert t["equivalent"]


def test_bootstrap_ci_contains_estimate():
    rs = np.random.RandomState(3)
    y = rs.randint(0, 2, 300); s = y + rs.normal(0, 1, 300)
    est, lo, hi = bootstrap_ci(y, s, roc_auc_score, n=300)
    assert lo <= est <= hi


def test_harrell_c_perfect_and_reversed():
    t = np.array([1, 2, 3, 4, 5.0]); e = np.ones(5)
    assert harrell_c(t, e, -t) == 1.0 and harrell_c(t, e, t) == 0.0


# ---------------- models / protocol ----------------
def test_registry_grids_respect_equal_budget():
    reg = registry()
    assert len(reg) >= 25
    for s in reg.values():
        assert len(ParameterGrid(s.grid)) <= 50 if s.grid else True
    assert all(m in reg for m in ESSENTIAL)


def test_idh_rule():
    X = pd.DataFrame({"IDH1": [1, 0, 0, np.nan], "IDH2": [0, 1, 0, 0]})
    assert IDHRule().fit(X, [0, 0, 1, 1]).predict(X).tolist() == [0, 0, 1, 1]


def test_unit_store_resume_and_discard(tmp_path):
    st = UnitStore(tmp_path)
    st.save("a", {"x": 1}); st.save("b", {"x": 2}, valid=False)
    assert st.done("a") and not st.done("b")
    assert UnitStore(tmp_path, discarded_commits={"local"}).done("a") is False


# ---------------- real data ----------------
@realdata
def test_cohort_counts_match_expected():
    from gaudit.cohorts import build_all
    from gaudit.cns5 import adjudicate, summarise
    from gaudit.steps.s1_prepare import check_counts
    pats, elig = build_all()
    adj = adjudicate(pats)
    assert check_counts(adj, elig, summarise(adj), config.load_json("expected_counts.json")) == []


@realdata
def test_rs_reconstruction_seed42():
    from gaudit.reference import reconstruct
    r = reconstruct()
    assert r["n_test"] == 168 and round(r["reconstructed"]["acc"], 3) == 0.869
    assert r["reconstructed"]["tn"] + r["reconstructed"]["tp"] == 146


@realdata
def test_shap_deterministic():
    from gaudit.reference import load, prepare, stacking, shap_direction
    tr, te, X = prepare(load())
    m = stacking(["GB", "LR"], 42).fit(tr[X], tr.Grade)
    sub = te.iloc[:12]
    a = shap_direction(m, tr, sub, X, nsamples=60, seed=5)
    b = shap_direction(m, tr, sub, X, nsamples=60, seed=5)
    assert a == b


def test_frozen_splits_roundtrip_and_checks(tmp_path):
    from gaudit.splits import load_frozen, to_frozen
    df = _toy(90)
    sp = outer_splits(df, n_splits=5, n_repeats=2, seed=3)
    p = tmp_path / "f.json"
    p.write_text(json.dumps(to_frozen(sp, {"cohort": "X"})))
    sp2, h, probs = load_frozen(p, df.patient_id)
    assert probs == [] and h == split_hash(sp)
    assert load_frozen(p, list(df.patient_id) + ["NEW"])[2]          # cohort changed -> reported
    d = json.loads(p.read_text()); d["assignment"]["0"]["P0"] = (d["assignment"]["0"]["P0"] + 1) % 5
    p.write_text(json.dumps(d))
    assert any("hash mismatch" in m for m in load_frozen(p, df.patient_id)[2])  # tampered -> reported


@realdata
def test_committed_frozen_splits_match_cohorts():
    from gaudit.cohorts import build_all
    from gaudit.splits import load_frozen
    pats, _ = build_all()
    for c in config.COHORTS:
        f = config.CONFIGS / "splits" / f"{c}.json"
        if f.exists():
            assert load_frozen(f, pats[pats.cohort == c].patient_id)[2] == []


def test_calibration_hard_rule_no_overflow():
    import warnings as w
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    p = np.array([0.0, 1, 1, 0, 0, 1, 1, 1])
    with w.catch_warnings():
        w.simplefilter("error")          # any overflow RuntimeWarning fails the test
        c = calibration_intercept_slope(y, p)
    assert np.isnan(c["cal_intercept"]) and "hard 0/1" in c["cal_note"]
