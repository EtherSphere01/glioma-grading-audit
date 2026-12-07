"""Paths, constants and config loading. All paths can be overridden by environment variables (Kaggle uses /kaggle/working)."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("GAUDIT_ROOT", Path(__file__).resolve().parents[2]))
RAW = Path(os.environ.get("GAUDIT_RAW", ROOT / "data" / "raw"))
PROCESSED = Path(os.environ.get("GAUDIT_PROCESSED", ROOT / "data" / "processed"))
RESULTS = Path(os.environ.get("GAUDIT_RESULTS", ROOT / "results"))
CONFIGS = ROOT / "configs"

GENES20 = ["IDH1", "TP53", "ATRX", "PTEN", "EGFR", "CIC", "MUC16", "PIK3CA", "NF1", "PIK3R1",
           "FUBP1", "RB1", "NOTCH1", "BCOR", "CSMD3", "SMARCA4", "GRIN2A", "IDH2", "FAT4", "PDGFRA"]
MARKER_GENES = ["TERT", "CDKN2A", "CDKN2B", "EGFR", "PDGFRA", "CDK4", "MYCN", "H3-3A", "H3F3A", "BRAF"]
SHARED_FEATURES = ["AGE", "SEX_M"] + GENES20          # available in all three cohorts
TCGA_EXTRA = ["RACE"]                                    # TCGA only (excluded from transport models)
COHORTS = ["TCGA", "MSK", "GLASS"]
CBIO_STUDIES = {"MSK": "glioma_mskcc_2019", "GLASS": "difg_glass", "TCGA2016": "lgggbm_tcga_pub"}
UCI_URL = "https://archive.ics.uci.edu/static/public/759/glioma+grading+clinical+and+mutation+features+dataset.zip"
CBIO_API = "https://www.cbioportal.org/api"
MASTER_SEED = 20261111


def load_json(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    for p in (RAW, PROCESSED, RESULTS):
        p.mkdir(parents=True, exist_ok=True)
