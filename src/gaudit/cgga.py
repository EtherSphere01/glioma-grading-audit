"""CGGA cohort (4th, external only): the coded and uncoded clinical + 20-gene mutation tables published as supplementary data of P3
(PLOS ONE, doi:10.1371/journal.pone.0314831, S1 and S2 Tables, CC BY; data originally from the Chinese Glioma Genome Atlas).

195 samples from 195 CGGA ids: 129 primary (75 LGG, 54 GBM) and 66 recurrent (18 LGG, 48 GBM). Main analyses use primary tumours only
(the first-primary rule applied to every cohort); all 195 are a sensitivity analysis matching the published use. Coding (checked against the
uncoded table): Grade 1 = GBM; Gender 1 = female. IDH1/IDH2 = any reported variant (not hotspot-specific). No race, no survival,
no WHO CNS5 markers beyond IDH -> no label audit for CGGA. Files are verified against pinned SHA-256 values; a changed file stops the run."""
from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from . import config

BASE = "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0314831."
FILES = {  # name: (supplement id, sha256)
    "cgga_coded.csv": ("s003", "018ce3ac36652446d05db90587d63232c4935187f974b0beec2bc96881e7008e"),
    "cgga_uncoded.xlsx": ("s002", "6e74a31aaeebf840666c02a9483010c7c2c0cde8de610ac588d5c66500b62463"),
}
GENES = ["IDH1", "TP53", "ATRX", "PTEN", "EGFR", "CIC", "MUC16", "PIK3CA", "NF1", "PIK3R1", "FUBP1", "RB1", "NOTCH1", "BCOR", "CSMD3",
         "SMARCA4", "GRIN2A", "IDH2", "FAT4", "PDGFRA"]
N_EXPECTED = dict(all=195, primary=129, primary_gbm=54, recurrent=66)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(raw: Path | None = None) -> Path:
    """Download (once) and verify both files; raises on a checksum mismatch."""
    d = (raw or config.RAW) / "cgga"
    d.mkdir(parents=True, exist_ok=True)
    for name, (sid, sha) in FILES.items():
        p = d / name
        if not p.exists() or _sha(p) != sha:
            req = urllib.request.Request(BASE + sid, headers={"User-Agent": "gaudit-data-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                p.write_bytes(r.read())
        if _sha(p) != sha:
            raise RuntimeError(f"CGGA file {name}: checksum mismatch (published supplement changed?) - not used")
    return d


def _uncoded_ids(xlsx: Path) -> pd.DataFrame:
    """CGGA_ID, Grade and Subtype columns of the uncoded sheet (streamed: the sheet XML is ~58 MB of formatting)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(xlsx)
    ss = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(ns + "si")]
    rows, cur = [], {}
    for _, el in ET.iterparse(z.open("xl/worksheets/sheet1.xml"), events=("end",)):
        if el.tag == ns + "c":
            v = el.find(ns + "v")
            if v is not None:
                cur[re.match(r"[A-Z]+", el.get("r")).group(0)] = ss[int(v.text)] if el.get("t") == "s" else v.text
            el.clear()
        elif el.tag == ns + "row":
            if cur:
                rows.append(cur)
            cur = {}
            el.clear()
            if len(rows) > N_EXPECTED["all"] + 5:
                break
    hdr = rows[0]
    keys = sorted(hdr, key=lambda k: (len(k), k))
    u = pd.DataFrame([[r.get(k) for k in keys] for r in rows[1:]], columns=[hdr[k] for k in keys])
    return u[u.CGGA_ID.notna()].reset_index(drop=True)[["CGGA_ID", "Grade", "Subtype", "Gender"]]


def load(raw: Path | None = None) -> pd.DataFrame:
    """Harmonised CGGA table (all 195 samples) with `included` = primary tumour. Raises if counts or coding checks fail."""
    d = fetch(raw)
    c = pd.read_csv(d / "cgga_coded.csv", encoding="utf-8-sig")
    u = _uncoded_ids(d / "cgga_uncoded.xlsx")
    errs = []
    if len(c) != N_EXPECTED["all"] or len(u) != len(c):
        errs.append(f"row counts: coded {len(c)}, uncoded {len(u)}, expected {N_EXPECTED['all']}")
    else:
        if not ((u.Grade == "GBM").astype(int).values == c.Grade.values).all():
            errs.append("Grade coding does not match the uncoded table")
        if not ((u.Gender == "Female").astype(int).values == c.Gender.values).all():
            errs.append("Gender coding does not match the uncoded table")
        if u.CGGA_ID.nunique() != len(u):
            errs.append("duplicate CGGA ids")
    if errs:
        raise RuntimeError("CGGA checks failed: " + "; ".join(errs))
    out = pd.DataFrame(dict(cohort="CGGA", patient_id=u.CGGA_ID.values, subtype=u.Subtype.values, y_hist=c.Grade.astype(int).values,
                            AGE=c.Age_at_diagnosis.astype(float).values, SEX_M=(1 - c.Gender).astype(float).values))
    for g in GENES:
        out[g] = c[g].astype(float).values
    out["primary"] = out.subtype.str.startswith("Primary")
    n_p, n_pg = int(out.primary.sum()), int(out[out.primary].y_hist.sum())
    if (n_p, n_pg, int((~out.primary).sum())) != (N_EXPECTED["primary"], N_EXPECTED["primary_gbm"], N_EXPECTED["recurrent"]):
        raise RuntimeError(f"CGGA subtype counts changed: primary {n_p} (GBM {n_pg}), recurrent {(~out.primary).sum()}")
    return out
