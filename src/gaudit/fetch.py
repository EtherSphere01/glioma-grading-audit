"""Download the raw data (UCI zip + cBioPortal public API) and write a hashed data manifest.
Sources: UCI dataset 759 (Tasci et al. 2022, doi:10.3390/ijms232214155, CC BY 4.0); cBioPortal (Cerami 2012, doi:10.1158/2159-8290.CD-12-0095):
glioma_mskcc_2019 (Jonsson 2019), difg_glass (Varn 2022), lgggbm_tcga_pub (Ceccarelli 2016)."""
from __future__ import annotations

import datetime
import json
import time
import urllib.request
import zipfile
from pathlib import Path

from .config import CBIO_API, CBIO_STUDIES, GENES20, MARKER_GENES, RAW, UCI_URL
from .runtime import sha256_file


def _get(path: str, body=None, tries: int = 4):
    for t in range(tries):
        try:
            req = urllib.request.Request(CBIO_API + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Accept": "application/json", "Content-Type": "application/json",
                                                  "User-Agent": "gaudit/0.1"}, method="GET" if body is None else "POST")
            return json.load(urllib.request.urlopen(req, timeout=180))
        except Exception as e:  # noqa: BLE001
            if t == tries - 1:
                raise RuntimeError(f"cBioPortal request failed: {path}: {e}") from e
            time.sleep(5 * (t + 1))


def fetch_uci(raw: Path = RAW) -> None:
    d = raw / "uci"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "glioma.zip"
    if not z.exists():
        urllib.request.urlretrieve(UCI_URL, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(d / "raw")


def fetch_cbio(raw: Path = RAW) -> None:
    d = raw / "cbio"
    d.mkdir(parents=True, exist_ok=True)

    def save(name, obj):
        (d / name).write_text(json.dumps(obj))

    genes = _get("/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", GENES20)
    save("genes.json", genes)
    mk = _get("/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", MARKER_GENES)
    save("marker_genes.json", {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in mk})
    ent20 = [g["entrezGeneId"] for g in genes]
    entm = [g["entrezGeneId"] for g in mk]
    for st in CBIO_STUDIES.values():
        save(f"{st}_clin_sample.json", _get(f"/studies/{st}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY"))
        save(f"{st}_clin_patient.json", _get(f"/studies/{st}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY"))
        profs = [p["molecularProfileId"] for p in _get(f"/studies/{st}/molecular-profiles")]
        save(f"{st}_profiles.json", profs)
        mut = next((p for p in profs if p.endswith("_mutations")), None)
        cna = next((p for p in profs if p.endswith("_gistic") or p.endswith("_cna")), None)
        if mut:
            if st != CBIO_STUDIES["TCGA2016"]:
                save(f"{st}_mut.json", _get(f"/molecular-profiles/{mut}/mutations/fetch?projection=SUMMARY",
                                            {"sampleListId": f"{st}_all", "entrezGeneIds": ent20}))
            save(f"{st}_marker_mut.json", _get(f"/molecular-profiles/{mut}/mutations/fetch?projection=SUMMARY",
                                               {"sampleListId": f"{st}_all", "entrezGeneIds": entm}))
        if cna:
            save(f"{st}_marker_cna.json", _get(f"/molecular-profiles/{cna}/discrete-copy-number/fetch?discreteCopyNumberEventType=HOMDEL_AND_AMP&projection=SUMMARY",
                                               {"sampleListId": f"{st}_all", "entrezGeneIds": entm}))
        for suffix in ("cna", "gistic", "all"):
            try:
                save(f"{st}_{suffix}_ids.json", _get(f"/sample-lists/{st}_{suffix}/sample-ids"))
            except RuntimeError:
                save(f"{st}_{suffix}_ids.json", None)
        save(f"{st}_sample_lists.json", _get(f"/studies/{st}/sample-lists"))
    for p in ["IMPACT341", "IMPACT410", "IMPACT468"]:
        save(f"panel_{p}.json", _get(f"/gene-panels/{p}"))


def write_manifest(raw: Path = RAW, out: Path | None = None) -> dict:
    files = sorted(p for p in raw.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    man = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "sources": {"uci": UCI_URL, "cbioportal": CBIO_API, "studies": CBIO_STUDIES},
           "files": {str(p.relative_to(raw)): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files}}
    (out or raw / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    return man
