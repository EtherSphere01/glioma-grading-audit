"""S0: download raw data (UCI + cBioPortal public API) and write data/raw/MANIFEST.json (sha256 of every file).
Usage: python -m gaudit.steps.s0_fetch [--skip-download]"""
from __future__ import annotations

import argparse

from .. import config
from ..fetch import fetch_cbio, fetch_uci, write_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true", help="only (re)write the manifest of existing raw files")
    a = ap.parse_args()
    config.ensure_dirs()
    if not a.skip_download:
        fetch_uci()
        fetch_cbio()
    man = write_manifest()
    print(f"manifest: {len(man['files'])} files -> {config.RAW / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
