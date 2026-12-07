"""Every headline number in the manuscript comes from numbers_auto.tex, which must match the result files (second review, comment 23)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "r1_numbers.py"
OUT = ROOT / "paper_build" / "manuscript" / "numbers_auto.tex"


@pytest.mark.skipif(not (TOOL.exists() and OUT.exists() and (ROOT / "results/full/R1/h2_all_repeats.csv").exists()),
                    reason="manuscript build files not shipped in this copy")
def test_numbers_macros_match_results():
    r = subprocess.run([sys.executable, str(TOOL), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
