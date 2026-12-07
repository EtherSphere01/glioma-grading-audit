"""Lightweight CPU smoke run of the whole pipeline (S1 -> S6 with --smoke). Outputs are code checks, NOT results.
Usage: python -m gaudit.steps.smoke"""
from __future__ import annotations

import subprocess
import sys
import time

STEPS = ["s1_prepare", "s2_baselines", "s3_external", "s4_benchmark", "s5_analyses", "s6_report"]


def main():
    t0 = time.time()
    for s in STEPS:
        t = time.time()
        r = subprocess.run([sys.executable, "-m", f"gaudit.steps.{s}", "--smoke"])
        print(f"[smoke] {s}: exit {r.returncode} in {time.time() - t:.1f} s", flush=True)
        if r.returncode != 0:
            print("SMOKE FAILED"); sys.exit(r.returncode)
    print(f"SMOKE PASSED in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
