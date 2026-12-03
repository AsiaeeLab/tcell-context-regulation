#!/usr/bin/env python3
"""Step 3: Assemble machine-readable supplementary tables and generate all vector figures."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    subprocess.run([sys.executable, str(PKG_ROOT / "scripts/03a_build_supp_tables.py")], check=True, env=env)
    subprocess.run([sys.executable, str(PKG_ROOT / "scripts/03b_make_figures.py")], check=True, env=env)
    print("[figures_tables] ALL TABLES AND FIGURES GENERATED.", flush=True)


if __name__ == "__main__":
    main()
