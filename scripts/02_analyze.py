#!/usr/bin/env python3
"""Step 2: Run all six context-regulation analysis pillars cleanly."""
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

    steps = [
        "scripts/02a_calibrated_census.py",
        "scripts/02b_complex_architecture.py",
        "scripts/02c_replication.py",
        "scripts/02a2_provenance_and_split_donor.py",
        "scripts/02d_trajectory_ow.py",
        "scripts/02e_chromatin_tf_relay.py",
        "scripts/02f_circuits_gwas.py",
        "scripts/04_synthesis_report.py",
    ]
    for rel in steps:
        cmd = [sys.executable, str(PKG_ROOT / rel)]
        print(f"[analyze] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, env=env)
    print("[analyze] ALL SIX PILLARS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
