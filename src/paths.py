"""Environment-configurable path layout for the CD4+ T cell context-regulation pipeline."""
from __future__ import annotations

import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_DIR", str(ROOT / "data"))).expanduser()
DATA_CACHE = Path(os.environ.get("DATA_CACHE", str(DATA / "cache"))).expanduser()
RESULTS = Path(os.environ.get("RESULTS_DIR", str(ROOT / "results"))).expanduser()
TABLES = Path(os.environ.get("TABLES_DIR", str(ROOT / "tables"))).expanduser()
FIGURES = Path(os.environ.get("FIGURES_DIR", str(ROOT / "figures"))).expanduser()


def ensure_dirs() -> None:
    for d in (DATA_CACHE, RESULTS, TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)


def resolve_first(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]
