"""Bounded CPU allocation guard and single-threaded BLAS setup."""
from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple


def apply_single_thread_blas() -> None:
    """Force single-threaded BLAS/OpenMP inside worker processes."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def configure_compute(max_self: int = 8, **_kwargs) -> Tuple[int, List[int], float]:
    """Configure single-thread BLAS and return a safe worker count bounded by available CPUs."""
    apply_single_thread_blas()
    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    n_workers = max(1, min(int(max_self), len(avail)))
    return n_workers, avail[:n_workers], 0.0
