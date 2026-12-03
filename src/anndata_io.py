"""Lightweight HDF5 AnnData obs/var reader (no anndata runtime required)."""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd


def read_frame(grp: h5py.Group) -> pd.DataFrame:
    """Decode an AnnData-style obs/var HDF5 group into a pandas DataFrame."""
    out = {}
    enc = grp.attrs.get("_index", "_index")
    if isinstance(enc, bytes):
        enc = enc.decode()
    for key in grp.keys():
        node = grp[key]
        if isinstance(node, h5py.Dataset):
            vals = node[:]
            if vals.dtype.kind in "SO":
                vals = np.array([v.decode() if isinstance(v, bytes) else v for v in vals])
            out[key] = vals
        elif isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
            cats = node["categories"][:]
            cats = np.array([c.decode() if isinstance(c, bytes) else c for c in cats], dtype=object)
            codes = node["codes"][:]
            out[key] = np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
    n = max(len(v) for v in out.values())
    out = {k: v for k, v in out.items() if len(v) == n}
    df = pd.DataFrame(out)
    if enc in df.columns:
        df = df.set_index(enc)
    return df
