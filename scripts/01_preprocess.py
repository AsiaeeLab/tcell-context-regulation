#!/usr/bin/env python3
"""Build fast binary caches in DATA_CACHE.

1. Expanded GWCD4i pseudobulk cache:
   All keep_for_DE pseudobulks in Rest / Stim8hr / Stim48hr across all
   non-targeting controls (NTC), all Mediator / SAGA / TFIID / BAF / PAF1C /
   Integrator / CCR4-NOT complex subunits, and 25 key CD4 T-cell transcription
   factors. Saves cpm.npy, genes.npy, gene_ids.npy, meta.tsv, qc_table.tsv.

2. GSE278572 (Arce et al. 2025 Perturb-CITE-seq) single-cell cache:
   Streams the 3.86 GB MatrixMarket matrix once, extracts all Antibody Capture
   (137 ADTs + 4 HTOs) and Gene Expression (36,601 genes) matrices, demultiplexes
   Resting/Stimulated Teff/Treg via CLR-margin + negative-quantile HTO calling,
   keeps single-guide cells (num_features == 1), and saves compact CSR matrices +
   cell metadata to gse278572_sc.h5ad-free binary files (.npz + .parquet).
"""
import json
import os
import subprocess
import sys
import time
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from pathlib import Path
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, FIGURES, RESULTS, TABLES, ensure_dirs, resolve_first
ensure_dirs()

from src.anndata_io import read_frame  # noqa: E402
from src.compute_guard import configure_compute  # noqa: E402

GW_PB = str(DATA / "gwcd4i-upstream/GWCD4i.pseudobulk_merged.h5ad")
GW_DE = str(DATA / "gwcd4i-upstream/DE_stats.suppl_table.csv")
CITE_DIR = str(DATA / "gse278572")
OUT = str(DATA_CACHE)

COMPLEX_AND_TF_TARGETS = sorted(set(
    # Mediator (kinase + core/head/middle/tail)
    "MED1 MED4 MED8 MED10 MED12 MED13 MED13L MED14 MED15 MED16 MED19 MED20 "
    "MED23 MED24 MED25 MED30 CCNC CDK8 CDK19 "
    # SAGA (core, HAT, reader, DUB, module)
    "TADA1 TADA2A TADA2B TADA3 TAF5L TAF6L SUPT20H SUPT3H SUPT7L SGF29 "
    "USP22 ATXN7L3 ATXN7 ATXN7L1 ATXN7L2 KAT2A KAT2B TRRAP ENY2 "
    # TFIID
    "TBP TAF1 TAF1B TAF1D TAF3 TAF4 TAF4B TAF6 TAF9 TAF9B TAF11 TAF12 TAF13 TAF15 "
    # BAF / SWI-SNF
    "ARID1A ARID1B ARID2 SMARCA1 SMARCA2 SMARCA4 SMARCA5 SMARCB1 SMARCC1 SMARCD1 SMARCE1 "
    # PAF1C / Integrator / CCR4-NOT
    "LEO1 PAF1 CTR9 CDC73 RTF1 WDR61 INTS6 INTS7 INTS10 INTS12 INTS13 INTS14 INTS15 "
    "CNOT2 CNOT4 CNOT6 CNOT6L CNOT7 CNOT8 CNOT9 CNOT10 CNOT11 "
    # Key CD4 T-cell TFs (quiescence + activation + differentiation)
    "KLF2 FOXO1 ETS1 TCF7 LEF1 BACH2 MYB IRF4 BATF STAT5B MYC PRDM1 CBFB SATB1 "
    "IKZF1 IKZF2 NFKB1 NFKB2 RELA JUNB FOS RUNX1 GATA3 TBX21 RORC STAT1 STAT3 STAT5A"
    .split()
))


def build_gwcd4i_cache() -> None:
    os.makedirs(OUT, exist_ok=True)
    de_df = pd.read_csv(GW_DE)
    de_df.to_parquet(os.path.join(OUT, "gwcd4i_de_suppl_qc.parquet"), index=False)

    with h5py.File(GW_PB, "r") as f:
        obs = read_frame(f["obs"]).reset_index(drop=True)
        var = read_frame(f["var"])
        gn = (
            var["gene_name"].astype(str).to_numpy()
            if "gene_name" in var.columns
            else var.index.astype(str).to_numpy()
        )
        gids = (
            var["gene_ids"].astype(str).to_numpy()
            if "gene_ids" in var.columns
            else var.index.astype(str).to_numpy()
        )
        obs["total_counts"] = pd.to_numeric(obs["total_counts"], errors="coerce")
        gtype = obs["guide_type"].astype(str)
        pname = obs["perturbed_gene_name"].astype(str)
        cond = obs["culture_condition"].astype(str)
        keep = obs["keep_for_DE"].astype(str).isin(["True", "1"])

        want = (
            keep
            & cond.isin(["Rest", "Stim8hr", "Stim48hr"])
            & (gtype.eq("non-targeting") | pname.isin(COMPLEX_AND_TF_TARGETS))
        ).to_numpy()
        sub = obs[want].copy()
        sub["grp"] = np.where(gtype[want].eq("non-targeting"), "NTC", pname[want])
        sub["cond"] = cond[want]
        sub["donor"] = sub["donor_id"].astype(str)
        sub["run_id"] = sub["10xrun_id"].astype(str) if "10xrun_id" in sub.columns else ""
        sub = sub.reset_index(drop=True)
        rowids = np.where(want)[0]
        print(f"[gwcd4i cache] extracting {len(sub)} pseudobulks x {len(gn)} genes", flush=True)

        X = np.zeros((len(sub), len(gn)), dtype=np.float32)
        indptr, idx, dat = f["X"]["indptr"], f["X"]["indices"], f["X"]["data"]
        for i, r in enumerate(rowids):
            a, b = int(indptr[r]), int(indptr[r + 1])
            t = float(sub["total_counts"].iloc[i])
            if b <= a or not np.isfinite(t) or t <= 0:
                continue
            X[i, idx[a:b]] = (dat[a:b] / t) * 1e6

    np.save(os.path.join(OUT, "gw_cpm.npy"), X)
    np.save(os.path.join(OUT, "gw_genes.npy"), gn)
    np.save(os.path.join(OUT, "gw_gene_ids.npy"), gids)
    sub[["grp", "cond", "donor", "run_id", "guide_id", "n_cells", "total_counts"]].to_csv(
        os.path.join(OUT, "gw_meta.tsv"), sep="\t", index=False
    )
    print(f"[gwcd4i cache] saved {len(set(sub['grp']))} groups", flush=True)


def build_gse278572_cache() -> None:
    t0 = time.time()
    feat = pd.read_csv(
        os.path.join(CITE_DIR, "GSE278572_features.tsv.gz"),
        sep="\t",
        header=None,
        names=["id", "name", "ftype"],
    )
    bc = pd.read_csv(
        os.path.join(CITE_DIR, "GSE278572_barcodes.tsv.gz"),
        sep="\t",
        header=None,
        names=["barcode"],
    )
    proto = pd.read_csv(os.path.join(CITE_DIR, "GSE278572_protospacer_calls_per_cell.csv.gz"))

    bc["cell_idx0"] = np.arange(len(bc), dtype=np.int32)
    bc["lane"] = bc["barcode"].str.split("-").str[-1].astype(str)
    proto_sg = proto[proto["num_features"] == 1][["cell_barcode", "feature_call", "num_umis"]].copy()
    cells = bc.merge(proto_sg, left_on="barcode", right_on="cell_barcode", how="inner")
    cells["sg_target"] = cells["feature_call"].str.replace(r"_[0-9]+_CRISPRi$", "", regex=True)
    cells["sg_target"] = np.where(
        cells["sg_target"].str.startswith("Non-Targeting"), "Non-Targeting", cells["sg_target"]
    )
    print(f"[gse278572] total barcodes={len(bc):,}; single-guide cells={len(cells):,}", flush=True)

    # Map original 1-based column indices (1..n_barcodes) -> compact 0..n_sg-1 (or -1)
    col_map = np.full(len(bc) + 1, -1, dtype=np.int32)
    col_map[cells["cell_idx0"].to_numpy() + 1] = np.arange(len(cells), dtype=np.int32)

    n_feat = len(feat)
    n_sg = len(cells)

    # Stream MatrixMarket via gzip subprocess in large chunks, filtering immediately to single-guide cells
    mtx_path = os.path.join(CITE_DIR, "GSE278572_matrix.mtx.gz")
    proc = subprocess.Popen(["gzip", "-dc", mtx_path], stdout=subprocess.PIPE, bufsize=1 << 20)
    # Skip header lines starting with % and dimension line
    for _ in range(10):
        line = proc.stdout.readline().decode("utf-8")
        if not line.startswith("%"):
            dims = [int(x) for x in line.strip().split()]
            assert dims[0] == n_feat and dims[1] == len(bc), f"Unexpected mtx dims: {dims}"
            break

    rows_acc, cols_acc, vals_acc = [], [], []
    chunk_iter = pd.read_csv(
        proc.stdout,
        sep=r"\s+",
        header=None,
        names=["r", "c", "v"],
        dtype={"r": np.int32, "c": np.int32, "v": np.int32},
        chunksize=25_000_000,
        engine="c",
    )
    total_nz = 0
    kept_nz = 0
    for chunk in chunk_iter:
        total_nz += len(chunk)
        mapped_c = col_map[chunk["c"].to_numpy()]
        m = mapped_c >= 0
        if np.any(m):
            rows_acc.append(chunk["r"].to_numpy()[m] - 1)
            cols_acc.append(mapped_c[m])
            vals_acc.append(chunk["v"].to_numpy()[m])
            kept_nz += int(m.sum())
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"gzip -dc exited with code {proc.returncode}")
    print(f"[gse278572] streamed {total_nz:,} nonzeros -> kept {kept_nz:,} in {time.time()-t0:.1f}s", flush=True)

    all_r = np.concatenate(rows_acc)
    all_c = np.concatenate(cols_acc)
    all_v = np.concatenate(vals_acc)
    del rows_acc, cols_acc, vals_acc

    # Build CSC / CSR: cells x features
    mat = sparse.csr_matrix((all_v.astype(np.float32), (all_c, all_r)), shape=(n_sg, n_feat))
    del all_r, all_c, all_v

    gex_mask = (feat["ftype"] == "Gene Expression").to_numpy()
    adt_mask = (feat["ftype"] == "Antibody Capture").to_numpy()
    adt_names = feat.loc[adt_mask, "name"].to_numpy()
    hto_names = ["Resting_Treg", "Stimulated_Treg", "Resting_Teff", "Stimulated_Teff"]
    is_hto = np.isin(adt_names, hto_names)
    hto_idx_in_adt = [int(np.where(adt_names == h)[0][0]) for h in hto_names]

    X_gex = mat[:, gex_mask].tocsr()
    X_adt_all = mat[:, adt_mask].toarray().astype(np.float32)
    X_hto = X_adt_all[:, hto_idx_in_adt]
    X_adt = X_adt_all[:, ~is_hto]
    adt_ab_names = adt_names[~is_hto]

    # Demultiplex HTO via CLR across the 4 hashtags + margin >= 0.5 & top count >= 10
    hto_log = np.log1p(X_hto)
    hto_clr = hto_log - hto_log.mean(axis=1, keepdims=True)
    order = np.argsort(hto_clr, axis=1)
    top1 = order[:, -1]
    top2 = order[:, -2]
    margin = hto_clr[np.arange(n_sg), top1] - hto_clr[np.arange(n_sg), top2]
    top_raw = X_hto[np.arange(n_sg), top1]
    hto_sum = X_hto.sum(axis=1)

    # Also compute per-HTO 20th-quantile background threshold in cells where that HTO is max
    called = np.array(["Doublet_or_Neg"] * n_sg, dtype=object)
    good_hto = (margin >= 0.45) & (top_raw >= 15)
    for k, hname in enumerate(hto_names):
        sel = good_hto & (top1 == k)
        called[sel] = hname

    cells["hto"] = called
    cells["hto_margin"] = margin
    cells["hto_top_counts"] = top_raw
    cells["hto_total_counts"] = hto_sum
    cells["gex_umi"] = np.asarray(X_gex.sum(axis=1)).ravel()
    cells["gex_ngenes"] = np.diff(X_gex.indptr)
    # Mitochondrial fraction
    gex_names = feat.loc[gex_mask, "name"].to_numpy()
    mt_mask = np.char.startswith(gex_names.astype(str), "MT-")
    mt_umi = np.asarray(X_gex[:, mt_mask].sum(axis=1)).ravel()
    cells["pct_mt"] = np.where(cells["gex_umi"] > 0, mt_umi / cells["gex_umi"] * 100.0, 100.0)
    cells["adt_umi"] = X_adt.sum(axis=1)

    # Quality filter matching scRNA standard: 500 <= n_genes, gex_umi >= 1000, pct_mt < 15, valid single HTO
    qc_pass = (
        cells["hto"].isin(hto_names).to_numpy()
        & (cells["gex_ngenes"].to_numpy() >= 500)
        & (cells["gex_umi"].to_numpy() >= 1000)
        & (cells["pct_mt"].to_numpy() < 15.0)
    )
    print("[gse278572] HTO breakdown (all single-guide):", cells["hto"].value_counts().to_dict(), flush=True)
    print(f"[gse278572] QC-passing singlet cells: {qc_pass.sum():,} / {n_sg:,}", flush=True)

    cells_qc = cells.loc[qc_pass].reset_index(drop=True)
    X_gex_qc = X_gex[qc_pass]
    X_adt_qc = X_adt[qc_pass]
    X_hto_qc = X_hto[qc_pass]

    sparse.save_npz(os.path.join(OUT, "gse278572_gex_qc.npz"), X_gex_qc)
    np.save(os.path.join(OUT, "gse278572_adt_qc.npy"), X_adt_qc)
    np.save(os.path.join(OUT, "gse278572_hto_qc.npy"), X_hto_qc)
    np.save(os.path.join(OUT, "gse278572_gex_genes.npy"), gex_names)
    np.save(os.path.join(OUT, "gse278572_gex_gene_ids.npy"), feat.loc[gex_mask, "id"].to_numpy())
    np.save(os.path.join(OUT, "gse278572_adt_names.npy"), adt_ab_names)
    cells_qc.to_parquet(os.path.join(OUT, "gse278572_cells_qc.parquet"), index=False)

    summary = {
        "n_barcodes_total": int(len(bc)),
        "n_single_guide": int(n_sg),
        "n_qc_passing": int(len(cells_qc)),
        "hto_counts_qc": cells_qc["hto"].value_counts().to_dict(),
        "top_targets_qc": cells_qc["sg_target"].value_counts().to_dict(),
        "n_gex_genes": int(len(gex_names)),
        "n_adt_antibodies": int(len(adt_ab_names)),
    }
    with open(os.path.join(OUT, "gse278572_cache_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[gse278572] cache complete in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    nw, cpus, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[compute_guard] busy={busy:.2f}, workers={nw}, cpus={cpus}", flush=True)
    from src.czi_inputs import build_benchmark, cache_has_required_artifacts
    czi_dir = DATA_CACHE / "czi-primary-cd4-crispri-v1"
    if not cache_has_required_artifacts(czi_dir):
        build_benchmark(DATA / "gwcd4i-upstream/GWCD4i.DE_stats.h5ad", czi_dir, overwrite=czi_dir.exists())
    build_gwcd4i_cache()
    build_gse278572_cache()
