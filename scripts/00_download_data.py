#!/usr/bin/env python3
"""Download and verify all public datasets for the CD4+ T cell context-regulation study.

Usage:
    python3 scripts/00_download_data.py --data-dir ./data
    DATA_DIR=./data python3 scripts/00_download_data.py --verify-only

Sources covered:
  1. Zhu et al. (2026) genome-scale primary CD4+ CRISPRi Perturb-seq (GSE314342)
     via public S3 archive (GWCD4i.pseudobulk_merged.h5ad, GWCD4i.DE_stats.by_guide.h5mu,
     gwcd4i-de-stats.h5ad, and supplementary metadata CSVs).
  2. Arce et al. (Nature 2025):
     - GSE276096 (arrayed Cas9 KO bulk RNA-seq counts + SOFT metadata)
     - GSE278572 (multimodal Perturb-CITE-seq MatrixMarket + features/barcodes/guides + SOFT)
     - GSE244035 (H3K27ac CUT&RUN peak matrix + SOFT metadata)
     - Nature supplementary source tables (MOESM3 archive, MOESM8 AICD, MOESM16 RNAPII/SEL120)
  3. Yang et al. (2020) primary CD4+ nuclear RNA-seq kinetics (GSE138767)
  4. Hartman et al. (2026) 10-mer promoter seed annotations (AustinHartman/perturb_seed)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

PKG_ROOT = Path(__file__).resolve().parent.parent
S3_BASE = "https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data"
SPR = "https://static-content.springer.com/esm"

ASSETS = [
    # 1. GSE314342 / Zhu et al. upstream S3 store
    ("gwcd4i-upstream", "DE_stats.suppl_table.csv", f"{S3_BASE}/suppl_tables/DE_stats.suppl_table.csv"),
    ("gwcd4i-upstream", "sample_metadata.suppl_table.csv", f"{S3_BASE}/suppl_tables/sample_metadata.suppl_table.csv"),
    ("gwcd4i-upstream", "sgrna_library_metadata.suppl_table.csv", f"{S3_BASE}/suppl_tables/sgrna_library_metadata.suppl_table.csv"),
    ("gwcd4i-upstream", "data_sharing_readme.md", f"{S3_BASE}/data_sharing_readme.md"),
    ("gwcd4i-upstream", "GWCD4i.pseudobulk_merged.h5ad", f"{S3_BASE}/GWCD4i.pseudobulk_merged.h5ad"),
    ("gwcd4i-upstream", "GWCD4i.DE_stats.by_guide.h5mu", f"{S3_BASE}/GWCD4i.DE_stats.by_guide.h5mu"),
    ("gwcd4i-upstream", "GWCD4i.DE_stats.h5ad", f"{S3_BASE}/GWCD4i.DE_stats.h5ad"),
    # 2. GSE276096 (Arce Cas9 KO RNA-seq)
    ("gse276096", "GSE276096_dedup_counts_all.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276096/suppl/GSE276096_dedup_counts_all.csv.gz"),
    ("gse276096", "GSE276096_family.soft.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276096/soft/GSE276096_family.soft.gz"),
    # 3. GSE278572 (Arce Perturb-CITE-seq)
    ("gse278572", "GSE278572_features.tsv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE278nnn/GSE278572/suppl/GSE278572_features.tsv.gz"),
    ("gse278572", "GSE278572_barcodes.tsv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE278nnn/GSE278572/suppl/GSE278572_barcodes.tsv.gz"),
    ("gse278572", "GSE278572_protospacer_calls_per_cell.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE278nnn/GSE278572/suppl/GSE278572_protospacer_calls_per_cell.csv.gz"),
    ("gse278572", "GSE278572_family.soft.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE278nnn/GSE278572/soft/GSE278572_family.soft.gz"),
    ("gse278572", "GSE278572_matrix.mtx.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE278nnn/GSE278572/suppl/GSE278572_matrix.mtx.gz"),
    # 4. GSE244035 (Arce H3K27ac CUT&RUN)
    ("gse244035", "GSE244035_Peak_matrix_total_samples_cutnrun_raw_H3K27ac_combined_peaks_total_5000.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE244nnn/GSE244035/suppl/GSE244035_Peak_matrix_total_samples_cutnrun_raw_H3K27ac_combined_peaks_total_5000.csv.gz"),
    ("gse244035", "GSE244035_family.soft.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE244nnn/GSE244035/soft/GSE244035_family.soft.gz"),
    # 5. Arce et al. (Nature 2025) supplementary chromatin & functional tables
    ("arce-suppl", "41586_2024_8314_MOESM3_ESM.zip",
     f"{SPR}/art%3A10.1038%2Fs41586-024-08314-y/MediaObjects/41586_2024_8314_MOESM3_ESM.zip"),
    ("arce-suppl", "41586_2024_8314_MOESM8_ESM.xlsx",
     f"{SPR}/art%3A10.1038%2Fs41586-024-08314-y/MediaObjects/41586_2024_8314_MOESM8_ESM.xlsx"),
    ("arce-suppl", "41586_2024_8314_MOESM16_ESM.xlsx",
     f"{SPR}/art%3A10.1038%2Fs41586-024-08314-y/MediaObjects/41586_2024_8314_MOESM16_ESM.xlsx"),
    # 6. GSE138767 (Yang primary CD4+ activation time-course)
    ("gse138767", "GSE138767_combined_RNA-seq_counts.csv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138767/suppl/GSE138767_combined_RNA-seq_counts.csv.gz"),
    ("gse138767", "GSE138767_family.soft.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138767/soft/GSE138767_family.soft.gz"),
    ("gse138767", "GSE138767_bait_fragments.bed.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138767/suppl/GSE138767_bait_fragments.bed.gz"),
    # 7. Hartman et al. (2026) CRISPRi promoter seed annotations
    ("hartman-offtarget", "sgrna_zhu.csv",
     "https://raw.githubusercontent.com/AustinHartman/perturb_seed/main/guide_libraries/sgrna_zhu.csv"),
    ("hartman-offtarget", "tss_map.csv",
     "https://raw.githubusercontent.com/AustinHartman/perturb_seed/main/tss_map.csv"),
    ("hartman-offtarget", "off_target_pipeline_perturb.py",
     "https://raw.githubusercontent.com/AustinHartman/perturb_seed/main/off_target_pipeline_perturb.py"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_gzip(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as g:
            while g.read(1 << 20):
                pass
        return True
    except Exception:
        return False


def download_file(session: requests.Session, url: str, dest: Path, force: bool = False) -> str:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with session.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            part.rename(dest)
            return "downloaded"
        except Exception as exc:
            if attempt == 2:
                return f"FAILED: {exc}"
            time.sleep(3 * (attempt + 1))
    return "FAILED"


def verify_existing(data_dir: Path) -> int:
    missing = 0
    for sub, fname, _ in ASSETS:
        p = data_dir / sub / fname
        if p.exists() and p.stat().st_size > 0:
            print(f"[OK] {sub}/{fname} ({p.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"[MISSING] {sub}/{fname}")
            missing += 1
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(description="Download public GEO/S3/Nature datasets for CD4+ context regulation.")
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", str(PKG_ROOT / "data"))))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    if args.verify_only:
        sys.exit(1 if verify_existing(data_dir) else 0)

    session = requests.Session()
    session.headers.update({"User-Agent": "tcell-context-regulation-downloader/1.0"})
    manifest = {"datasets": {}}
    failed = []
    for sub, fname, url in ASSETS:
        dest = data_dir / sub / fname
        status = download_file(session, url, dest, force=args.force)
        print(f"[{status:10s}] {sub}/{fname}", flush=True)
        if status.startswith("FAILED"):
            failed.append(f"{sub}/{fname}")
        if not status.startswith("FAILED") and fname == "41586_2024_8314_MOESM3_ESM.zip":
            unzip_dir = data_dir / "arce-moesm3-unzipped"
            if not unzip_dir.exists():
                with zipfile.ZipFile(dest) as z:
                    z.extractall(unzip_dir)
        gz_ok = verify_gzip(dest) if (dest.exists() and fname.endswith(".gz")) else None
        manifest["datasets"].setdefault(sub, {})[fname] = {
            "url": url,
            "size_bytes": dest.stat().st_size if dest.exists() else 0,
            "sha256": sha256_file(dest) if dest.exists() else "",
            "gzip_ok": gz_ok,
        }
    out_json = data_dir / "data_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out_json}")
    if failed:
        raise SystemExit("Download failed for " + ", ".join(failed))


if __name__ == "__main__":
    main()
