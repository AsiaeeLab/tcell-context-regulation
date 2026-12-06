#!/usr/bin/env python3
"""Build an analysis-ready aggregate CZI primary-CD4 CRISPRi benchmark.

The source object contains differential-expression statistics rather than cell
matrices.  Target eligibility is therefore frozen solely from perturbation and
measurement quality: complete conditions, significant on-target knockdown,
adequate target-cell counts, detectable target expression, and absence of the
published neighboring/distal off-target flags.  Downstream response magnitude
is deliberately not used for target selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import pandas as pd


SCHEMA_VERSION = "1.0.0"
EXPECTED_CONDITIONS = ("Rest", "Stim8hr", "Stim48hr")
MATRIX_LAYERS = ("log_fc", "adj_p_value", "lfcSE")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def decode(value: object) -> object:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path, root: Path) -> dict[str, object]:
    return {
        "path": str(path.relative_to(root)),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def read_encoded_column(node: h5py.Dataset | h5py.Group) -> np.ndarray:
    if isinstance(node, h5py.Dataset):
        values = node[:]
        if values.dtype.kind in {"S", "O", "U"}:
            return np.asarray([decode(value) for value in values], dtype=object)
        return values
    if "codes" in node and "categories" in node:
        codes = node["codes"][:].astype(int)
        categories = np.asarray(
            [decode(value) for value in node["categories"][:]], dtype=object
        )
        return np.asarray(
            [categories[code] if code >= 0 else None for code in codes], dtype=object
        )
    raise ValueError(f"Unsupported H5AD encoding at {node.name}")


def read_h5ad_dataframe(handle: h5py.File, key: str) -> pd.DataFrame:
    group = handle[key]
    order = [decode(value) for value in group.attrs.get("column-order", [])]
    index_name = decode(group.attrs.get("_index", "_index"))
    columns = [index_name, *[column for column in order if column != index_name]]
    missing = [column for column in columns if column not in group]
    if missing:
        raise ValueError(f"Missing {key} columns: {missing}")
    frame = pd.DataFrame({column: read_encoded_column(group[column]) for column in columns})
    if key == "obs" and index_name != "index":
        frame = frame.rename(columns={index_name: "index"})
    return frame


def freeze_target_eligibility(
    observations: pd.DataFrame,
    conditions: Sequence[str] = EXPECTED_CONDITIONS,
    minimum_target_cells: int = 100,
) -> pd.DataFrame:
    """Aggregate quality-only target criteria across all required conditions."""
    required = {
        "target_contrast",
        "target_contrast_gene_name",
        "culture_condition",
        "ontarget_significant",
        "low_target_gex",
        "neighboring_gene_KD",
        "distal_offtarget_flag",
        "n_cells_target",
    }
    missing = sorted(required - set(observations.columns))
    if missing:
        raise ValueError(f"Observation metadata missing target-QC columns: {missing}")
    if observations.duplicated(["target_contrast", "culture_condition"]).any():
        raise ValueError("Target-condition rows are not unique")

    expected = set(conditions)
    rows: list[dict[str, object]] = []
    for target, frame in observations.groupby("target_contrast", sort=True, observed=True):
        present = set(frame["culture_condition"].dropna().astype(str))
        names = frame["target_contrast_gene_name"].dropna().astype(str).unique()
        if len(names) != 1:
            raise ValueError(f"Target {target} has inconsistent gene names: {names.tolist()}")
        complete = present == expected and len(frame) == len(expected)
        on_target_all = complete and bool(frame["ontarget_significant"].astype(bool).all())
        target_expression_ok = complete and not bool(frame["low_target_gex"].astype(bool).any())
        no_neighboring = complete and not bool(frame["neighboring_gene_KD"].astype(bool).any())
        no_distal = complete and not bool(frame["distal_offtarget_flag"].astype(bool).any())
        cell_count_ok = complete and bool(
            (pd.to_numeric(frame["n_cells_target"]) >= minimum_target_cells).all()
        )
        primary = all(
            [complete, on_target_all, target_expression_ok, no_neighboring, no_distal, cell_count_ok]
        )
        rows.append(
            {
                "target_ensembl_gene_id": str(target),
                "target_gene_symbol": names[0],
                "conditions_present": ",".join(sorted(present)),
                "n_conditions": len(present),
                "complete_three_conditions": complete,
                "ontarget_significant_all_conditions": on_target_all,
                "target_expression_adequate_all_conditions": target_expression_ok,
                "no_neighboring_gene_kd_all_conditions": no_neighboring,
                "no_distal_offtarget_all_conditions": no_distal,
                "minimum_target_cells": float(pd.to_numeric(frame["n_cells_target"]).min()),
                "minimum_target_cells_pass": cell_count_ok,
                "primary_panel": primary,
                "selection_uses_downstream_effect_magnitude": False,
            }
        )
    return pd.DataFrame(rows).sort_values("target_ensembl_gene_id").reset_index(drop=True)


def write_selected_dense_layers(
    source: h5py.File,
    destination_path: Path,
    selected_rows: np.ndarray,
    n_genes: int,
    layers: Sequence[str] = MATRIX_LAYERS,
    source_block_rows: int = 128,
) -> dict[str, dict[str, object]]:
    """Copy selected rows by scanning source blocks, bounding working memory."""
    selected_rows = np.asarray(selected_rows, dtype=np.int64)
    if len(selected_rows) == 0 or np.any(np.diff(selected_rows) <= 0):
        raise ValueError("Selected row indices must be nonempty, unique, and increasing")
    source_n_rows = source[f"layers/{layers[0]}"].shape[0]
    selected_mask = np.zeros(source_n_rows, dtype=bool)
    selected_mask[selected_rows] = True
    output_position = 0
    metadata: dict[str, dict[str, object]] = {}

    with h5py.File(destination_path, "w") as output:
        output.attrs["schema_version"] = SCHEMA_VERSION
        output.attrs["axis_0"] = "eligible target-condition observation"
        output.attrs["axis_1"] = "response gene"
        output.attrs["selection_uses_downstream_effect_magnitude"] = False
        output.create_dataset("source_row_index", data=selected_rows, compression="gzip", shuffle=True)
        output_layers = output.create_group("layers")
        datasets: dict[str, h5py.Dataset] = {}
        for layer in layers:
            key = f"layers/{layer}"
            if key not in source:
                raise ValueError(f"Missing source layer: {layer}")
            source_dataset = source[key]
            if source_dataset.shape != (source_n_rows, n_genes):
                raise ValueError(f"Unexpected shape for {layer}: {source_dataset.shape}")
            datasets[layer] = output_layers.create_dataset(
                layer,
                shape=(len(selected_rows), n_genes),
                dtype=source_dataset.dtype,
                chunks=(min(16, len(selected_rows)), n_genes),
                compression="gzip",
                compression_opts=4,
                shuffle=True,
                fletcher32=True,
            )
            datasets[layer].attrs["source_path"] = f"/{key}"
            metadata[layer] = {
                "dtype": str(source_dataset.dtype),
                "shape": [len(selected_rows), n_genes],
            }

        for start in range(0, source_n_rows, source_block_rows):
            stop = min(start + source_block_rows, source_n_rows)
            keep_local = np.flatnonzero(selected_mask[start:stop])
            if not len(keep_local):
                continue
            source_indices = start + keep_local
            output_slice = slice(output_position, output_position + len(source_indices))
            for layer in layers:
                block = source[f"layers/{layer}"][start:stop, :]
                datasets[layer][output_slice, :] = block[keep_local, :]
            output_position += len(source_indices)
        if output_position != len(selected_rows):
            raise RuntimeError(
                f"Wrote {output_position} selected rows but expected {len(selected_rows)}"
            )
    return metadata


def write_tsv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, sep="\t", index=False, na_rep="")


def build_benchmark(
    source_path: Path,
    output_dir: Path,
    minimum_target_cells: int = 100,
    conditions: Sequence[str] = EXPECTED_CONDITIONS,
    expected_primary_targets: int | None = 5_115,
    overwrite: bool = False,
) -> dict[str, object]:
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory exists; use --overwrite: {output_dir}")
    staging = output_dir.with_name(f".{output_dir.name}.partial-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        with h5py.File(source_path, "r") as source:
            observations = read_h5ad_dataframe(source, "obs")
            response_genes = read_h5ad_dataframe(source, "var").rename(
                columns={
                    "_index": "response_gene_index_label",
                    "gene_ids": "response_ensembl_gene_id",
                    "gene_name": "response_gene_symbol",
                }
            )
            response_genes.insert(0, "response_gene_index", np.arange(len(response_genes)))
            if response_genes["response_ensembl_gene_id"].duplicated().any():
                raise ValueError("Response Ensembl gene identifiers are not unique")

            eligibility = freeze_target_eligibility(
                observations, conditions=conditions, minimum_target_cells=minimum_target_cells
            )
            primary_targets = eligibility.loc[eligibility["primary_panel"]].copy()
            if expected_primary_targets is not None and len(primary_targets) != expected_primary_targets:
                raise ValueError(
                    f"Expected {expected_primary_targets} primary targets, found {len(primary_targets)}"
                )
            eligible_ids = set(primary_targets["target_ensembl_gene_id"])
            selected_mask = observations["target_contrast"].astype(str).isin(eligible_ids).to_numpy()
            selected_rows = np.flatnonzero(selected_mask)
            selected_observations = observations.loc[selected_mask].copy().reset_index(drop=True)
            selected_observations.insert(
                0, "matrix_row_index", np.arange(len(selected_observations), dtype=int)
            )
            selected_observations.insert(1, "source_row_index", selected_rows)
            selected_observations = selected_observations.rename(
                columns={
                    "target_contrast": "target_ensembl_gene_id",
                    "target_contrast_gene_name": "target_gene_symbol",
                }
            )
            if selected_observations.duplicated(
                ["target_ensembl_gene_id", "culture_condition"]
            ).any():
                raise ValueError("Selected target-condition observations are not unique")
            expected_rows = len(primary_targets) * len(conditions)
            if len(selected_observations) != expected_rows:
                raise ValueError(
                    f"Expected {expected_rows} eligible target-condition rows, "
                    f"found {len(selected_observations)}"
                )

            paths = {
                "matrices": staging / "czi-de-matrices.h5",
                "observations": staging / "czi-target-condition-observations.parquet",
                "response_genes": staging / "czi-response-genes.parquet",
                "eligibility": staging / "czi-target-eligibility.tsv",
                "primary_targets": staging / "czi-primary-targets.tsv",
                "qc_summary": staging / "czi-primary-target-qc-summary.tsv",
                "manifest": staging / "czi-benchmark-manifest.tsv",
            }
            matrix_metadata = write_selected_dense_layers(
                source,
                paths["matrices"],
                selected_rows,
                len(response_genes),
            )

        selected_observations.to_parquet(paths["observations"], index=False)
        response_genes.to_parquet(paths["response_genes"], index=False)
        write_tsv(eligibility, paths["eligibility"])
        write_tsv(primary_targets, paths["primary_targets"])
        qc_summary = (
            selected_observations.groupby("culture_condition", observed=True)
            .agg(
                n_targets=("target_ensembl_gene_id", "nunique"),
                minimum_target_cells=("n_cells_target", "min"),
                median_target_cells=("n_cells_target", "median"),
                maximum_target_cells=("n_cells_target", "max"),
                minimum_guides=("n_guides", "min"),
                single_guide_estimates=("single_guide_estimate", "sum"),
            )
            .reset_index()
        )
        write_tsv(qc_summary, paths["qc_summary"])
        manifest = pd.DataFrame(
            [
                {
                    "schema_version": SCHEMA_VERSION,
                    "benchmark_family": "czi-genome-scale-primary-cd4-crispri",
                    "benchmark_role": "primary-held-out-crispri-test",
                    "data_level": "aggregate-differential-expression",
                    "n_primary_targets": len(primary_targets),
                    "n_conditions": len(conditions),
                    "n_target_condition_rows": len(selected_observations),
                    "n_response_genes": len(response_genes),
                    "matrix_layers": ",".join(MATRIX_LAYERS),
                    "minimum_target_cells_per_condition": minimum_target_cells,
                    "target_selection_uses_downstream_effect_magnitude": False,
                    "training_gene_intersection_applied": False,
                }
            ]
        )
        write_tsv(manifest, paths["manifest"])

        artifacts = [artifact_record(path, staging) for path in paths.values()]
        success: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "status": "success",
            "created_at": utc_now(),
            "benchmark_family": "czi-genome-scale-primary-cd4-crispri",
            "dimensions": {
                "primary_targets": len(primary_targets),
                "conditions": len(conditions),
                "target_condition_rows": len(selected_observations),
                "response_genes": len(response_genes),
            },
            "eligibility": {
                "required_conditions": list(conditions),
                "ontarget_significant_all_conditions": True,
                "low_target_expression_allowed": False,
                "neighboring_gene_kd_allowed": False,
                "distal_offtarget_allowed": False,
                "minimum_target_cells_per_condition": minimum_target_cells,
                "uses_downstream_effect_magnitude": False,
                "training_gene_intersection_applied": False,
            },
            "input": {
                "path": str(source_path),
                "size_bytes": source_path.stat().st_size,
                "sha256": file_sha256(source_path),
            },
            "matrix_layers": matrix_metadata,
            "artifacts": artifacts,
            "validation": {
                "unique_target_condition_rows": True,
                "unique_response_ensembl_ids": True,
                "three_conditions_per_target": True,
                "matrix_metadata_row_alignment": True,
                "quality_only_target_selection": True,
            },
        }
        (staging / "_SUCCESS.json").write_text(
            json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        if output_dir.exists():
            # Repair an interrupted or incomplete cache without removing other files.
            for entry in staging.iterdir():
                if entry.name != "_SUCCESS.json":
                    os.replace(entry, output_dir / entry.name)
            os.replace(staging / "_SUCCESS.json", output_dir / "_SUCCESS.json")
            staging.rmdir()
        else:
            os.replace(staging, output_dir)
        return success
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def cache_has_required_artifacts(directory: Path) -> bool:
    """Check the three input files consumed by the trajectory and TF analyses."""
    required = {"czi-de-matrices.h5", "czi-target-condition-observations.parquet",
                "czi-response-genes.parquet"}
    try:
        manifest = json.loads((directory / "_SUCCESS.json").read_text())
        sizes = {row["path"]: row["size_bytes"] for row in manifest["artifacts"]}
        return all((directory / name).stat().st_size == sizes[name] > 0 for name in required)
    except (OSError, ValueError, KeyError, TypeError):
        return False
