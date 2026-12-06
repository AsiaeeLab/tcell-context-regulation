"""Pytest verification suite for Audit Round 1 derived tables and reproducibility invariants."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, RESULTS, TABLES as TABLES_DIR, resolve_first  # noqa: E402

DERIVED = DATA / "derived"


def _tab(name: str) -> Path:
    return resolve_first(TABLES_DIR / name, DERIVED / name)


def _res(name: str) -> Path:
    return resolve_first(RESULTS / name, DERIVED / name)


def test_table_s1_complete_census():
    s1 = pd.read_csv(_tab("Table_S1_Reversing_Loci_Master.tsv"), sep="\t")
    assert len(s1) == 304
    assert int(s1["in_strict_active6"].sum()) == 72
    assert int(s1["in_strict_active6_n2p"].sum()) == 42
    assert int(s1["in_strict_25_hist7"].sum()) == 25
    assert int(s1["fdr_pos_to_neg"].sum()) == 151
    assert int(s1["fdr_neg_to_pos"].sum()) == 114
    assert "PuroR" not in set(s1.loc[s1["in_strict_active6"] | s1["in_strict_active6_n2p"], "gene"])
    assert {"p_iut_p2n", "fdr_iut_p2n", "p_iut_n2p", "fdr_iut_n2p"}.issubset(s1.columns)


def test_9853_human_discovery_csv():
    df = pd.read_csv(_res("exp01_discovery_9853_human_summary.csv"))
    assert len(df) == 9853
    assert "PuroR" not in set(df["gene"])
    assert int(df["in_strict_p2n_72"].sum()) == 72
    assert int(df["in_strict_n2p_42"].sum()) == 42


def test_table_s2_72set_and_identities():
    s2 = pd.read_csv(_tab("Table_S2_MultiCohort_Replication.tsv"), sep="\t")
    for prefix in ("strict25", "strict72", "fdr_p2n"):
        assert f"mean_delta_{prefix}" in s2.columns
        diff = s2[f"mean_stim_{prefix}"] - s2[f"mean_rest_{prefix}"] - s2[f"mean_delta_{prefix}"]
        assert np.nanmax(np.abs(diff)) < 1e-12


def test_table_s3_nested_oof_ess_and_lag3():
    s3 = pd.read_csv(_tab("Table_S3_State_Decomposition.tsv"), sep="\t")
    assert s3.groupby("activation_score").size().to_dict() == {"RNA": 252, "ADT": 252}
    assert (s3["ess_pert"] > 0).all() and (s3["ess_nt"] > 0).all()
    assert s3["smd_act_after_ow"].abs().max() < 0.03
    ident = s3["within_state_ow_effect"] + s3["compositional_shift"] - s3["total_effect"]
    assert np.max(np.abs(ident)) < 1e-12
    lag3 = s3[(s3["sg_target"] == "MED12") & (s3["hto"] == "Stimulated_Teff") & (s3["layer"] == "RNA") & (s3["feature"] == "LAG3")]
    assert len(lag3) == 2
    assert lag3["total_effect"].iloc[0] > 0.2 and lag3["within_state_ow_effect"].iloc[0] > 0.2


def test_provenance_and_external_enrichment():
    prov = pd.read_csv(_tab("Table_S5_Donor_Assay_Provenance.tsv"), sep="\t")
    assert set(prov["source_study"].unique()) == {"Zhu_2026", "Arce_2025", "Yang_2020"}
    cur16 = pd.read_csv(_res("exp06_curated_16_panel_provenance.tsv"), sep="\t")
    assert len(cur16) == 16
    ext = pd.read_csv(_res("exp06_external_geneset_enrichment.tsv"), sep="\t")
    assert {"MSigDB_Hallmark_2020", "Reactome_2022", "GWAS_Catalog_2023"}.issubset(set(ext["library"]))
