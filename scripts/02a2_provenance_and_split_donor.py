#!/usr/bin/env python3
"""Audit R1 extensions for Pillar 1:
1. Export complete 9,853-human-gene discovery summary CSV (excluding PuroR transgene)
   and report exact human-only vs PuroR counts + composite-null directional IUT & practical magnitude filters.
2. Reconcile 48 h MED12 guide provenance (MED12-1 vs MED12-2, 186 vs 191 cells) and export
   a complete donor-by-assay-by-lane-by-guide provenance table separating the 3 source studies.
3. Run 2-discovery-donor -> 2-held-out-donor split-donor 36 -> 20 -> 10 -> 6 panel selection check.
"""
import importlib.util
import json
import os
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA_CACHE, RESULTS, TABLES, ensure_dirs  # noqa: E402
ensure_dirs()

_spec_02a = importlib.util.spec_from_file_location("_mod_02a", PKG_ROOT / "scripts/02a_calibrated_census.py")
_mod_02a = importlib.util.module_from_spec(_spec_02a)
_spec_02a.loader.exec_module(_mod_02a)
ACTIVE_6 = _mod_02a.ACTIVE_6
MEDIATOR_ALL = _mod_02a.MEDIATOR_ALL
SAGA_ALL = _mod_02a.SAGA_ALL
bh_fdr = _mod_02a.bh_fdr

CACHE = str(DATA_CACHE)
OUT_DIR = str(RESULTS)
PAPER_TABLES = str(TABLES)


def export_9853_human_summary() -> dict:
    gw_path = os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv")
    gw = pd.read_csv(gw_path, sep="\t")
    n_total = len(gw)
    puror_row = gw[gw["gene"] == "PuroR"]
    gw_hum = gw[gw["gene"] != "PuroR"].copy()
    n_human = len(gw_hum)

    # Recompute BH-FDR on human-only 9,853 genes for exact human-only accounting
    gw_hum["fdr_iut_p2n_human"] = bh_fdr(gw_hum["p_iut_p2n"].to_numpy())
    gw_hum["fdr_iut_n2p_human"] = bh_fdr(gw_hum["p_iut_n2p"].to_numpy())
    gw_hum["in_strict_p2n_72"] = (gw_hum["npos_lo_dm"] == 6) & (gw_hum["npos_hi_dm"] == 0)
    gw_hum["in_strict_n2p_42"] = (gw_hum["npos_lo_dm"] == 0) & (gw_hum["npos_hi_dm"] == 6)
    gw_hum["practical_p2n_panel05"] = gw_hum["in_strict_p2n_72"] & (gw_hum["min_abs_panel_dm"] >= 0.05)
    gw_hum["practical_n2p_panel05"] = gw_hum["in_strict_n2p_42"] & (gw_hum["min_abs_panel_dm"] >= 0.05)
    gw_hum["practical_p2n_sub02"] = gw_hum["in_strict_p2n_72"] & (gw_hum["min_abs_subunit_dm"] >= 0.02)
    gw_hum["practical_n2p_sub02"] = gw_hum["in_strict_n2p_42"] & (gw_hum["min_abs_subunit_dm"] >= 0.02)

    out_csv = os.path.join(OUT_DIR, "exp01_discovery_9853_human_summary.csv")
    gw_hum.to_csv(out_csv, index=False)

    # Also check 8h universe PuroR
    gw_8h = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim8hr.tsv"), sep="\t")
    n_8h_total = len(gw_8h)
    n_8h_human = int((gw_8h["gene"] != "PuroR").sum())

    res = {
        "n_48h_total_features": int(n_total),
        "n_48h_human_genes": int(n_human),
        "n_8h_total_features": int(n_8h_total),
        "n_8h_human_genes": int(n_8h_human),
        "puror_48h": puror_row[["gene", "sgnE_lo_dm", "sgnE_hi_dm", "z_lo_dm", "z_hi_dm", "npos_lo_dm", "npos_hi_dm", "fdr_pos_to_neg", "fdr_neg_to_pos"]].to_dict(orient="records"),
        "strict_p2n_human": int(gw_hum["in_strict_p2n_72"].sum()),
        "strict_n2p_human": int(gw_hum["in_strict_n2p_42"].sum()),
        "fdr_p2n_human": int(gw_hum["fdr_pos_to_neg"].sum()),
        "fdr_n2p_human": int(gw_hum["fdr_neg_to_pos"].sum()),
        "iut_composite_fdr05_p2n_human": int((gw_hum["fdr_iut_p2n_human"] < 0.05).sum()),
        "iut_composite_fdr05_n2p_human": int((gw_hum["fdr_iut_n2p_human"] < 0.05).sum()),
        "iut_composite_fdr05_p2n_strict72_overlap": int(((gw_hum["fdr_iut_p2n_human"] < 0.05) & gw_hum["in_strict_p2n_72"]).sum()),
        "iut_composite_fdr05_n2p_strict42_overlap": int(((gw_hum["fdr_iut_n2p_human"] < 0.05) & gw_hum["in_strict_n2p_42"]).sum()),
        "practical_p2n_panel05": int(gw_hum["practical_p2n_panel05"].sum()),
        "practical_n2p_panel05": int(gw_hum["practical_n2p_panel05"].sum()),
        "practical_p2n_sub02": int(gw_hum["practical_p2n_sub02"].sum()),
        "practical_n2p_sub02": int(gw_hum["practical_n2p_sub02"].sum()),
    }
    print("[exp01b] 9,853 human summary:", json.dumps({k: v for k, v in res.items() if k != "puror_48h"}, indent=2))
    return res


def export_provenance_table() -> dict:
    rows = []
    # 1. Zhu 2026 GSE314342 (GWCD4i) from gw_meta.tsv
    meta = pd.read_csv(os.path.join(CACHE, "gw_meta.tsv"), sep="\t")
    qc = pd.read_csv(os.path.join(OUT_DIR, "exp01_subunit_qc_ledger.tsv"), sep="\t")
    keep_grps = set(["NTC"] + ACTIVE_6 + ["CDK8", "MED15", "MED23", "USP22", "ATXN7L3"])
    sub = meta[meta["grp"].isin(keep_grps)].copy()
    for (cond, donor, run_id, grp, guide_id), g in sub.groupby(["cond", "donor", "run_id", "grp", "guide_id"]):
        rows.append({
            "source_study": "Zhu_2026",
            "superseries": "GSE314342",
            "accession": "GSE314342",
            "assay": "GWCD4i_PerturbSeq_scRNA",
            "lineage": "CD4_T_total",
            "condition": cond,
            "donor_id": donor,
            "lane_or_run": run_id,
            "perturbation": grp,
            "guide_id": guide_id,
            "n_cells": int(g["n_cells"].sum()),
            "notes": "Stim48hr MED12-1 has 22 cells (CE0006864=17, CE0010866=5) and MED12-2 has 164 cells (186 post-QC total vs 191 upstream by_guide.h5mu pre-filter; only MED12-2 passes per-guide DE filter in Stim48hr)" if (grp == "MED12" and cond == "Stim48hr") else "",
        })

    # 2. Arce 2025 GSE271090 -> GSE276096 Cas9 bulk RNA-seq (3 donors)
    m276 = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_sample_meta.tsv"), sep="\t")
    for r in m276.itertuples():
        rows.append({
            "source_study": "Arce_2025",
            "superseries": "GSE271090",
            "accession": "GSE276096",
            "assay": "Cas9_KO_bulk_RNAseq",
            "lineage": r.cell_type,
            "condition": r.state,
            "donor_id": str(r.donor),
            "lane_or_run": str(r.sample),
            "perturbation": r.ko,
            "guide_id": f"{r.ko}_RNP",
            "n_cells": np.nan,
            "notes": "3 independent human donors; paired within-donor Teff/Treg",
        })

    # 3. Arce 2025 GSE271090 -> GSE278572 Perturb-CITE-seq (2 pooled donors x 8 lanes)
    c278 = pd.read_parquet(os.path.join(CACHE, "gse278572_cells_qc.parquet"))
    for (hto, lane, sg_target), g in c278.groupby(["hto", "lane", "sg_target"]):
        if sg_target in ("Non-Targeting", "MED12", "MED11", "MED24", "TAF5L", "USP22", "ATXN7L3", "KLF2", "IRF4", "BATF", "STAT5B"):
            rows.append({
                "source_study": "Arce_2025",
                "superseries": "GSE271090",
                "accession": "GSE278572",
                "assay": "PerturbCITEseq_scRNA_ADT",
                "lineage": "Teff" if "Teff" in hto else "Treg",
                "condition": "Resting" if "Resting" in hto else "Stimulated_48h",
                "donor_id": "2_pooled_donors",
                "lane_or_run": f"lane_{lane}",
                "perturbation": sg_target,
                "guide_id": f"{sg_target}_pool",
                "n_cells": int(len(g)),
                "notes": "2 human donors pooled prior to 10x capture across 8 technical lanes; 48 h restimulation",
            })

    # 4. Arce 2025 GSE271090 -> GSE244035 H3K27ac ChIP-seq + Functional 4-donor assays
    rows.append({
        "source_study": "Arce_2025",
        "superseries": "GSE271090",
        "accession": "GSE244035",
        "assay": "H3K27ac_CUTnTag_ChIP",
        "lineage": "CD4_Teff",
        "condition": "Resting_and_Stimulated",
        "donor_id": "Arce_ChIP_donors",
        "lane_or_run": "merged_peaks",
        "perturbation": "MED12,TAF5L,AAVS1",
        "guide_id": "RNP",
        "n_cells": np.nan,
        "notes": "Mapped peaks, nearest TSS <= 100 kb, shared AAVS1 reference",
    })
    rows.append({
        "source_study": "Arce_2025",
        "superseries": "GSE271090",
        "accession": "Arce_2025_SourceData",
        "assay": "Functional_AICD_and_Cytokine",
        "lineage": "CD4_Teff",
        "condition": "Restimulated",
        "donor_id": "4_donors_x_2_guides",
        "lane_or_run": "8_wells_nested_in_4_donors",
        "perturbation": "MED12_vs_AAVS1",
        "guide_id": "2_guides_per_donor",
        "n_cells": np.nan,
        "notes": "Donor-paired n=4 (AICD P=0.018) vs guide-well Welch n=8 (P=0.00032)",
    })

    # 5. Yang 2020 GSE138767 unperturbed activation time course
    rows.append({
        "source_study": "Yang_2020",
        "superseries": "GSE138767",
        "accession": "GSE138767",
        "assay": "Unperturbed_Activation_TimeCourse",
        "lineage": "CD4_T_naive_memory",
        "condition": "0h_2h_4h_6h_12h_24h_48h_72h",
        "donor_id": "Yang_donors",
        "lane_or_run": "time_course",
        "perturbation": "None_unperturbed",
        "guide_id": "None",
        "n_cells": np.nan,
        "notes": "Unperturbed physiological activation reference (not a coactivator perturbation)",
    })

    df_prov = pd.DataFrame(rows)
    df_prov.to_csv(os.path.join(OUT_DIR, "exp01_donor_assay_lane_guide_provenance.tsv"), sep="\t", index=False)
    df_prov.to_csv(os.path.join(PAPER_TABLES, "Table_S5_Donor_Assay_Provenance.tsv"), sep="\t", index=False)
    print(f"[exp01b] Exported provenance table: {len(df_prov)} rows across {df_prov['source_study'].nunique()} source studies")
    return {"n_provenance_rows": int(len(df_prov)), "source_studies": sorted(df_prov["source_study"].unique().tolist())}


def split_donor_selection_check() -> dict:
    """Test 2-discovery-donor -> 2-held-out-donor 36 -> 20 -> 10 -> 6 panel selection."""
    X = np.load(os.path.join(CACHE, "gw_cpm.npy"), mmap_mode="r")
    gn = np.load(os.path.join(CACHE, "gw_genes.npy"), allow_pickle=True).astype(str)
    meta = pd.read_csv(os.path.join(CACHE, "gw_meta.tsv"), sep="\t")
    qc = pd.read_csv(os.path.join(OUT_DIR, "exp01_subunit_qc_ledger.tsv"), sep="\t")
    # 20 QC-passing subunits from the 36 Mediator+SAGA candidates
    qc_pass_20 = qc[qc["passes_intrinsic_qc"]]["subunit"].tolist()

    grp = meta["grp"].to_numpy()
    cnd = meta["cond"].to_numpy()
    dnr = meta["donor"].to_numpy()
    donors = sorted(meta["donor"].unique().tolist())

    # Expressed human genes (same filter as exp01, excluding PuroR)
    ref_r = X[(grp == "NTC") & (cnd == "Rest")].mean(axis=0)
    ref_48 = X[(grp == "NTC") & (cnd == "Stim48hr")].mean(axis=0)
    expr_mask = ((ref_r >= 5.0) | (ref_48 >= 5.0)) & (gn != "PuroR")
    X_e = X[:, expr_mask].astype(np.float64)

    def donor_panel_effects(d_list, subs):
        # Returns E_lo (n_sub, n_expr), E_hi (n_sub, n_expr) averaged across d_list
        E_lo = np.zeros((len(subs), X_e.shape[1]))
        E_hi = np.zeros((len(subs), X_e.shape[1]))
        for si, s in enumerate(subs):
            lo_d, hi_d = [], []
            for d in d_list:
                mr_nt = (grp == "NTC") & (cnd == "Rest") & (dnr == d)
                ms_nt = (grp == "NTC") & (cnd == "Stim48hr") & (dnr == d)
                mr_s = (grp == s) & (cnd == "Rest") & (dnr == d)
                ms_s = (grp == s) & (cnd == "Stim48hr") & (dnr == d)
                if mr_s.any() and mr_nt.any():
                    lo_d.append(np.log2((X_e[mr_s].mean(axis=0) + 1.0) / (X_e[mr_nt].mean(axis=0) + 1.0)))
                if ms_s.any() and ms_nt.any():
                    hi_d.append(np.log2((X_e[ms_s].mean(axis=0) + 1.0) / (X_e[ms_nt].mean(axis=0) + 1.0)))
            E_lo[si] = np.mean(lo_d, axis=0)
            E_hi[si] = np.mean(hi_d, axis=0)
        return E_lo, E_hi

    split_results = []
    for disc_d in combinations(donors, 2):
        held_d = tuple(d for d in donors if d not in disc_d)
        E_lo_d, E_hi_d = donor_panel_effects(disc_d, qc_pass_20)
        # Activity gate on discovery donors: top 10 by geometric mean of 99th-percentile |LFC| across Rest & Stim48hr
        act_scores = {}
        rev_scores = {}
        for si, s in enumerate(qc_pass_20):
            q_lo = float(np.quantile(np.abs(E_lo_d[si]), 0.99))
            q_hi = float(np.quantile(np.abs(E_hi_d[si]), 0.99))
            act_scores[s] = np.sqrt(q_lo * q_hi)
            # Reversal index on discovery donors: negative correlation between Rest and Stim48hr LFC across top-200 active genes
            top_g = np.argsort(np.abs(E_lo_d[si]) + np.abs(E_hi_d[si]))[-200:]
            rev_scores[s] = float(np.corrcoef(E_lo_d[si, top_g], E_hi_d[si, top_g])[0, 1])

        top10 = sorted(qc_pass_20, key=lambda s: act_scores[s], reverse=True)[:10]
        # Top 6 reversing (most negative rest-vs-stim correlation) among top10
        top6_disc = sorted(top10, key=lambda s: rev_scores[s])[:6]
        overlap_active6 = len(set(top6_disc) & set(ACTIVE_6))

        # Evaluate ACTIVE_6 (and top6_disc) on held-out donors
        E_lo_h, E_hi_h = donor_panel_effects(held_d, ACTIVE_6)
        delta_d = (E_hi_d[[qc_pass_20.index(s) for s in ACTIVE_6]] - E_lo_d[[qc_pass_20.index(s) for s in ACTIVE_6]]).mean(axis=0)
        delta_h = (E_hi_h - E_lo_h).mean(axis=0)
        r_delta = float(np.corrcoef(delta_d, delta_h)[0, 1])
        npos_lo_h = (E_lo_h > 0).sum(axis=0)
        npos_hi_h = (E_hi_h > 0).sum(axis=0)
        k_p2n_h = int(((npos_lo_h == 6) & (npos_hi_h == 0)).sum())
        k_n2p_h = int(((npos_lo_h == 0) & (npos_hi_h == 6)).sum())

        split_results.append({
            "discovery_donors": ",".join(disc_d),
            "held_out_donors": ",".join(held_d),
            "top10_overlap_with_declared10": len(set(top10) & set(ACTIVE_6 + ["MED15", "MED23", "USP22", "ATXN7L3"])),
            "top6_disc": top6_disc,
            "top6_overlap_with_ACTIVE6": overlap_active6,
            "held_out_ACTIVE6_strict_p2n": k_p2n_h,
            "held_out_ACTIVE6_strict_n2p": k_n2p_h,
            "disc_vs_held_delta_pearson": r_delta,
        })
    print("[exp01b] Split-donor 2v2 selection check:", json.dumps(split_results, indent=2))
    return {"splits": split_results}


def main() -> None:
    hum = export_9853_human_summary()
    prov = export_provenance_table()
    splits = split_donor_selection_check()
    out = {"human_9853_summary": hum, "provenance": prov, "split_donor_selection": splits}
    with open(os.path.join(OUT_DIR, "exp01b_audit_r1_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("[exp01b] Saved exp01b_audit_r1_summary.json")


if __name__ == "__main__":
    main()
