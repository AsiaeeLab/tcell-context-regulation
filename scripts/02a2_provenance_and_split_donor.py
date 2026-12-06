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
    from pathlib import Path
    empirical = pd.read_csv(Path(OUT_DIR) / "exp01_empirical_directional_genes.tsv", sep="\t")
    gw_hum = gw_hum.merge(empirical, on="gene", validate="one_to_one")
    gw_hum.to_csv(out_csv, index=False)

    # Also check 8h universe PuroR
    gw_8h = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim8hr.tsv"), sep="\t")
    n_8h_total = len(gw_8h)
    n_8h_human = int((gw_8h["gene"] != "PuroR").sum())

    res = {
        "calibrated_n2p_human": int(((gw_hum.z_lo_dm < -2) & (gw_hum.z_hi_dm > 2)).sum()),
        "gaussian_iut_tail_model": "Normal one-sided tails of sham-standardized effects",
        "empirical_iut": pd.read_csv(Path(OUT_DIR) / "exp01_empirical_directional_summary.tsv", sep="\t").to_dict(orient="records"),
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
    for (hto, lane, target, guide), g in c278.groupby(["hto", "lane", "sg_target", "feature_call"]):
        rows.append(dict(source_study="Arce_2025", superseries="GSE271090", accession="GSE278572",
                         assay="PerturbCITEseq_scRNA_ADT", lineage=hto.split("_")[1],
                         condition=hto.split("_")[0], donor_id="2_pooled_donors", lane_or_run=f"lane_{lane}",
                         perturbation=target, guide_id=guide, n_cells=len(g),
                         notes="Two pooled donors in eight technical lanes; stimulated samples at 48 h."))

    from src.paths import DATA
    GSE138_MAT = DATA / "gse138767/GSE138767_combined_RNA-seq_counts.csv.gz"
    GSE244_MAT = DATA / "gse244035/GSE244035_Peak_matrix_total_samples_cutnrun_raw_H3K27ac_combined_peaks_total_5000.csv.gz"
    ARCE_SUPPL = DATA / "arce-suppl"
    for sample in pd.read_csv(GSE244_MAT, nrows=0):
        if "-KO-H3k27ac-" in sample:
            donor, lineage, state, ko, _, _, batch = sample.split("-")
            rows.append(dict(source_study="Arce_2025", superseries="GSE271090", accession="GSE244035",
                             assay="H3K27ac_CUT_and_RUN", lineage=lineage, condition=state, donor_id=donor,
                             lane_or_run=batch, perturbation=ko, guide_id="RNP", n_cells=np.nan, notes=sample))
    flow = pd.read_excel(os.path.join(ARCE_SUPPL, "41586_2024_8314_MOESM16_ESM.xlsx"),
                         sheet_name="Extended_fig9e_IL2RA_SEL120-34A")
    for (donor, lineage, time, arm), group in flow.groupby(["Donor", "Cell Type", "Time", "Gene"]):
        rows.append(dict(source_study="Arce_2025", superseries="GSE271090", accession="Arce_2025_SourceData",
                         assay="CD25_flow_MFI", lineage=lineage, condition=f"{time}h", donor_id=donor,
                         lane_or_run="Extended_fig9e", perturbation=arm, guide_id=",".join(group.sgrna.dropna().astype(str).unique()),
                         n_cells=np.nan, notes="Within-arm controls; knockout and inhibitor comparisons use disjoint donors."))
    s12 = os.path.join(os.path.dirname(ARCE_SUPPL), "arce-moesm3-unzipped", "2023-10-17819C-s3",
                       "2023-10-17819C-S12_Cytokine_luminex_results.xlsx")
    lum = pd.read_excel(s12)
    for (lineage, state, donor, ko, guide), arm in lum.groupby(["Cell_Type", "condition", "Donor", "KO", "guide"]):
        rows.append(dict(source_study="Arce_2025", superseries="GSE271090", accession="Arce_2025_SourceData",
                         assay="Luminex_cytokines", lineage=lineage, condition=state, donor_id=str(donor),
                         lane_or_run="S12", perturbation=ko, guide_id=guide, n_cells=np.nan,
                         notes=f"{arm.Cytokine.nunique()} measured analytes"))
    aicd = pd.read_excel(os.path.join(ARCE_SUPPL, "41586_2024_8314_MOESM8_ESM.xlsx"),
                         sheet_name="Main_fig6b_AICD_apoptosis")
    for donor, time, dose, ko, guide, stim in aicd[["Donor", "Time", "Dose", "Gene", "sgrna", "Stim"]].itertuples(index=False, name=None):
        rows.append(dict(source_study="Arce_2025", superseries="GSE271090", accession="Arce_2025_SourceData",
                         assay="AICD_flow", lineage="Teff", condition=f"{time}h_dose_{dose:g}", donor_id=donor,
                         lane_or_run="Main_fig6b_AICD_apoptosis", perturbation=ko, guide_id=guide, n_cells=np.nan,
                         notes=f"{stim}; paired caspase percent and live count from same well"))

    # 5. Yang 2020 GSE138767 unperturbed activation time course
    header = pd.read_csv(GSE138_MAT, nrows=0)
    time_labels = {"T0": "0h", "T20": "20min", "T1H": "1h", "T2H": "2h", "T4H": "4h", "T24H": "24h"}
    samples = [c for c in header if "_RNA_" in c]
    assert {c.split("_")[0] for c in samples} == set(time_labels)
    for sample in samples:
        timepoint, _, pool = sample.split("_")
        rows.append(dict(source_study="Yang_2020", superseries="GSE138767", accession="GSE138767",
                         assay="Unperturbed_Activation_TimeCourse", lineage="Primary_CD4_T",
                         condition=time_labels[timepoint], donor_id="pooled_donors", lane_or_run=pool,
                         perturbation="None_unperturbed", guide_id="None", n_cells=np.nan, notes=sample))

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
            E_lo[si] = np.mean(lo_d, axis=0) if lo_d else np.nan
            E_hi[si] = np.mean(hi_d, axis=0) if hi_d else np.nan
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

        def calls(lo, hi):
            return ((lo > 0).all(axis=0) & (hi < 0).all(axis=0),
                    (lo < 0).all(axis=0) & (hi > 0).all(axis=0))

        overlaps = {}
        for label, panel in (("fixed", ACTIVE_6), ("selected", top6_disc)):
            ix = [qc_pass_20.index(s) for s in panel]
            discovery = calls(E_lo_d[ix], E_hi_d[ix])
            heldout = calls(*donor_panel_effects(held_d, panel))
            for tag, disc, held in zip(("p2n", "n2p"), discovery, heldout):
                overlaps[f"{label}_discovery_{tag}"] = int(disc.sum())
                overlaps[f"{label}_heldout_{tag}"] = int(held.sum())
                overlaps[f"{label}_overlap_{tag}"] = int((disc & held).sum())
                overlaps[f"{label}_overlap_genes_{tag}"] = ",".join(sorted(gn[expr_mask][disc & held]))
        split_results.append({
            **overlaps,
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
    pd.DataFrame(split_results).assign(top6_disc=[",".join(r["top6_disc"]) for r in split_results]).to_csv(
        os.path.join(OUT_DIR, "exp01b_split_donor_validation.tsv"), sep="\t", index=False)
    return {"splits": split_results}


def main() -> None:
    hum = export_9853_human_summary()
    from empirical_directional import panel_search_controls
    panel_search_controls(CACHE, OUT_DIR, ACTIVE_6)
    prov = export_provenance_table()
    splits = split_donor_selection_check()
    out = {"human_9853_summary": hum, "provenance": prov, "split_donor_selection": splits}
    with open(os.path.join(OUT_DIR, "exp01b_audit_r1_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("[exp01b] Saved exp01b_audit_r1_summary.json")


if __name__ == "__main__":
    main()
