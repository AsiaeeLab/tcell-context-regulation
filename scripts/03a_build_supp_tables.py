#!/usr/bin/env python3
"""Assemble clean publication-ready Supplementary Tables S1-S4 in TABLES_DIR
directly from RESULTS_DIR outputs (with curated Table S2 combining GSE276096 & GSE278572).
"""
import os
import json
import sys
from pathlib import Path
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import RESULTS, TABLES, ensure_dirs  # noqa: E402
ensure_dirs()

RES = str(RESULTS)
OUT = str(TABLES)


def manuscript_tables():
    """Export numeric cells of the displayed tables from their analysis outputs."""
    census = json.load(open(os.path.join(RES, "exp01_census_summary.json")))
    rules = [
        ("ACTIVE_6", "48", "strict_pos_to_neg_dm_floor_0.00"), ("ACTIVE_6", "48", "strict_neg_to_pos_dm_floor_0.00"),
        ("ACTIVE_6", "48", "calib_pos_to_neg_z_2.0"), ("ACTIVE_6", "48", "calib_neg_to_pos_z_2.0"),
        ("ACTIVE_6", "48", "fdr_pos_to_neg"), ("ACTIVE_6", "48", "fdr_neg_to_pos"),
        ("ACTIVE_6", "48", "state_amplified_neg_deepening"), ("ACTIVE_6", "8", "strict_pos_to_neg_dm_floor_0.00"),
        ("ACTIVE_6", "8", "calib_pos_to_neg_z_2.0"), ("ACTIVE_6", "8", "calib_neg_to_pos_z_2.0"),
        ("HIST_7", "48", "strict_pos_to_neg_pooled_floor_0.00"), ("HIST_7", "48", "strict_pos_to_neg_dm_floor_0.00"),
        ("HIST_7", "48", "strict_neg_to_pos_dm_floor_0.00")]
    rows = []
    for panel, hour, rule in rules:
        arm = f"Rest_vs_Stim{hour}hr"
        data = census["panels"][panel]["arms"][arm]
        genes = pd.read_csv(os.path.join(RES, f"exp01_genomewide_{panel}_{arm}.tsv"), sep="\t")
        if rule.startswith("fdr_"):
            mask = genes[rule]
            null = {}
        else:
            null = data["joint_null_tests"][rule]
            if rule.startswith("calib"):
                sign = 1 if "pos_to_neg" in rule else -1
                mask = (sign * genes.z_lo_dm > 2) & (sign * genes.z_hi_dm < -2)
            elif rule.startswith("state"):
                mask = (genes.z_lo_dm < -2) & (genes.z_hi_dm < -2) & (genes.z_delta_dm < -3)
            else:
                m = census["panels"][panel]["M"]
                lo, hi = ("npos_lo_pool", "npos_hi_pool") if "pooled" in rule else ("npos_lo_dm", "npos_hi_dm")
                mask = ((genes[lo] == m) & (genes[hi] == 0) if "pos_to_neg" in rule else
                        (genes[lo] == 0) & (genes[hi] == m))
            assert int(mask.sum()) == null["K_obs"]
        rows.append(dict(panel=panel, hours=hour, criterion=rule, observed_features=mask.sum(),
                         observed_human=(mask & (genes.gene != "PuroR")).sum(),
                         PuroR=int((mask & (genes.gene == "PuroR")).any()),
                         **{k: null.get(k) for k in ["E_Kb", "q99_Kb", "max_Kb", "P_emp"]}))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "Table_1_Census.tsv"), sep="\t", index=False)

    cas = pd.read_csv(os.path.join(RES, "exp03_gse276096_submodule_summary.tsv"), sep="\t").set_index(["cell_type", "ko"])
    cite = pd.read_csv(os.path.join(RES, "exp03_gse278572_saga_med_set_replication.tsv"), sep="\t").set_index(["cell_type", "coactivator", "gene_set"])
    rows = []
    for ct, ko, gs in ([("Teff", "MED12", s) for s in ("25", "72", "fdr_p2n")] +
                       [("Teff", k, "fdr_p2n") for k in ("MED31", "MED30", "MED11", "MED14", "MED24", "AAVS1_1_vs_3")] +
                       [("Treg", "MED12", "fdr_p2n")]):
        row = cas.loc[ct, ko]
        rows.append(["Cas9", ct, ko, gs, *[row[f"{c}_{gs}"] for c in ("n_tested", "mean_rest", "mean_stim", "mean_int", "p_matched_int")]])
    for ct, ko, gs in ([("Teff", "MED12", s) for s in ("strict_25", "strict_active6", "fdr_p2n")] +
                       [("Teff", "MED11", s) for s in ("strict_25", "strict_active6")] +
                       [("Teff", "MED24", "strict_active6")] +
                       [("Teff", "TAF5L", s) for s in ("strict_25", "strict_active6")] +
                       [("Teff", k, "strict_25") for k in ("USP22", "ATXN7L3")] + [("Treg", "MED12", "fdr_p2n")]):
        row = cite.loc[ct, ko, gs]
        rows.append(["CITE", ct, ko, gs, *row[["n_tested", "mean_rest_lfc", "mean_stim_lfc", "mean_delta", "p_matched_delta_lt"]]])
    t2 = pd.DataFrame(rows, columns=["cohort", "lineage", "perturbation", "set", "n_tested", "rest", "stim", "shift", "p_matched"])
    t2["n_tested"] = t2.n_tested.astype(int)
    t2.to_csv(os.path.join(OUT, "Table_2_Replication.tsv"), sep="\t", index=False)



def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    manuscript_tables()
    # Table S1: Master 287 reversing & signature loci ledger (GWCD4i)
    s1 = pd.read_csv(os.path.join(RES, "table_S1_reversing_loci_master.tsv"), sep="\t")
    emp = pd.read_csv(os.path.join(RES, "exp01_empirical_directional_genes.tsv"), sep="\t")
    s1 = s1.merge(emp, on="gene", validate="one_to_one")
    s1.to_csv(os.path.join(OUT, "Table_S1_Reversing_Loci_Master.tsv"), sep="\t", index=False)

    # Table S2: Multi-cohort replication summary (GSE276096 edgeR submodule gradients + GSE278572 CITE-seq set replication + candidate loci)
    sub276 = pd.read_csv(os.path.join(RES, "exp03_gse276096_submodule_summary.tsv"), sep="\t")
    sub276["cohort"] = "GSE276096_Cas9_KO"
    sr278 = pd.read_csv(os.path.join(RES, "exp03_gse278572_saga_med_set_replication.tsv"), sep="\t")
    sr278["cohort"] = "GSE278572_PerturbCITEseq"
    cand276 = pd.read_csv(os.path.join(RES, "exp03_gse276096_candidates.tsv"), sep="\t")
    # Save unified cohort replication summary table
    sub276_re = sub276.rename(columns={
        "ko": "perturbation",
        "n_tested_25": "n_tested_strict25",
        "n_tested_72": "n_tested_strict72",
        "mean_rest_25": "mean_rest_strict25",
        "mean_stim_25": "mean_stim_strict25",
        "mean_int_25": "mean_delta_strict25",
        "p_matched_int_25": "p_matched_delta_strict25",
        "frac_flip_25": "frac_flip_strict25",
        "p_matched_flip_25": "p_matched_flip_strict25",
        "mean_rest_72": "mean_rest_strict72",
        "mean_stim_72": "mean_stim_strict72",
        "mean_int_72": "mean_delta_strict72",
        "p_matched_int_72": "p_matched_delta_strict72",
        "frac_flip_72": "frac_flip_strict72",
        "p_matched_flip_72": "p_matched_flip_strict72",
        "mean_rest_fdr_p2n": "mean_rest_fdr_p2n",
        "mean_stim_fdr_p2n": "mean_stim_fdr_p2n",
        "mean_int_fdr_p2n": "mean_delta_fdr_p2n",
        "p_matched_int_fdr_p2n": "p_matched_delta_fdr_p2n",
        "frac_flip_fdr_p2n": "frac_flip_fdr_p2n",
        "p_matched_flip_fdr_p2n": "p_matched_flip_fdr_p2n",
    })
    sr278_piv_rows = []
    for (ct, co), grp in sr278.groupby(["cell_type", "coactivator"]):
        row = {"cohort": "GSE278572_PerturbCITEseq", "cell_type": ct, "perturbation": co}
        for r in grp.itertuples():
            gs = "strict25" if r.gene_set == "strict_25" else ("strict72" if r.gene_set == "strict_active6" else r.gene_set)
            if gs in ("strict25", "strict72", "fdr_p2n"):
                row[f"n_tested_{gs}"] = r.n_tested
                row[f"mean_rest_{gs}"] = r.mean_rest_lfc
                row[f"mean_stim_{gs}"] = r.mean_stim_lfc
                row[f"mean_delta_{gs}"] = r.mean_delta
                row[f"p_matched_delta_{gs}"] = r.p_matched_delta_lt
                row[f"frac_flip_{gs}"] = r.frac_flip_p2n
                row[f"p_matched_flip_{gs}"] = r.p_matched_flip_gt
        sr278_piv_rows.append(row)
    t2 = pd.concat([sub276_re, pd.DataFrame(sr278_piv_rows)], ignore_index=True)
    # Also attach top Teff MED12 replicated candidate genes to Table_S2_MultiCohort_Replication alongside summary
    t2.to_csv(os.path.join(OUT, "Table_S2_MultiCohort_Replication.tsv"), sep="\t", index=False)

    # Table S3: Single-cell out-of-candidate propensity overlap-weighted decomposition (GSE278572) + trajectory regression summary
    dec = pd.read_csv(os.path.join(RES, "exp04_citeseq_oob_decomposition.tsv"), sep="\t")
    dec = pd.concat([dec, pd.read_csv(os.path.join(RES, "exp04_adt_score_decomposition.tsv"), sep="\t")], ignore_index=True)
    dec.to_csv(os.path.join(OUT, "Table_S3_State_Decomposition.tsv"), sep="\t", index=False)

    # Table S4: Chromatin occupancy, enhancer H3K27ac, Pol II pausing & TF relay (combining chromatin summary + Perturb-CITE-seq 28 perturbations)
    chrom = pd.read_csv(os.path.join(RES, "exp05_chromatin_peaks_by_class.tsv"), sep="\t")
    c278_tf = pd.read_csv(os.path.join(RES, "exp05_tf_relay_citeseq_20tfs.tsv"), sep="\t")
    chrom["table_block"] = "Chromatin_ChIP_H3K27ac_Pausing_By_Class"
    c278_tf["table_block"] = "GSE278572_TF_and_Coactivator_Relay_Effects"
    t4 = pd.concat([chrom, c278_tf], ignore_index=True)
    t4.to_csv(os.path.join(OUT, "Table_S4_Chromatin_TF_Relay.tsv"), sep="\t", index=False)

    print("Wrote Table_S1 through Table_S4 in", OUT, "rows:", len(s1), len(t2), len(dec), len(t4), "cand276_rows:", len(cand276))


if __name__ == "__main__":
    main()
