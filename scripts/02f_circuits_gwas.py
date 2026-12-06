#!/usr/bin/env python3
"""Pillar 6: Immunological circuit characterization, matched-background pathway
enrichment, functional cytokine/AICD phenotype links, and autoimmune GWAS locus
analysis (explicitly separating coding vs cis-regulatory variants).

Outputs in RESULTS_DIR:
  - exp06_summary.json
  - exp06_circuit_pathways.tsv
  - exp06_arce_cytokine_aicd.tsv
"""
from itertools import product
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, RESULTS, ensure_dirs  # noqa: E402
ensure_dirs()
from src.compute_guard import configure_compute  # noqa: E402

MOESM_DIR = str(DATA / "arce-moesm3-unzipped/2023-10-17819C-s3")
ARCE_SUPPL = str(DATA / "arce-suppl")
OUT_DIR = str(RESULTS)

# Curated T-cell functional modules for immune circuit annotation & matched enrichment
IMMUNE_MODULES = {
    "TCR_Feedback_&_Signaling_Checkpoints": [
        "PTPN22", "SLA", "INPP5D", "MAP3K8", "LCP2", "FYN", "HCST", "CD6", "CD5", "CBLB",
        "PTPN6", "PTPN11", "DOK1", "DOK2", "DGKA", "DGKZ", "RASA1", "SH2D2A", "UBASH3A",
    ],
    "Cytokine_&_Checkpoint_Receptors": [
        "IL2RA", "IL2RB", "TGFBR2", "LAG3", "BTLA", "CD27", "CTLA4", "PDCD1", "TIGIT",
        "HAVCR2", "TNFRSF9", "TNFRSF18", "TNFRSF4", "ICOS", "CD28", "IL7R", "IL2RG",
        "IL6ST", "IL1RAP", "IFNGR1", "IFNGR2", "CRLF3",
    ],
    "Effector_&_Quiescence_TFs": [
        "KLF2", "FOXO1", "ETS1", "TCF7", "LEF1", "BACH2", "IRF4", "BATF", "STAT5B",
        "MYC", "NFKB2", "PRDM1", "TBX21", "GATA3", "RORC", "MAFF", "NFIL3", "NFAT5",
        "HIF1A", "CREM", "CSRNP1", "GFI1", "ELF1", "NAB2", "NCOA3", "PHF6",
    ],
    "Vesicle_Trafficking_&_Surface_Remodeling": [
        "RAB5A", "COPA", "COPB1", "CLTC", "ITGB7", "ITGA2", "CD82", "CD38", "CD96",
        "SAMSN1", "RHOB", "AP4B1", "ARL8B", "SEC24A", "LAPTM4B", "STX4", "VAMP7",
    ],
    "ER_Stress_&_UPR_Proteostasis": [
        "PPP1R15A", "DDIT4", "EDEM1", "ERO1A", "HSPA5", "XBP1", "ATF4", "ERN1", "DNAJB9", "MAN1A1",
    ],
}

# Well-established fine-mapped human T-cell autoimmune disease loci (separating coding vs cis-regulatory)
AUTOIMMUNE_LOCI = {
    "IL2RA": {"diseases": "T1D, MS, RA, IBD, Vitiligo", "mechanism": "noncoding cis-regulatory enhancer variants"},
    "PTPN22": {"diseases": "T1D, RA, SLE, Grave's, Vitiligo", "mechanism": "coding R620W + regulatory haplotypes"},
    "IL2RB": {"diseases": "RA, T1D, Asthma", "mechanism": "noncoding regulatory"},
    "LAG3": {"diseases": "MS, RA", "mechanism": "immune checkpoint"},
    "BACH2": {"diseases": "T1D, MS, IBD, Celiac, RA", "mechanism": "noncoding super-enhancer variants"},
    "IKBKB": {"diseases": "Autoimmune / immunodeficiency", "mechanism": "NF-kB signaling"},
    "CD27": {"diseases": "RA, MS, SLE", "mechanism": "costimulatory receptor"},
    "CD82": {"diseases": "IBD, MS", "mechanism": "tetraspanin costimulation"},
    "TGFBR2": {"diseases": "IBD, Systemic sclerosis", "mechanism": "TGF-beta tolerance"},
    "MAP3K8": {"diseases": "IBD, RA", "mechanism": "TPL2 kinase signaling"},
    "INPP5D": {"diseases": "IBD, SLE", "mechanism": "SHIP1 phosphatase"},
    "SLA": {"diseases": "Autoimmune T-cell activation", "mechanism": "SLAP TCR adaptor"},
    "CCR1": {"diseases": "Behcet's, IBD", "mechanism": "chemokine receptor"},
    "PRDM1": {"diseases": "SLE, RA, IBD", "mechanism": "regulatory locus"},
    "CTLA4": {"diseases": "T1D, RA, Grave's, Celiac", "mechanism": "noncoding regulatory"},
    "FOXP3": {"diseases": "IPEX, autoimmune endocrinopathy", "mechanism": "Treg master TF"},
}


def matched_enrichment(gw_df: pd.DataFrame, target_set: set, query_set: set, n_perm: int = 10000, seed: int = 20261116) -> dict:
    """Test enrichment of query_set inside target_set against 10,000 expression+induction matched sets."""
    bg = gw_df.copy()
    bg["base_log"] = np.log2(bg["ctrl_lo"].to_numpy() + 1.0)
    bz = (bg["base_log"] - bg["base_log"].mean()) / max(bg["base_log"].std(), 1e-6)
    iz = (bg["induction"] - bg["induction"].mean()) / max(bg["induction"].std(), 1e-6)
    genes = bg["gene"].to_numpy()
    in_tgt = np.isin(genes, list(target_set))
    in_qry = np.isin(genes, list(query_set))
    k_tgt = int(in_tgt.sum())
    obs_hits = int((in_tgt & in_qry).sum())
    if k_tgt == 0:
        return {"k_target": 0, "obs_hits": 0}

    bg_idx = np.where(~in_tgt)[0]
    tgt_idx = np.where(in_tgt)[0]
    pools = [bg_idx[np.argsort((bz.iloc[bg_idx].to_numpy() - bz.iloc[ti]) ** 2 + (iz.iloc[bg_idx].to_numpy() - iz.iloc[ti]) ** 2)[:50]] for ti in tgt_idx]
    # Independent uniform draws, one per 50-neighbor pool: exact Poisson-binomial tail.
    probs = in_qry[np.stack(pools)].mean(axis=1)
    pmf = np.array([1.0])
    for prob in probs:
        pmf = np.convolve(pmf, [1 - prob, prob])
    p_exact = float(pmf[obs_hits:].sum())
    e_hits = float(probs.sum())
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, 50, size=(n_perm, k_tgt))
    null_hits = in_qry[np.stack(pools)[np.arange(k_tgt), choices]].sum(axis=1)
    p_emp = float((1 + (null_hits >= obs_hits).sum()) / (n_perm + 1))
    # Fisher against all expressed background too
    a = obs_hits
    b_cnt = k_tgt - obs_hits
    c = int((~in_tgt & in_qry).sum())
    d = int((~in_tgt & ~in_qry).sum())
    or_f, p_f = stats.fisher_exact([[a, b_cnt], [c, d]], alternative="greater")
    return {
        "k_target": k_tgt,
        "query_in_bg": int(in_qry.sum()),
        "obs_hits": obs_hits,
        "expected_matched_hits_exact": e_hits,
        "fold_enrichment_matched_exact": float(obs_hits / e_hits) if e_hits else np.nan,
        "expected_matched_hits": float(null_hits.mean()),
        "fold_enrichment_matched": float(obs_hits / max(null_hits.mean(), 1e-6)),
        "p_matched": p_emp,
        "p_matched_mc_5000": p_emp,
        "p_matched_exact": p_exact,
        "fisher_OR": float(or_f),
        "fisher_p": float(p_f),
        "hit_genes": sorted(genes[in_tgt & in_qry].tolist()),
    }


def main() -> None:
    t0 = time.time()
    nw, _, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[exp06] compute_guard: busy={busy:.2f}, workers={nw}", flush=True)

    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    gw_h7 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv"), sep="\t")
    strict_25 = set(gw_h7.loc[(gw_h7["npos_lo_pool"] == 7) & (gw_h7["npos_hi_pool"] == 0), "gene"])
    strict_a6 = set(gw_a6.loc[(gw_a6["npos_lo_dm"] == 6) & (gw_a6["npos_hi_dm"] == 0), "gene"])
    fdr_p2n = set(gw_a6.loc[gw_a6["fdr_pos_to_neg"], "gene"])
    fdr_n2p = set(gw_a6.loc[gw_a6["fdr_neg_to_pos"], "gene"])
    state_amp_neg = set(gw_a6.loc[(gw_a6["z_lo_dm"] < -2) & (gw_a6["z_hi_dm"] < -2) & (gw_a6["z_delta_dm"] < -3), "gene"])

    # Export exact 16-gene curated autoimmune panel provenance
    cur_rows = []
    for g, info in sorted(AUTOIMMUNE_LOCI.items()):
        cur_rows.append({
            "gene": g,
            "diseases": info["diseases"],
            "mechanism": info["mechanism"],
            "in_expressed_bg": g in set(gw_a6["gene"]),
            "in_strict_25": g in strict_25,
            "in_strict_72": g in strict_a6,
            "in_fdr_pos_to_neg": g in fdr_p2n,
            "in_fdr_neg_to_pos": g in fdr_n2p,
        })
    pd.DataFrame(cur_rows).to_csv(os.path.join(OUT_DIR, "exp06_curated_16_panel_provenance.tsv"), sep="\t", index=False)

    # Matched enrichment of immune circuit modules inside strict_25, strict_72, fdr_p2n, fdr_n2p, and state_amp_neg
    path_rows = []
    for cname, tset in [("strict_25", strict_25), ("strict_72", strict_a6), ("fdr_pos_to_neg", fdr_p2n), ("fdr_neg_to_pos", fdr_n2p), ("state_amp_neg", state_amp_neg)]:
        for mname, qlist in IMMUNE_MODULES.items():
            res = matched_enrichment(gw_a6, tset, set(qlist), n_perm=5000, seed=20261116 + len(path_rows))
            res["gene_class"] = cname
            res["module"] = mname
            res["hit_genes_str"] = ",".join(res.pop("hit_genes", []))
            path_rows.append(res)
        # Also test curated autoimmune locus enrichment
        aw = matched_enrichment(gw_a6, tset, set(AUTOIMMUNE_LOCI.keys()), n_perm=5000, seed=9000 + len(path_rows))
        aw["gene_class"] = cname
        aw["module"] = "Curated_Autoimmune_GWAS_Loci"
        aw["hit_genes_str"] = ",".join(aw.pop("hit_genes", []))
        path_rows.append(aw)

    df_path = pd.DataFrame(path_rows)
    df_path.to_csv(os.path.join(OUT_DIR, "exp06_circuit_pathways.tsv"), sep="\t", index=False)

    # Predefined external MSigDB / Reactome / GWAS Catalog matched-background enrichment
    gs_dir = str(DATA / "gene_sets")
    os.makedirs(gs_dir, exist_ok=True)
    ext_sets = {}
    for lib in ("MSigDB_Hallmark_2020", "Reactome_2022", "GWAS_Catalog_2023"):
        p_gmt = os.path.join(gs_dir, f"{lib}.gmt")
        if not os.path.exists(p_gmt):
            url = f"https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={lib}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                with open(p_gmt, "w") as fh:
                    fh.write(r.read().decode("utf-8"))
        with open(p_gmt) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    term = parts[0].strip()
                    genes = {g.split(",")[0].strip().upper() for g in parts[2:] if g.strip()}
                    ext_sets[(lib, term)] = genes

    # Select predefined T-cell activation & autoimmune GWAS gene sets
    target_terms = [
        ("MSigDB_Hallmark_2020", "IL-2/STAT5 Signaling"),
        ("MSigDB_Hallmark_2020", "TNF-alpha Signaling via NF-kB"),
        ("MSigDB_Hallmark_2020", "Allograft Rejection"),
        ("MSigDB_Hallmark_2020", "Inflammatory Response"),
        ("Reactome_2022", "TCR Signaling R-HSA-202403"),
        ("Reactome_2022", "Costimulation By The CD28 Family R-HSA-388841"),
        ("Reactome_2022", "Interleukin-2 Family Signaling R-HSA-451927"),
        ("Reactome_2022", "Cytokine Signaling In Immune System R-HSA-1280215"),
    ]
    # Also build union of major autoimmune GWAS traits from GWAS_Catalog_2023
    disease_terms = ["Rheumatoid Arthritis", "Inflammatory Bowel Disease", "Crohn's Disease",
                     "Ulcerative Colitis", "Type 1 Diabetes", "Multiple Sclerosis",
                     "Systemic Lupus Erythematosus"]
    ai_union = set.union(*(ext_sets["GWAS_Catalog_2023", term] for term in disease_terms))
    ext_rows = []
    for cname, tset in [("strict_25", strict_25), ("strict_72", strict_a6), ("fdr_pos_to_neg", fdr_p2n)]:
        for lib, term in target_terms:
            # Match exact term or case-insensitive prefix
            gs = ext_sets.get((lib, term))
            if gs is None:
                for (l2, t2), g2 in ext_sets.items():
                    if l2 == lib and term.split(" R-HSA")[0].lower() in t2.lower():
                        gs, term = g2, t2
                        break
            if gs:
                r = matched_enrichment(gw_a6, tset, gs, n_perm=5000, seed=5000 + len(ext_rows))
                r.update({"library": lib, "term": term, "gene_class": cname, "hit_genes_str": ",".join(r.pop("hit_genes", []))})
                ext_rows.append(r)
        if ai_union:
            r = matched_enrichment(gw_a6, tset, ai_union, n_perm=5000, seed=6000 + len(ext_rows))
            r["expected_matched_hits"] = r["expected_matched_hits_exact"]
            r["fold_enrichment_matched"] = r["fold_enrichment_matched_exact"]
            r["p_matched"] = r["p_matched_exact"]
            r.update({"library": "GWAS_Catalog_2023", "term": "Autoimmune_GWAS_Union_7traits", "gene_class": cname, "hit_genes_str": ",".join(r.pop("hit_genes", []))})
            ext_rows.append(r)
    pd.DataFrame(ext_rows).to_csv(os.path.join(OUT_DIR, "exp06_external_geneset_enrichment.tsv"), sep="\t", index=False)

    # Integrate Arce functional cytokine (S12 Luminex) & AICD apoptosis (MOESM8) readouts
    def donor_tests(frame, group, value):
        paired = frame.groupby(["Donor", group])[value].mean().unstack()[["MED12", "AAVS1"]].dropna()
        differences = (paired.MED12 - paired.AAVS1).to_numpy()
        signs = np.array(list(product([-1, 1], repeat=len(differences))))
        return {"n_paired_donors": len(paired), "n_donors_decreasing": int((differences < 0).sum()),
                "paired_diff": float(differences.mean()),
                "p_paired_donor": float(stats.ttest_1samp(differences, 0).pvalue),
                "p_exact_donor_sign_flip": float(np.mean(np.abs(signs @ differences) >= abs(differences.sum()) - 1e-12))}

    s12 = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S12_Cytokine_luminex_results.xlsx"))
    func_rows = []
    for (ct, cond, cyt), grp in s12.groupby(["Cell_Type", "condition", "Cytokine"]):
        med12_v = grp.loc[grp["KO"] == "MED12", "concentration (pg/mL)"].to_numpy()
        aavs_v = grp.loc[grp["KO"] == "AAVS1", "concentration (pg/mL)"].to_numpy()
        if len(med12_v) >= 2 and len(aavs_v) >= 2:
            t_s, p_v = stats.ttest_ind(np.log2(med12_v + 1.0), np.log2(aavs_v + 1.0), equal_var=False)
            l2fc = float(np.mean(np.log2(med12_v + 1.0)) - np.mean(np.log2(aavs_v + 1.0)))
            func_rows.append({
                **donor_tests(grp.assign(log_concentration=np.log2(grp["concentration (pg/mL)"] + 1)), "KO", "log_concentration"),
                "assay": "Luminex_Cytokine",
                "cell_type": ct,
                "condition": cond,
                "feature": cyt,
                "mean_AAVS1": float(np.mean(aavs_v)),
                "mean_MED12_KO": float(np.mean(med12_v)),
                "log2fc_MED12_vs_AAVS1": l2fc,
                "p_val": float(p_v),
            })

    m8 = pd.read_excel(os.path.join(ARCE_SUPPL, "41586_2024_8314_MOESM8_ESM.xlsx"), sheet_name="Main_fig6b_AICD_apoptosis")
    apop_col = [c for c in m8.columns if "Caspase" in c][0]
    for (time_v, dose_v), grp in m8.groupby(["Time", "Dose"]):
        med12_v = grp.loc[grp["Gene"] == "MED12", apop_col].to_numpy()
        aavs_v = grp.loc[grp["Gene"] == "AAVS1", apop_col].to_numpy()
        if len(med12_v) >= 2 and len(aavs_v) >= 2:
            _, p_v = stats.ttest_ind(med12_v, aavs_v, equal_var=False)
            func_rows.append({
                "assay": "AICD_Apoptosis_Pct",
                "cell_type": "Teff",
                "condition": f"{time_v}_{dose_v}",
                "feature": "Caspase3_7_pos_pct",
                "mean_AAVS1": float(np.mean(aavs_v)),
                "mean_MED12_KO": float(np.mean(med12_v)),
                **donor_tests(grp, "Gene", apop_col),
                "caspase_difference_pp": float(np.mean(med12_v) - np.mean(aavs_v)),
                "caspase_ratio_AAVS1_over_MED12": float(np.mean(aavs_v) / np.mean(med12_v)),
                "live_count_ratio_MED12_over_AAVS1": float(grp.loc[grp.Gene == "MED12", "Live_total | Count"].mean() /
                                                          grp.loc[grp.Gene == "AAVS1", "Live_total | Count"].mean()),
                "p_val": float(p_v),
            })

    df_func = pd.DataFrame(func_rows)
    from statsmodels.stats.multitest import multipletests
    lum = df_func.assay == "Luminex_Cytokine"
    df_func.loc[lum, "q_paired_donor_within_lineage_state"] = df_func[lum].groupby(
        ["cell_type", "condition"])["p_paired_donor"].transform(lambda v: multipletests(v.fillna(1), method="fdr_bh")[1])
    df_func.to_csv(os.path.join(OUT_DIR, "exp06_arce_cytokine_aicd.tsv"), sep="\t", index=False)

    # Also test IL2RA / PTPN22 / LAG3 / CD27 / NCOA3 / MAP3K8 autoimmune GWAS context
    summary = {
        "exact_GWAS_terms": disease_terms,
        "seven_disease_enrichment": [row for row in ext_rows if row["library"] == "GWAS_Catalog_2023"],
        "apoptosis_72h_top_dose": df_func.loc[df_func.condition == "72_2.5",
            ["mean_AAVS1", "mean_MED12_KO", "caspase_difference_pp", "caspase_ratio_AAVS1_over_MED12",
             "live_count_ratio_MED12_over_AAVS1", "n_paired_donors", "n_donors_decreasing",
             "p_paired_donor", "p_exact_donor_sign_flip"]].iloc[0].to_dict(),
        "n_strict25": len(strict_25),
        "n_fdr_p2n": len(fdr_p2n),
        "n_fdr_n2p": len(fdr_n2p),
        "n_state_amp_neg": len(state_amp_neg),
        "autoimmune_loci_in_fdr_p2n": sorted(fdr_p2n & set(AUTOIMMUNE_LOCI.keys())),
        "autoimmune_loci_in_strict25": sorted(strict_25 & set(AUTOIMMUNE_LOCI.keys())),
        "autoimmune_loci_details": {g: AUTOIMMUNE_LOCI[g] for g in sorted((fdr_p2n | strict_25 | state_amp_neg) & set(AUTOIMMUNE_LOCI.keys()))},
        "top_matched_enrichments": df_path[df_path["p_matched"] < 0.05].to_dict(orient="records"),
        "luminex_significant": json.loads(df_func[(df_func["assay"] == "Luminex_Cytokine") & (df_func["q_paired_donor_within_lineage_state"] < 0.05)].to_json(orient="records", double_precision=15)),
    }
    with open(os.path.join(OUT_DIR, "exp06_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[exp06] Complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
