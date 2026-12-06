#!/usr/bin/env python3
"""Pillar 5: Molecular mechanism — chromatin occupancy (MED12/CXXC1 ChIP-seq),
enhancer H3K27ac CUT&RUN remodeling across MED12/TAF5L/ATXN7L3/BATF KOs
(GSE244035 + S10), H3K4me1/2/3 & acute CDK8/19 kinase inhibition (SEL120-34A),
RNAPII promoter-proximal pausing, 0-24h activation kinetics (GSE138767), and the
3-link trans-to-cis TF relay (KLF2/FOXO1/CBFB -> STAT5B/IRF4/BATF).

Outputs in RESULTS_DIR:
  - exp05_summary.json
  - exp05_chromatin_peaks_by_class.tsv
  - exp05_gse244035_enhancer_lfc.tsv
  - exp05_pol_pausing_by_class.tsv
  - exp05_gse138767_kinetics.tsv
  - exp05_tf_relay_gwcd4i_all_regs.tsv
  - exp05_tf_relay_citeseq_20tfs.tsv
"""
import json
import os
import sys
import time
import h5py
import numpy as np
import pandas as pd
from scipy import stats

from pathlib import Path
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, FIGURES, RESULTS, TABLES, ensure_dirs, resolve_first
ensure_dirs()

from src.compute_guard import configure_compute  # noqa: E402

CACHE = str(DATA_CACHE)
MOESM_DIR = str(DATA / "arce-moesm3-unzipped/2023-10-17819C-s3")
ARCE_SUPPL = str(DATA / "arce-suppl")
GSE244_MAT = str(DATA / "gse244035/GSE244035_Peak_matrix_total_samples_cutnrun_raw_H3K27ac_combined_peaks_total_5000.csv.gz")
GSE138_MAT = str(DATA / "gse138767/GSE138767_combined_RNA-seq_counts.csv.gz")
HARTMAN_TSS = str(DATA / "hartman-offtarget/tss_map.csv")
CZI_OBS = str(resolve_first(DATA_CACHE / "czi-primary-cd4-crispri-v1/czi-target-condition-observations.parquet", DATA / "czi-primary-cd4-crispri-v1/czi-target-condition-observations.parquet", DATA / "gwcd4i-upstream/czi-target-condition-observations.parquet"))
CZI_RG = str(resolve_first(DATA_CACHE / "czi-primary-cd4-crispri-v1/czi-response-genes.parquet", DATA / "czi-primary-cd4-crispri-v1/czi-response-genes.parquet", DATA / "gwcd4i-upstream/czi-response-genes.parquet"))
CZI_H5 = str(resolve_first(DATA_CACHE / "czi-primary-cd4-crispri-v1/czi-de-matrices.h5", DATA / "czi-primary-cd4-crispri-v1/czi-de-matrices.h5", DATA / "gwcd4i-upstream/czi-de-matrices.h5"))
OUT_DIR = str(RESULTS)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    out = np.ones(n, dtype=np.float64)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    sp = pv[order]
    adj = np.minimum(1.0, np.minimum.accumulate((sp * m / np.arange(1, m + 1))[::-1])[::-1])
    res = np.empty(m, dtype=np.float64)
    res[order] = adj
    out[ok] = res
    return out


def analyze_chromatin(cand_sets: dict, expr_genes: list) -> dict:
    # 1. MED12 and CXXC1 ChIP-seq peaks (S11)
    s11_med = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S11_MED12_high_confidence_peaks_ChIPseq.xlsx"), sheet_name="MED12_peaks")
    s11_cxx = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S11_MED12_high_confidence_peaks_ChIPseq.xlsx"), sheet_name="CXXC1_peaks")

    med_rest_genes = set(s11_med.loc[s11_med["Stim"] == "Resting", "Gene.name"].dropna().astype(str))
    med_stim_genes = set(s11_med.loc[s11_med["Stim"] == "Stimulated", "Gene.name"].dropna().astype(str))
    cxx_rest_genes = set(s11_cxx.loc[s11_cxx["Stim"] == "Resting", "Gene.name"].dropna().astype(str))
    cxx_stim_genes = set(s11_cxx.loc[s11_cxx["Stim"] == "Stimulated", "Gene.name"].dropna().astype(str))

    # 2. GSE244035 raw H3K27ac peak matrix + S10 peak-to-gene mapping + nearest TSS fallback
    df244 = pd.read_csv(GSE244_MAT)
    s10 = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S10_CUTXRUN_differential_regions.xlsx"), sheet_name="H3K27ac_KO_vs_AAVS1")
    id_to_gene = s10.dropna(subset=["Gene.name"]).drop_duplicates("id").set_index("id")["Gene.name"].astype(str).to_dict()

    # Nearest TSS fallback from Hartman hg38 tss_map for peaks without S10 Gene.name
    tss_df = pd.read_csv(HARTMAN_TSS)
    tss_by_chr = {}
    for ch, grp in tss_df.groupby("chrom"):
        tss_by_chr[str(ch)] = (grp["tss"].to_numpy(dtype=np.int64), grp["gene_name"].astype(str).to_numpy())

    peak_ids = df244["Unnamed: 0"].to_numpy()
    peak_mid = ((df244["start"].to_numpy(dtype=np.int64) + df244["end"].to_numpy(dtype=np.int64)) // 2)
    peak_chr = df244["seqnames"].astype(str).to_numpy()
    nearest_tss_bp = [int(np.min(np.abs(tss_by_chr[ch][0] - mid))) if ch in tss_by_chr else np.nan
                      for ch, mid in zip(peak_chr, peak_mid)]
    mapped_genes = []
    for pid, ch, mid in zip(peak_ids, peak_chr, peak_mid):
        if pid in id_to_gene:
            mapped_genes.append(id_to_gene[pid])
        elif ch in tss_by_chr:
            t_pos, t_gn = tss_by_chr[ch]
            j = int(np.argmin(np.abs(t_pos - mid)))
            if abs(int(t_pos[j]) - int(mid)) <= 100000:
                mapped_genes.append(t_gn[j])
            else:
                mapped_genes.append("")
        else:
            mapped_genes.append("")
    df244["nearest_gene"] = mapped_genes

    # Compute DESeq2-style median-of-ratios size-factor normalized counts -> log2(norm + 1) across all 80 sample columns
    # (avoids artificial negative baseline shift from global hyper-acetylation in MED12/TAF5L KOs)
    sample_cols = [c for c in df244.columns if "-KO-H3k27ac-" in c]
    mat_k27 = df244[sample_cols].to_numpy(dtype=np.float64)
    gmean = np.exp(np.log(mat_k27 + 1.0).mean(axis=1, keepdims=True))
    sf_raw = np.median((mat_k27 + 1.0) / gmean, axis=0)
    sf = sf_raw / np.median(sf_raw)
    lcpm_k27 = np.log2(mat_k27 / sf[None, :] + 1.0)
    lcpm_df = pd.DataFrame(lcpm_k27, columns=sample_cols)
    lcpm_df["peak_id"] = peak_ids
    lcpm_df["gene"] = mapped_genes
    lcpm_df["seqnames"] = df244["seqnames"]
    lcpm_df["start"] = df244["start"]
    lcpm_df["end"] = df244["end"]

    # Compute paired donor-averaged H3K27ac log2FC in Teff (D1, D3) for:
    # Batch MED: MED12, MED11, MED24 vs AAVS1-KO-H3k27ac-MED
    # Batch TF: TAF5L, ATXN7L3, USP22, BATF, ZNF217 vs AAVS1-KO-H3k27ac-TF
    contrasts = [
        ("Teff", "Resting", "MED12", "MED", ["D1", "D3"]),
        ("Teff", "Stim", "MED12", "MED", ["D1", "D3"]),
        ("Teff", "Resting", "MED11", "MED", ["D1", "D3"]),
        ("Teff", "Stim", "MED11", "MED", ["D1", "D3"]),
        ("Teff", "Resting", "MED24", "MED", ["D1", "D3"]),
        ("Teff", "Stim", "MED24", "MED", ["D1", "D3"]),
        ("Teff", "Resting", "TAF5L", "TF", ["D1", "D3"]),
        ("Teff", "Stim", "TAF5L", "TF", ["D1", "D3"]),
        ("Teff", "Resting", "ATXN7L3", "TF", ["D1", "D3"]),
        ("Teff", "Stim", "ATXN7L3", "TF", ["D1", "D3"]),
        ("Teff", "Resting", "USP22", "TF", ["D1", "D3"]),
        ("Teff", "Stim", "USP22", "TF", ["D1", "D3"]),
        ("Teff", "Resting", "BATF", "TF", ["D1", "D3"]),
        ("Teff", "Stim", "BATF", "TF", ["D1", "D3"]),
    ]
    peak_lfc = pd.DataFrame({"peak_id": peak_ids, "gene": mapped_genes, "seqnames": df244["seqnames"], "start": df244["start"], "end": df244["end"]})
    donor_lfc = {}
    for ct, st, ko, batch, dnrs in contrasts:
        diffs = []
        for dn in dnrs:
            c_ko = f"{dn}-{ct}-{st}-{ko}-KO-H3k27ac-{batch}"
            c_ctrl = f"{dn}-{ct}-{st}-AAVS1-KO-H3k27ac-{batch}"
            if c_ko in lcpm_df.columns and c_ctrl in lcpm_df.columns:
                diffs.append(lcpm_df[c_ko].to_numpy() - lcpm_df[c_ctrl].to_numpy())
        donor_lfc[ko, st] = diffs
        peak_lfc[f"{ko}_{st}_lfc"] = np.mean(diffs, axis=0)

    # Also compute stimulation gain in AAVS1 control (Stim - Resting)
    stim_gains = []
    for batch in ("MED", "TF"):
        for dn in ("D1", "D3"):
            stim_gains.append(lcpm_df[f"{dn}-Teff-Stim-AAVS1-KO-H3k27ac-{batch}"].to_numpy() - lcpm_df[f"{dn}-Teff-Resting-AAVS1-KO-H3k27ac-{batch}"].to_numpy())
    peak_lfc["AAVS1_Stim_vs_Rest_lfc"] = np.mean(stim_gains, axis=0)

    # Collapse peak LFCs to gene-level summary (strongest peak / mean across mapped peaks per gene)
    valid_pk = peak_lfc[peak_lfc["gene"] != ""].copy()
    # Save candidate peaks specifically + gene-level summary
    cand_union = sorted(set(cand_sets["strict_25"] + cand_sets["fdr_p2n"] + cand_sets["state_amp_neg"] + ["CD27", "LAG3", "IL2RA", "PTPN22"]))
    valid_pk[valid_pk["gene"].isin(cand_union)].to_csv(os.path.join(OUT_DIR, "exp05_gse244035_enhancer_lfc.tsv"), sep="\t", index=False)

    # Gene-level max-magnitude or mean H3K27ac change per gene
    gene_k27 = valid_pk.groupby("gene").agg({
        c: "mean" for c in valid_pk.columns if c.endswith("_lfc")
    }).reset_index()

    # Cross-KO enhancer concordance across all 22,730 peaks in Stim Teff (MED12 vs TAF5L vs BATF vs ATXN7L3 vs USP22)
    stim_lfc_cols = [f"{k}_Stim_lfc" for k in ("MED12", "MED11", "MED24", "TAF5L", "ATXN7L3", "USP22", "BATF")]
    k27_corr_all_peaks = peak_lfc[stim_lfc_cols].corr().to_dict()
    cand_pk = valid_pk[valid_pk["gene"].isin(cand_sets["fdr_p2n"])]
    k27_corr_rev_peaks = cand_pk[stim_lfc_cols].corr().to_dict() if len(cand_pk) >= 10 else {}

    # 3. RNAPII Pausing Index & TSS counts (MOESM16)
    m16_p = pd.read_excel(os.path.join(ARCE_SUPPL, "41586_2024_8314_MOESM16_ESM.xlsx"), sheet_name="Extended_fig9a-b_pol_pausing")
    piv_pi = m16_p.pivot_table(index="gene", columns=["KO", "stimulation"], values="log10(pausing_index)")
    piv_tss = m16_p.pivot_table(index="gene", columns=["KO", "stimulation"], values="log10(tss counts)").reindex(piv_pi.index)
    df_pi = pd.DataFrame({
        "gene": piv_pi.index,
        "pi_rest_AAVS1": piv_pi[("AAVS1", "Resting")].values,
        "pi_rest_MED12": piv_pi[("MED12", "Resting")].values,
        "pi_stim_AAVS1": piv_pi[("AAVS1", "Stim")].values,
        "pi_stim_MED12": piv_pi[("MED12", "Stim")].values,
        "d_pi_rest": piv_pi[("MED12", "Resting")].values - piv_pi[("AAVS1", "Resting")].values,
        "d_pi_stim": piv_pi[("MED12", "Stim")].values - piv_pi[("AAVS1", "Stim")].values,
        "d_tss_rest": piv_tss[("MED12", "Resting")].values - piv_tss[("AAVS1", "Resting")].values,
        "d_tss_stim": piv_tss[("MED12", "Stim")].values - piv_tss[("AAVS1", "Stim")].values,
    }).dropna(subset=["d_pi_rest", "d_pi_stim"])

    # 4. Compare gene classes (strict_25, fdr_p2n, traj_excess, state_amp_neg vs all expressed background)
    df_traj = pd.read_csv(os.path.join(OUT_DIR, "exp04_gwcd4i_trajectory_compression.tsv"), sep="\t")
    traj_excess_p2n = sorted(df_traj.loc[df_traj["in_fdr_p2n"] & df_traj["traj_excess_delta"], "gene"].tolist())

    classes = {
        "strict_25": set(cand_sets["strict_25"]),
        "fdr_pos_to_neg": set(cand_sets["fdr_p2n"]),
        "traj_excess_p2n": set(traj_excess_p2n),
        "fdr_neg_to_pos": set(cand_sets["fdr_n2p"]),
        "state_amp_neg": set(cand_sets["state_amp_neg"]),
        "expressed_background": set(expr_genes),
    }

    class_rows = []
    for cname, gset in classes.items():
        g_bg = set(expr_genes) - gset
        n_g = len(gset & set(expr_genes))
        # ChIP-seq binding fractions & Fisher OR vs background
        mr = len(gset & med_rest_genes)
        ms = len(gset & med_stim_genes)
        ms_only = len((gset & med_stim_genes) - med_rest_genes)
        cr = len(gset & cxx_rest_genes)
        cs = len(gset & cxx_stim_genes)
        if cname != "expressed_background":
            or_mr, p_mr = stats.fisher_exact([[mr, max(0, n_g - mr)], [len(g_bg & med_rest_genes), max(0, len(g_bg) - len(g_bg & med_rest_genes))]], alternative="greater")
            or_ms, p_ms = stats.fisher_exact([[ms, max(0, n_g - ms)], [len(g_bg & med_stim_genes), max(0, len(g_bg) - len(g_bg & med_stim_genes))]], alternative="greater")
            bg_ms_only = len((g_bg & med_stim_genes) - med_rest_genes)
            or_gain, p_gain = stats.fisher_exact([[ms_only, max(0, n_g - ms_only)], [bg_ms_only, max(0, len(g_bg) - bg_ms_only)]], alternative="greater")
        else:
            or_mr = p_mr = or_ms = p_ms = or_gain = p_gain = np.nan

        # H3K27ac gene means
        sub_k = gene_k27[gene_k27["gene"].isin(gset)]
        bg_k = gene_k27[gene_k27["gene"].isin(g_bg)]
        # Pausing index means
        sub_p = df_pi[df_pi["gene"].isin(gset)]
        bg_p = df_pi[df_pi["gene"].isin(g_bg)]

        row = {
            "gene_class": cname,
            "n_genes": n_g,
            "n_mapped_H3K27ac_genes": len(sub_k),
            "r_H3K27ac_gene_means": sub_k.MED12_Stim_lfc.corr(sub_k.TAF5L_Stim_lfc),
            "n_mapped_peak_rows": int(valid_pk.gene.isin(gset).sum()),
            "frac_MED12_ChIP_Rest": mr / max(1, n_g),
            "OR_MED12_Rest": float(or_mr),
            "p_MED12_Rest": float(p_mr),
            "frac_MED12_ChIP_Stim": ms / max(1, n_g),
            "OR_MED12_Stim": float(or_ms),
            "p_MED12_Stim": float(p_ms),
            "frac_MED12_ChIP_StimGained": ms_only / max(1, n_g),
            "OR_MED12_StimGained": float(or_gain),
            "p_MED12_StimGained": float(p_gain),
            "frac_CXXC1_ChIP_Rest": cr / max(1, n_g),
            "frac_CXXC1_ChIP_Stim": cs / max(1, n_g),
            "mean_H3K27ac_AAVS1_Stim_vs_Rest": float(sub_k["AAVS1_Stim_vs_Rest_lfc"].mean()) if len(sub_k) else np.nan,
            "mean_H3K27ac_MED12_Rest_lfc": float(sub_k["MED12_Resting_lfc"].mean()) if len(sub_k) else np.nan,
            "mean_H3K27ac_MED12_Stim_lfc": float(sub_k["MED12_Stim_lfc"].mean()) if len(sub_k) else np.nan,
            "mean_H3K27ac_TAF5L_Rest_lfc": float(sub_k["TAF5L_Resting_lfc"].mean()) if len(sub_k) else np.nan,
            "mean_H3K27ac_TAF5L_Stim_lfc": float(sub_k["TAF5L_Stim_lfc"].mean()) if len(sub_k) else np.nan,
            "mean_H3K27ac_BATF_Stim_lfc": float(sub_k["BATF_Stim_lfc"].mean()) if len(sub_k) else np.nan,
            "p_H3K27ac_MED12_Rest_vs_bg": float(stats.ranksums(sub_k["MED12_Resting_lfc"], bg_k["MED12_Resting_lfc"], alternative="two-sided")[1]) if len(sub_k) >= 5 and len(bg_k) >= 5 else np.nan,
            "p_H3K27ac_MED12_Stim_vs_bg": float(stats.ranksums(sub_k["MED12_Stim_lfc"], bg_k["MED12_Stim_lfc"], alternative="two-sided")[1]) if len(sub_k) >= 5 and len(bg_k) >= 5 else np.nan,
            "p_H3K27ac_TAF5L_Stim_vs_bg": float(stats.ranksums(sub_k["TAF5L_Stim_lfc"], bg_k["TAF5L_Stim_lfc"], alternative="two-sided")[1]) if len(sub_k) >= 5 and len(bg_k) >= 5 else np.nan,
            "n_pausing_genes": len(sub_p),
            "mean_dPI_MED12_Rest": float(sub_p["d_pi_rest"].mean()) if len(sub_p) else np.nan,
            "mean_dPI_MED12_Stim": float(sub_p["d_pi_stim"].mean()) if len(sub_p) else np.nan,
            "mean_dTSS_PolII_Rest": float(sub_p["d_tss_rest"].mean()) if len(sub_p) else np.nan,
            "mean_dTSS_PolII_Stim": float(sub_p["d_tss_stim"].mean()) if len(sub_p) else np.nan,
            "p_dPI_Stim_vs_bg": float(stats.ranksums(sub_p["d_pi_stim"], bg_p["d_pi_stim"])[1]) if len(sub_p) >= 5 and len(bg_p) >= 5 else np.nan,
        }
        class_rows.append(row)

    df_cls = pd.DataFrame(class_rows)
    df_cls.to_csv(os.path.join(OUT_DIR, "exp05_chromatin_peaks_by_class.tsv"), sep="\t", index=False)
    df_pi[df_pi["gene"].isin(cand_union)].to_csv(os.path.join(OUT_DIR, "exp05_pol_pausing_by_class.tsv"), sep="\t", index=False)

    # 5. SEL120-34A CDK8/19 enzymatic inhibitor vs MED12 KO (MOESM16 Extended_fig9e + S10 H3K4)
    m16e = pd.read_excel(os.path.join(ARCE_SUPPL, "41586_2024_8314_MOESM16_ESM.xlsx"), sheet_name="Extended_fig9e_IL2RA_SEL120-34A")
    sel_teff = m16e[m16e["Cell Type"] == "Teff"].groupby(["Time", "Gene"])["CD4+ CD25 MFI"].mean().unstack()
    donor_sets = {str(k): sorted(g.Donor.unique().tolist()) for k, g in m16e[m16e["Cell Type"] == "Teff"].groupby("Gene")}
    sel_summary = sel_teff.to_dict() if len(sel_teff) else {}

    s10_h3k4_med = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S10_CUTXRUN_differential_regions.xlsx"), sheet_name="H3K4_MED12_vs_AAVS1")
    s10_h3k4_sel = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S10_CUTXRUN_differential_regions.xlsx"), sheet_name="H3K4_SEL120_vs_H2O")
    h3k4_summary = {
        "n_sig_H3K4_MED12_Teff_Rest": int(((s10_h3k4_med["cell_type"] == "Teff") & (s10_h3k4_med["stimulation"] == "Resting") & (s10_h3k4_med["padj"] < 0.05)).sum()),
        "n_sig_H3K4_MED12_Teff_Stim": int(((s10_h3k4_med["cell_type"] == "Teff") & (s10_h3k4_med["stimulation"] == "Stim") & (s10_h3k4_med["padj"] < 0.05)).sum()),
        "n_sig_H3K4_SEL120_Teff_Rest": int(((s10_h3k4_sel["cell_type"] == "Teff") & (s10_h3k4_sel["stimulation"] == "Resting") & (s10_h3k4_sel["padj"] < 0.05)).sum()),
        "n_sig_H3K4_SEL120_Teff_Stim": int(((s10_h3k4_sel["cell_type"] == "Teff") & (s10_h3k4_sel["stimulation"] == "Stim") & (s10_h3k4_sel["padj"] < 0.05)).sum()),
    }

    # Check S4 MED12 IP-MS for SAGA proteins
    s4 = pd.read_excel(os.path.join(MOESM_DIR, "2023-10-17819C-S4_MED12_IP-MS_SAINT_results.xlsx"))
    saga_all_set = {"TADA1", "TAF6L", "SUPT20H", "SGF29", "TAF5L", "USP22", "ATXN7L3", "TADA2B", "TADA3", "SUPT7L", "KAT2A", "KAT2B", "TRRAP", "ENY2"}
    s4_saga = s4[s4["PreyGene"].isin(saga_all_set)]
    saga_in_med12_ipms = {
        "n_saga_rows_any": int(len(s4_saga)),
        "n_saga_bfdr_lt_05": int((s4_saga["BFDR"] < 0.05).sum()),
        "saga_hits": s4_saga[s4_saga["BFDR"] < 0.1][["Bait", "PreyGene", "BFDR", "FoldChange"]].to_dict(orient="records"),
    }

    return {
        "n_raw_peaks": len(peak_lfc),
        "n_mapped_peaks": len(valid_pk),
        "n_peak_midpoints_lt_1kb_tss": int(np.sum(np.asarray(nearest_tss_bp) < 1000)),
        "n_peak_midpoints_le_1kb_tss": int(np.sum(np.asarray(nearest_tss_bp) <= 1000)),
        "cross_donor_MED12_TAF5L_peak_r": [float(np.corrcoef(donor_lfc["MED12", "Stim"][i],
                                                            donor_lfc["TAF5L", "Stim"][1-i])[0, 1]) for i in (0, 1)],
        "cd25_donor_ids_by_arm": donor_sets,
        "cd25_donors_in_both_comparisons": sorted(set(donor_sets["MED12"]) & set(donor_sets["SEL120"])),
        "k27_corr_all_peaks_stim": k27_corr_all_peaks,
        "k27_corr_fdr_p2n_peaks_stim": k27_corr_rev_peaks,
        "sel120_vs_med12_cd25_mfi_teff": sel_summary,
        "h3k4_counts": h3k4_summary,
        "saga_in_med12_ipms": saga_in_med12_ipms,
    }


def analyze_kinetics_gse138767(cand_sets: dict) -> dict:
    df = pd.read_csv(GSE138_MAT)
    ens_map = pd.read_csv(os.path.join(CACHE, "ensembl_to_symbol.tsv"), sep="\t").drop_duplicates("ensembl_id").set_index("ensembl_id")["symbol"].to_dict()
    df["gene"] = df["ENSG"].astype(str).str.replace(r"\.[0-9]+$", "", regex=True).map(ens_map)
    df = df.dropna(subset=["gene"])
    t_cols = [c for c in df.columns if c.startswith("T")]
    mat = df[t_cols].to_numpy(dtype=np.float64)
    # Sum duplicate symbols then compute CPM -> log2(CPM+1)
    df_sum = pd.DataFrame(mat, columns=t_cols)
    df_sum["gene"] = df["gene"].values
    df_sum = df_sum.groupby("gene").sum()
    cpm = df_sum.to_numpy() / np.maximum(df_sum.to_numpy().sum(axis=0, keepdims=True), 1.0) * 1e6
    lcpm = pd.DataFrame(np.log2(cpm + 1.0), index=df_sum.index, columns=df_sum.columns)

    timepoints = [("0h", ["T0_RNA_pool1", "T0_RNA_pool2"]),
                  ("20m", ["T20_RNA_pool1", "T20_RNA_pool2"]),
                  ("1h", ["T1H_RNA_pool1", "T1H_RNA_pool2"]),
                  ("2h", ["T2H_RNA_pool1", "T2H_RNA_pool2"]),
                  ("4h", ["T4H_RNA_pool1", "T4H_RNA_pool2"]),
                  ("24h", ["T24H_RNA_pool1", "T24H_RNA_pool2"])]
    kin = pd.DataFrame(index=lcpm.index)
    for label, cols in timepoints:
        kin[f"log2cpm_{label}"] = lcpm[cols].mean(axis=1)
    for label, _ in timepoints[1:]:
        kin[f"lfc_{label}_vs_0h"] = kin[f"log2cpm_{label}"] - kin["log2cpm_0h"]

    watch = sorted(set(
        cand_sets["strict_25"] + cand_sets["fdr_p2n"] + cand_sets["state_amp_neg"]
        + ["KLF2", "FOXO1", "ETS1", "TCF7", "LEF1", "BACH2", "CBFB", "IRF4", "BATF", "MYC", "NFKB2", "STAT5B", "STAT5A", "IL2RA", "LAG3", "PTPN22", "CD27", "IL2", "NCOA3", "MAP3K8", "PPP1R15A", "PHF6", "MED12", "TADA1"]
    ))
    kin_sub = kin.loc[kin.index.isin(watch)].reset_index()
    kin_sub.to_csv(os.path.join(OUT_DIR, "exp05_gse138767_kinetics.tsv"), sep="\t", index=False)

    quiesc_tfs = [g for g in ["KLF2", "FOXO1", "ETS1", "TCF7", "LEF1", "BACH2"] if g in kin.index]
    act_tfs = [g for g in ["IRF4", "BATF", "MYC", "NFKB2", "STAT5A"] if g in kin.index]
    s25 = [g for g in cand_sets["strict_25"] if g in kin.index]
    return {
        "quiescence_tf_mean_lfc_vs_0h": {tp: float(kin.loc[quiesc_tfs, f"lfc_{tp}_vs_0h"].mean()) for tp, _ in timepoints[1:]},
        "activation_tf_mean_lfc_vs_0h": {tp: float(kin.loc[act_tfs, f"lfc_{tp}_vs_0h"].mean()) for tp, _ in timepoints[1:]},
        "strict25_mean_lfc_vs_0h": {tp: float(kin.loc[s25, f"lfc_{tp}_vs_0h"].mean()) for tp, _ in timepoints[1:]},
    }


def export_tf_guide_effects(target_genes):
    from scipy import sparse
    cells = pd.read_parquet(os.path.join(CACHE, "gse278572_cells_qc.parquet"))
    genes = np.load(os.path.join(CACHE, "gse278572_gex_genes.npy"), allow_pickle=True)
    use = cells.hto.str.endswith("Teff") & cells.sg_target.isin(["KLF2", "FOXO1", "IRF2", "CBFB", "BATF", "Non-Targeting"])
    cells = cells[use].copy()
    selected = np.isin(genes, target_genes)
    counts = sparse.load_npz(os.path.join(CACHE, "gse278572_gex_qc.npz"))[use.to_numpy()][:, selected].toarray()
    cells["set_mean"] = np.log2(1 + counts / cells.gex_umi.to_numpy()[:, None] * 1e4).mean(axis=1)
    rows = []
    for state, group in cells.groupby("hto"):
        ctrl = group[group.sg_target == "Non-Targeting"].groupby("lane").set_mean.agg(["mean", "size"])
        for (tf, guide), g in group[group.sg_target != "Non-Targeting"].groupby(["sg_target", "feature_call"]):
            tr = g.groupby("lane").set_mean.agg(["mean", "size"]).join(ctrl, lsuffix="_t", rsuffix="_c", how="inner")
            effect = np.average(tr.mean_t - tr.mean_c, weights=1/(1/tr.size_t + 1/tr.size_c))
            rows.append(dict(hto=state, tf=tf, guide=guide, effect=effect, measured_genes=selected.sum()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "exp05_tf_physical_guides.tsv"), sep="\t", index=False)


def analyze_tf_relay(cand_sets: dict) -> dict:
    # Link 1: Effect of ACTIVE_6 coactivator perturbation on Quiescence & Activation TFs in GWCD4i, GSE276096, and GSE278572
    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t").set_index("gene")
    edger = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_edger_all.tsv"), sep="\t")
    m12_276 = edger[(edger["cell_type"] == "Teff") & (edger["ko"] == "MED12")].set_index("gene")
    rna_278 = pd.read_csv(os.path.join(OUT_DIR, "exp03_gse278572_rna_effects.tsv"), sep="\t")

    link1_tfs = ["KLF2", "FOXO1", "ETS1", "TCF7", "LEF1", "BACH2", "CBFB", "IRF4", "BATF", "MYC", "STAT5B", "NFKB2"]
    link1 = {}
    for tf in link1_tfs:
        rec = {}
        if tf in gw_a6.index:
            rec["gwcd4i_rest_lfc"] = float(gw_a6.loc[tf, "sgnE_lo_dm"])
            rec["gwcd4i_rest_z"] = float(gw_a6.loc[tf, "z_lo_dm"])
            rec["gwcd4i_48h_lfc"] = float(gw_a6.loc[tf, "sgnE_hi_dm"])
            rec["gwcd4i_48h_z"] = float(gw_a6.loc[tf, "z_hi_dm"])
        if tf in m12_276.index:
            rec["gse276096_rest_lfc"] = float(m12_276.loc[tf, "logFC_rest"])
            rec["gse276096_rest_p"] = float(m12_276.loc[tf, "PValue_rest"])
            rec["gse276096_stim_lfc"] = float(m12_276.loc[tf, "logFC_stim"])
        sub278 = rna_278[(rna_278["gene"] == tf) & (rna_278["sg_target"] == "MED12")].set_index("hto")
        if "Resting_Teff" in sub278.index:
            rec["gse278572_med12_rest_t"] = float(sub278.loc["Resting_Teff", "t_stat"])
        link1[tf] = rec

    # Link 2 & 3A: Genome-wide regulator scan in czi-de-matrices.h5 (5,115 regulators) + 23 key TFs in GWCD4i v3cache
    obs = pd.read_parquet(CZI_OBS)
    rg = pd.read_parquet(CZI_RG)
    rg_syms = rg["response_gene_symbol"].to_numpy()
    s25_m = np.isin(rg_syms, cand_sets["strict_25"])
    p2n_m = np.isin(rg_syms, cand_sets["fdr_p2n"])
    amp_m = np.isin(rg_syms, cand_sets["state_amp_neg"])
    bg_m = ~p2n_m

    with h5py.File(CZI_H5, "r") as f:
        lfc_all = f["layers"]["log_fc"][:]

    reg_rows = []
    for cond_name in ("Rest", "Stim48hr"):
        sub_o = obs[obs["culture_condition"] == cond_name]
        for r in sub_o.itertuples():
            vec = lfc_all[int(r.matrix_row_index), :].astype(np.float64)
            ok = np.isfinite(vec)
            m_p2n = p2n_m & ok
            m_s25 = s25_m & ok
            m_bg = bg_m & ok
            if m_p2n.sum() < 15 or m_s25.sum() < 10:
                continue
            mean_s25 = float(vec[m_s25].mean())
            mean_p2n = float(vec[m_p2n].mean())
            mean_amp = float(vec[amp_m & ok].mean()) if (amp_m & ok).any() else np.nan
            t_stat, p_val = stats.ttest_ind(vec[m_p2n], vec[m_bg], equal_var=False)
            reg_rows.append({
                "condition": cond_name,
                "regulator": str(r.target_gene_symbol),
                "mean_lfc_strict25": mean_s25,
                "mean_lfc_fdr_p2n": mean_p2n,
                "mean_lfc_state_amp_neg": mean_amp,
                "t_fdr_p2n_vs_bg": float(t_stat),
                "p_val": float(p_val),
            })
    del lfc_all

    # Also compute exact same metrics for the 23 TFs in GWCD4i v3cache (so KLF2, STAT5B, IRF4, BACH2, ETS1, MYC are included even if not in CZI!)
    X = np.load(os.path.join(CACHE, "gw_cpm.npy"))
    gn = np.load(os.path.join(CACHE, "gw_genes.npy"), allow_pickle=True).astype(str)
    meta = pd.read_csv(os.path.join(CACHE, "gw_meta.tsv"), sep="\t")
    grp = meta["grp"].to_numpy()
    cnd = meta["cond"].to_numpy()
    dnr = meta["donor"].to_numpy()
    donors = sorted(np.unique(dnr))
    expr_set = set(gw_a6.index)
    em = np.isin(gn, list(expr_set))
    X_ex = X[:, em]
    gn_ex = gn[em]
    p2n_ex = np.isin(gn_ex, cand_sets["fdr_p2n"])
    s25_ex = np.isin(gn_ex, cand_sets["strict_25"])
    amp_ex = np.isin(gn_ex, cand_sets["state_amp_neg"])
    bg_ex = ~p2n_ex

    tfs_v3 = ["KLF2", "FOXO1", "ETS1", "TCF7", "LEF1", "BACH2", "MYB", "IRF4", "BATF", "STAT5B",
              "MYC", "CBFB", "SATB1", "IKZF1", "IKZF2", "NFKB1", "NFKB2", "RELA", "JUNB", "FOS", "GATA3", "TBX21"]
    existing_keys = {(r["condition"], r["regulator"]) for r in reg_rows}
    for cond_name in ("Rest", "Stim48hr"):
        ref_d = {d: X_ex[(grp == "NTC") & (cnd == cond_name) & (dnr == d)].mean(axis=0, dtype=np.float64) for d in donors}
        for tf in tfs_v3:
            if (cond_name, tf) in existing_keys:
                continue
            effs = []
            for d in donors:
                idx = (grp == tf) & (cnd == cond_name) & (dnr == d)
                if idx.any():
                    effs.append(np.log2((X_ex[idx].mean(axis=0, dtype=np.float64) + 1.0) / (ref_d[d] + 1.0)))
            if not effs:
                continue
            vec = np.mean(effs, axis=0)
            t_stat, p_val = stats.ttest_ind(vec[p2n_ex], vec[bg_ex], equal_var=False)
            reg_rows.append({
                "condition": cond_name,
                "regulator": tf,
                "mean_lfc_strict25": float(vec[s25_ex].mean()),
                "mean_lfc_fdr_p2n": float(vec[p2n_ex].mean()),
                "mean_lfc_state_amp_neg": float(vec[amp_ex].mean()),
                "t_fdr_p2n_vs_bg": float(t_stat),
                "p_val": float(p_val),
            })

    df_all_regs = pd.DataFrame(reg_rows)
    df_all_regs["fdr"] = 1.0
    for c_nm in ("Rest", "Stim48hr"):
        m = df_all_regs["condition"] == c_nm
        df_all_regs.loc[m, "fdr"] = bh_fdr(df_all_regs.loc[m, "p_val"].to_numpy())
    df_all_regs.sort_values(["condition", "t_fdr_p2n_vs_bg"], ascending=[True, False]).to_csv(
        os.path.join(OUT_DIR, "exp05_tf_relay_gwcd4i_all_regs.tsv"), sep="\t", index=False
    )

    # Link 2 & 3B: Test ALL perturbations in GSE278572 Perturb-CITE-seq (20 TFs + 6 Mediator/SAGA) on reversing candidates
    c278_rows = []
    for hto_v in ("Resting_Teff", "Stimulated_Teff"):
        sub_h = rna_278[rna_278["hto"] == hto_v]
        for tgt, grp_df in sub_h.groupby("sg_target"):
            s25_df = grp_df[grp_df["gene"].isin(cand_sets["strict_25"])]
            p2n_df = grp_df[grp_df["gene"].isin(cand_sets["fdr_p2n"])]
            amp_df = grp_df[grp_df["gene"].isin(cand_sets["state_amp_neg"])]
            if len(p2n_df) < 10:
                continue
            # One-sample t-test on gene-level t_stat / log2fc_cp10k across reversing genes
            t_25, p_25 = stats.ttest_1samp(s25_df["log2fc_cp10k"].to_numpy(), 0.0) if len(s25_df) >= 5 else (np.nan, np.nan)
            t_p2n, p_p2n = stats.ttest_1samp(p2n_df["log2fc_cp10k"].to_numpy(), 0.0)
            c278_rows.append({
                "hto": hto_v,
                "sg_target": tgt,
                "mean_lfc_strict25": float(s25_df["log2fc_cp10k"].mean()),
                "t_strict25": float(t_25),
                "p_strict25": float(p_25),
                "mean_lfc_fdr_p2n": float(p2n_df["log2fc_cp10k"].mean()),
                "t_fdr_p2n": float(t_p2n),
                "n_measured_fdr_p2n": len(p2n_df),
                "p_fdr_p2n": float(p_p2n),
                "mean_lfc_state_amp_neg": float(amp_df["log2fc_cp10k"].mean()) if len(amp_df) else np.nan,
            })
    df_c278 = pd.DataFrame(c278_rows)
    df_c278["fdr_p2n"] = 1.0
    for hto_v in ("Resting_Teff", "Stimulated_Teff"):
        m = df_c278["hto"] == hto_v
        df_c278.loc[m, "fdr_p2n"] = bh_fdr(df_c278.loc[m, "p_fdr_p2n"].to_numpy())
    df_c278.to_csv(os.path.join(OUT_DIR, "exp05_tf_relay_citeseq_20tfs.tsv"), sep="\t", index=False)

    export_tf_guide_effects(cand_sets["fdr_p2n"])

    # Top Rest derepressors and top Stim48hr attenuators among TFs + regulators
    rest_top = df_all_regs[df_all_regs["condition"] == "Rest"].sort_values("t_fdr_p2n_vs_bg", ascending=False).head(15)
    stim_top = df_all_regs[df_all_regs["condition"] == "Stim48hr"].sort_values("t_fdr_p2n_vs_bg", ascending=True).head(15)
    c278_rest_top = df_c278[df_c278["hto"] == "Resting_Teff"].sort_values("t_fdr_p2n", ascending=False).head(10)
    c278_stim_top = df_c278[df_c278["hto"] == "Stimulated_Teff"].sort_values("t_fdr_p2n", ascending=True).head(10)

    print("[exp05] Top Rest derepressors (GWCD4i):", list(rest_top["regulator"][:10]), flush=True)
    print("[exp05] Top Stim48hr attenuators (GWCD4i):", list(stim_top["regulator"][:10]), flush=True)
    print("[exp05] Top Resting_Teff derepressors (GSE278572):", list(c278_rest_top["sg_target"][:8]), flush=True)
    print("[exp05] Top Stimulated_Teff attenuators (GSE278572):", list(c278_stim_top["sg_target"][:8]), flush=True)

    return {
        "link1_tf_responses_to_coactivator_kd": link1,
        "gwcd4i_top_rest_derepressors": rest_top.to_dict(orient="records"),
        "gwcd4i_top_stim48_attenuators": stim_top.to_dict(orient="records"),
        "citeseq_top_rest_derepressors": c278_rest_top.to_dict(orient="records"),
        "citeseq_top_stim_attenuators": c278_stim_top.to_dict(orient="records"),
    }


def main() -> None:
    t0 = time.time()
    nw, _, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[exp05] compute_guard: busy={busy:.2f}, workers={nw}", flush=True)

    gw_h7 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv"), sep="\t")
    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    cand_sets = {
        "strict_25": sorted(gw_h7.loc[(gw_h7["npos_lo_pool"] == 7) & (gw_h7["npos_hi_pool"] == 0), "gene"].tolist()),
        "strict_a6": sorted(gw_a6.loc[(gw_a6["npos_lo_dm"] == 6) & (gw_a6["npos_hi_dm"] == 0), "gene"].tolist()),
        "fdr_p2n": sorted(gw_a6.loc[gw_a6["fdr_pos_to_neg"], "gene"].tolist()),
        "fdr_n2p": sorted(gw_a6.loc[gw_a6["fdr_neg_to_pos"], "gene"].tolist()),
        "state_amp_neg": sorted(gw_a6.loc[(gw_a6["z_lo_dm"] < -2) & (gw_a6["z_hi_dm"] < -2) & (gw_a6["z_delta_dm"] < -3), "gene"].tolist()),
    }
    expr_genes = gw_a6["gene"].tolist()

    s_chrom = analyze_chromatin(cand_sets, expr_genes)
    s_kin = analyze_kinetics_gse138767(cand_sets)
    s_tf = analyze_tf_relay(cand_sets)

    with open(os.path.join(OUT_DIR, "exp05_summary.json"), "w") as fh:
        json.dump({"chromatin": s_chrom, "kinetics_gse138767": s_kin, "tf_relay": s_tf}, fh, indent=2)
    print(f"[exp05] Complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
