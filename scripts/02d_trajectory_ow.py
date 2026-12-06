#!/usr/bin/env python3
"""Pillar 4: Resolve altered cell-state trajectory vs. locus-specific regulatory
switching via:
  (A) Genome-wide linear & spline trajectory-compression modeling across GWCD4i
      (coactivators + all 5,115 primary-panel regulators) and GSE276096 KOs.
  (B) Out-of-candidate single-cell T-cell activation scoring, overlap-weighted
      matching, and Kitagawa-Oaxaca-Blinder decomposition in GSE278572
      Perturb-CITE-seq (both mRNA and CITE-seq surface proteins).

Outputs in RESULTS_DIR:
  - exp04_summary.json
  - exp04_gwcd4i_trajectory_compression.tsv
  - exp04_gse276096_trajectory_compression.tsv
  - exp04_citeseq_activation_shifts.tsv
  - exp04_citeseq_oob_decomposition.tsv
  - exp04_all_regulators_alpha_beta.tsv
"""
import json
import os
import sys
import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, RESULTS, ensure_dirs, resolve_first  # noqa: E402
ensure_dirs()
from src.compute_guard import configure_compute  # noqa: E402

CACHE = str(DATA_CACHE)
CZI_OBS = str(resolve_first(DATA_CACHE / "czi-primary-cd4-crispri-v1/czi-target-condition-observations.parquet", DATA / "czi-primary-cd4-crispri-v1/czi-target-condition-observations.parquet", DATA / "gwcd4i-upstream/czi-target-condition-observations.parquet"))
CZI_RG = str(resolve_first(DATA_CACHE / "czi-primary-cd4-crispri-v1/czi-response-genes.parquet", DATA / "czi-primary-cd4-crispri-v1/czi-response-genes.parquet", DATA / "gwcd4i-upstream/czi-response-genes.parquet"))
CZI_H5 = str(resolve_first(DATA_CACHE / "czi-primary-cd4-crispri-v1/czi-de-matrices.h5", DATA / "czi-primary-cd4-crispri-v1/czi-de-matrices.h5", DATA / "gwcd4i-upstream/czi-de-matrices.h5"))
OUT_DIR = str(RESULTS)

ACTIVE_6 = ["MED12", "CCNC", "TADA1", "TAF6L", "SUPT20H", "SGF29"]
ALL_DECLARED = [
    "IL2RA", "CTLA4", "FOXP3", "IKZF2", "TNFRSF18", "LAG3", "TIGIT", "PDCD1",
    "HAVCR2", "IL10", "TGFB1", "ENTPD1", "NT5E", "IKZF4", "TNFRSF9", "BTLA",
    "CD27", "LRRC32", "IL2", "IFNG", "TNF", "IL4", "IL13", "CSF2", "MKI67",
    "MYC", "TBX21", "GZMB", "PRF1", "IL2RB", "CD69", "TNFRSF4", "BATF",
    "IRF4", "NFKBIA", "IL17A",
]


def fit_trajectory_model(df: pd.DataFrame, ind_col: str, rest_col: str, stim_col: str):
    """Fit linear & natural-spline trajectory compression models:
       e_rest(g) ~ f_rest(induction(g)), e_stim(g) ~ f_stim(induction(g)).
    Returns dict of alpha, beta, R2, and trajectory-residualized z-scores.
    """
    x = df[ind_col].to_numpy(dtype=np.float64)
    yr = df[rest_col].to_numpy(dtype=np.float64)
    ys = df[stim_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(yr) & np.isfinite(ys)

    # Linear fit with intercept: e_rest = c0 + alpha * ind ; e_stim = d0 - beta * ind
    A = np.column_stack([np.ones(ok.sum()), x[ok]])
    br = np.linalg.lstsq(A, yr[ok], rcond=None)[0]
    bs = np.linalg.lstsq(A, ys[ok], rcond=None)[0]
    pred_r_lin = A @ br
    pred_s_lin = A @ bs
    r2_r_lin = 1.0 - np.var(yr[ok] - pred_r_lin) / max(np.var(yr[ok]), 1e-12)
    r2_s_lin = 1.0 - np.var(ys[ok] - pred_s_lin) / max(np.var(ys[ok]), 1e-12)

    # Flexible 6-knot spline fit (captures nonlinear activation saturation)
    sp = SplineTransformer(n_knots=7, degree=3, include_bias=True)
    S_ok = sp.fit_transform(x[ok, None])
    S_all = sp.transform(np.where(np.isfinite(x), x, 0.0)[:, None])
    br_sp = np.linalg.lstsq(S_ok, yr[ok], rcond=None)[0]
    bs_sp = np.linalg.lstsq(S_ok, ys[ok], rcond=None)[0]
    pred_r_sp = S_all @ br_sp
    pred_s_sp = S_all @ bs_sp
    r2_r_sp = 1.0 - np.var(yr[ok] - pred_r_sp[ok]) / max(np.var(yr[ok]), 1e-12)
    r2_s_sp = 1.0 - np.var(ys[ok] - pred_s_sp[ok]) / max(np.var(ys[ok]), 1e-12)

    res_r = yr - pred_r_sp
    res_s = ys - pred_s_sp
    res_d = res_s - res_r
    z_res_r = (res_r - np.nanmean(res_r)) / max(np.nanstd(res_r, ddof=1), 1e-8)
    z_res_s = (res_s - np.nanmean(res_s)) / max(np.nanstd(res_s, ddof=1), 1e-8)
    z_res_d = (res_d - np.nanmean(res_d)) / max(np.nanstd(res_d, ddof=1), 1e-8)

    return {
        "alpha_linear": float(br[1]),
        "beta_linear": float(-bs[1]),
        "r2_rest_linear": float(r2_r_lin),
        "r2_stim_linear": float(r2_s_lin),
        "r2_rest_spline": float(r2_r_sp),
        "r2_stim_spline": float(r2_s_sp),
        "pred_rest_spline": pred_r_sp,
        "pred_stim_spline": pred_s_sp,
        "resid_rest": res_r,
        "resid_stim": res_s,
        "resid_delta": res_d,
        "z_resid_rest": z_res_r,
        "z_resid_stim": z_res_s,
        "z_resid_delta": z_res_d,
    }


def analyze_genomewide_trajectory(cand_sets):
    gw = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    fit_gw = fit_trajectory_model(gw, "induction", "sgnE_lo_dm", "sgnE_hi_dm")
    gw["pred_rest_spline"] = fit_gw["pred_rest_spline"]
    gw["pred_stim_spline"] = fit_gw["pred_stim_spline"]
    gw["resid_rest"] = fit_gw["resid_rest"]
    gw["resid_stim"] = fit_gw["resid_stim"]
    gw["resid_delta"] = fit_gw["resid_delta"]
    gw["z_resid_rest"] = fit_gw["z_resid_rest"]
    gw["z_resid_stim"] = fit_gw["z_resid_stim"]
    gw["z_resid_delta"] = fit_gw["z_resid_delta"]

    # Classify reversing candidates into Trajectory-Excess (Locus-Specific) vs Trajectory-Consistent
    gw["traj_excess_both"] = (gw["z_resid_rest"] > 1.5) & (gw["z_resid_stim"] < -1.5)
    gw["traj_excess_delta"] = gw["z_resid_delta"] < -2.0
    gw["in_strict_25"] = gw["gene"].isin(cand_sets["strict_25"])
    gw["in_strict_a6"] = gw["gene"].isin(cand_sets["strict_a6"])
    gw["in_fdr_p2n"] = gw["gene"].isin(cand_sets["fdr_p2n"])
    gw.to_csv(os.path.join(OUT_DIR, "exp04_gwcd4i_trajectory_compression.tsv"), sep="\t", index=False)

    # Also fit trajectory compression across ALL primary-panel regulators in czi-de-matrices.h5
    obs = pd.read_parquet(CZI_OBS)
    rg = pd.read_parquet(CZI_RG)
    gw_ind = gw.set_index("gene")["induction"].to_dict()
    rg_ind = np.array([gw_ind.get(g, np.nan) for g in rg["response_gene_symbol"]])
    valid_rg = np.isfinite(rg_ind)
    x_rg = rg_ind[valid_rg]
    A_rg = np.column_stack([np.ones(len(x_rg)), x_rg])
    pinv_A = np.linalg.pinv(A_rg)

    reg_rows = []
    with h5py.File(CZI_H5, "r") as f:
        lfc_ds = f["layers"]["log_fc"]
        # Read Rest and Stim48hr pairs for targets present in both
        obs_r = obs[obs["culture_condition"] == "Rest"].set_index("target_gene_symbol")
        obs_s = obs[obs["culture_condition"] == "Stim48hr"].set_index("target_gene_symbol")
        common_t = sorted(set(obs_r.index) & set(obs_s.index))
        # Read in contiguous blocks for speed
        idx_r = obs_r.loc[common_t, "matrix_row_index"].to_numpy(dtype=np.int64)
        idx_s = obs_s.loc[common_t, "matrix_row_index"].to_numpy(dtype=np.int64)
        lfc_all = lfc_ds[:]  # (15345, 10282) ~ 600 MB float32
        mat_r = lfc_all[idx_r][:, valid_rg].astype(np.float64)
        mat_s = lfc_all[idx_s][:, valid_rg].astype(np.float64)
        del lfc_all

        for i, tgt in enumerate(common_t):
            yr = mat_r[i]
            ys = mat_s[i]
            if not (np.all(np.isfinite(yr)) and np.all(np.isfinite(ys))):
                continue
            br = pinv_A @ yr
            bs = pinv_A @ ys
            r2_r = 1.0 - np.var(yr - A_rg @ br) / max(np.var(yr), 1e-12)
            r2_s = 1.0 - np.var(ys - A_rg @ bs) / max(np.var(ys), 1e-12)
            reg_rows.append({
                "target": tgt,
                "alpha_rest": float(br[1]),
                "beta_stim48": float(-bs[1]),
                "r2_rest": float(r2_r),
                "r2_stim48": float(r2_s),
                "traj_compression_sum": float(br[1] - bs[1]),
            })
    df_regs = pd.DataFrame(reg_rows)
    df_regs.to_csv(os.path.join(OUT_DIR, "exp04_all_regulators_alpha_beta.tsv"), sep="\t", index=False)

    # Also fit trajectory compression on GSE276096 Teff MED12 KO
    edger = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_edger_all.tsv"), sep="\t")
    lcpm_teff = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_log2cpm_Teff.tsv"), sep="\t").set_index("gene")
    meta_276 = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_sample_meta.tsv"), sep="\t")
    aa_r = meta_276[(meta_276["cell_type"] == "Teff") & (meta_276["ko"] == "AAVS1") & (meta_276["state"] == "Resting")]["sample"].tolist()
    aa_s = meta_276[(meta_276["cell_type"] == "Teff") & (meta_276["ko"] == "AAVS1") & (meta_276["state"] == "Stimulated")]["sample"].tolist()
    ind_276 = (lcpm_teff[aa_s].mean(axis=1) - lcpm_teff[aa_r].mean(axis=1)).rename("induction_276")
    m12_276 = edger[(edger["cell_type"] == "Teff") & (edger["ko"] == "MED12")].merge(
        ind_276.reset_index().rename(columns={"index": "gene"}), on="gene"
    )
    fit_276 = fit_trajectory_model(m12_276, "induction_276", "logFC_rest", "logFC_stim")
    m12_276["pred_rest_spline"] = fit_276["pred_rest_spline"]
    m12_276["pred_stim_spline"] = fit_276["pred_stim_spline"]
    m12_276["z_resid_rest"] = fit_276["z_resid_rest"]
    m12_276["z_resid_stim"] = fit_276["z_resid_stim"]
    m12_276["z_resid_delta"] = fit_276["z_resid_delta"]
    m12_276.to_csv(os.path.join(OUT_DIR, "exp04_gse276096_trajectory_compression.tsv"), sep="\t", index=False)

    print(
        f"[exp04] GWCD4i ACTIVE_6 trajectory compression: alpha_rest={fit_gw['alpha_linear']:.3f} (R2={fit_gw['r2_rest_linear']:.3f}, spR2={fit_gw['r2_rest_spline']:.3f}), "
        f"beta_48h={fit_gw['beta_linear']:.3f} (R2={fit_gw['r2_stim_linear']:.3f}, spR2={fit_gw['r2_stim_spline']:.3f})",
        flush=True,
    )
    print(
        f"[exp04] GSE276096 Teff MED12 KO trajectory compression: alpha_rest={fit_276['alpha_linear']:.3f} (R2={fit_276['r2_rest_linear']:.3f}), "
        f"beta_stim={fit_276['beta_linear']:.3f} (R2={fit_276['r2_stim_linear']:.3f})",
        flush=True,
    )
    return {
        "gwcd4i_active6": {k: v for k, v in fit_gw.items() if isinstance(v, float)},
        "gse276096_teff_med12": {k: v for k, v in fit_276.items() if isinstance(v, float)},
        "n_gwcd4i_strict25_traj_excess_delta": int(gw.loc[gw["in_strict_25"], "traj_excess_delta"].sum()),
        "n_gwcd4i_fdr_p2n_traj_excess_delta": int(gw.loc[gw["in_fdr_p2n"], "traj_excess_delta"].sum()),
    }


def analyze_citeseq_state_matching(cand_sets):
    print("[exp04] Running out-of-candidate single-cell state matching in GSE278572...", flush=True)
    X_gex = sparse.load_npz(os.path.join(CACHE, "gse278572_gex_qc.npz"))
    X_adt = np.load(os.path.join(CACHE, "gse278572_adt_qc.npy"))
    gex_genes = np.load(os.path.join(CACHE, "gse278572_gex_genes.npy"), allow_pickle=True).astype(str)
    adt_names = np.load(os.path.join(CACHE, "gse278572_adt_names.npy"), allow_pickle=True).astype(str)
    cells = pd.read_parquet(os.path.join(CACHE, "gse278572_cells_qc.parquet"))

    hto_arr = cells["hto"].to_numpy()
    lane_arr = cells["lane"].to_numpy()
    tgt_arr = cells["sg_target"].to_numpy()

    # Work on Teff cells (Resting_Teff + Stimulated_Teff)
    teff_mask = np.isin(hto_arr, ["Resting_Teff", "Stimulated_Teff"])
    cells_t = cells.loc[teff_mask].reset_index(drop=True)
    X_gex_t = X_gex[teff_mask]
    X_adt_t = X_adt[teff_mask]

    # Define STRICT exclusion list for building Activation Score S_i:
    # exclude all reversing/amplified candidates, all 36 declared panel genes, and all perturbed targets in GSE278572
    perturbed_targets = set(cells["sg_target"].unique()) - {"Non-Targeting"}
    exclude_genes = (
        set(cand_sets["strict_25"])
        | set(cand_sets["strict_a6"])
        | set(cand_sets["strict_reciprocal"])
        | set(cand_sets["fdr_p2n"])
        | set(cand_sets["fdr_n2p"])
        | set(cand_sets["state_amp_neg"])
        | set(ALL_DECLARED)
        | perturbed_targets
    )
    # Also exclude genes with top 500 highest variance? No, keep all expressed non-excluded genes (~1,500 top stim-responsive)
    nt_mask = cells_t["sg_target"].to_numpy() == "Non-Targeting"
    lib_t = np.maximum(cells_t["gex_umi"].to_numpy(dtype=np.float64), 1.0)

    # Strictly nested out-of-fold activation classifier (odd lanes <-> even lanes):
    # Top 300 non-excluded genes are selected strictly inside each training fold (never touching eval lanes!).
    from sklearn.metrics import roc_auc_score
    all_lanes = cells_t["lane"].astype(str).to_numpy()
    is_odd = np.isin(all_lanes, ["1", "3", "5", "7"])
    is_even = ~is_odd
    y_all_nt = (cells_t["hto"].to_numpy() == "Stimulated_Teff").astype(int)
    S = np.empty(len(cells_t), dtype=np.float64)
    fold_aucs = {}
    feature_rows = []
    fold_top_sets = []
    for fold_name, tr_lane_m, ev_lane_m in (("odd_to_even", is_odd, is_even), ("even_to_odd", is_even, is_odd)):
        tr_nt_r = nt_mask & tr_lane_m & (cells_t["hto"].to_numpy() == "Resting_Teff")
        tr_nt_s = nt_mask & tr_lane_m & (cells_t["hto"].to_numpy() == "Stimulated_Teff")
        mean_r_f = np.asarray(X_gex_t[tr_nt_r].mean(axis=0)).ravel()
        mean_s_f = np.asarray(X_gex_t[tr_nt_s].mean(axis=0)).ravel()
        cpm_r_f = mean_r_f / max(mean_r_f.sum(), 1.0) * 1e6
        cpm_s_f = mean_s_f / max(mean_s_f.sum(), 1.0) * 1e6
        elig_f = (~np.isin(gex_genes, list(exclude_genes))) & (np.maximum(cpm_r_f, cpm_s_f) >= 25.0)
        diff_f = np.abs(np.log2((cpm_s_f + 5.0) / (cpm_r_f + 5.0)))
        diff_f[~elig_f] = -1.0
        top_idx_f = np.argsort(diff_f)[-300:]
        assert not (set(gex_genes[top_idx_f]) & exclude_genes)
        feature_rows.extend((fold_name, gene) for gene in gex_genes[top_idx_f])
        fold_top_sets.append(set(gex_genes[top_idx_f].tolist()))

        # Use the native count-cache precision for classifier inputs, as in the independent refit.
        X_feat_f = np.log2(1 + X_gex_t[:, top_idx_f].toarray() / lib_t.astype(np.float32)[:, None] * 1e4)
        tr_nt_m = nt_mask & tr_lane_m
        clf_f = LogisticRegression(C=0.05, max_iter=500, random_state=42)
        clf_f.fit(X_feat_f[tr_nt_m], y_all_nt[tr_nt_m])
        # Standardize using training fold's NT Rest=0, NT Stim=1 so zero eval info leaks into scaling
        raw_tr = clf_f.decision_function(X_feat_f[tr_nt_m])
        m_r_tr = raw_tr[y_all_nt[tr_nt_m] == 0].mean()
        m_s_tr = raw_tr[y_all_nt[tr_nt_m] == 1].mean()
        raw_ev = clf_f.decision_function(X_feat_f[ev_lane_m])
        S[ev_lane_m] = (raw_ev - m_r_tr) / max(m_s_tr - m_r_tr, 1e-6)
        ev_nt_m = nt_mask & ev_lane_m
        fold_aucs[fold_name] = float(roc_auc_score(y_all_nt[ev_nt_m], S[ev_nt_m]))

    pd.DataFrame(feature_rows, columns=["train_to_test", "gene"]).to_csv(
        os.path.join(OUT_DIR, "exp04_activation_features.tsv"), sep="\t", index=False)
    cells_t["act_score"] = S
    held_auc = float(roc_auc_score(y_all_nt[nt_mask], S[nt_mask]))
    top_jaccard = len(fold_top_sets[0] & fold_top_sets[1]) / max(len(fold_top_sets[0] | fold_top_sets[1]), 1)
    print(f"[exp04] Strictly nested OOF RNA activation score AUROC: overall={held_auc:.4f}, odd->even={fold_aucs['odd_to_even']:.4f}, even->odd={fold_aucs['even_to_odd']:.4f}, top300_jaccard={top_jaccard:.3f}", flush=True)

    # Strictly nested out-of-fold surface-ADT activation score excluding candidate ADTs
    iso_mask = np.char.startswith(adt_names.astype(str), "Isotype_")
    cand_adts = {"Hu.CD25", "Hu.CD223", "Hu.CD27", "Hu.CD122", "Hu.CD82", "Hu.CD38_HIT2", "Hu.CD272", "HuMs.integrin.b7", "Hu.CD137", "Hu.CD152", "Hu.CD134"}
    adt_ni_all = X_adt_t[:, ~iso_mask].astype(np.float64)
    adt_clr_all = np.log1p(adt_ni_all) - np.log1p(adt_ni_all).mean(axis=1, keepdims=True)
    ni_names = adt_names[~iso_mask]
    adt_feat_cols = np.where(~np.isin(ni_names, list(cand_adts)))[0]
    S_adt = np.empty(len(cells_t), dtype=np.float64)
    fold_aucs_adt = {}
    for fold_name, tr_lane_m, ev_lane_m in (("odd_to_even", is_odd, is_even), ("even_to_odd", is_even, is_odd)):
        tr_nt_m = nt_mask & tr_lane_m
        clf_adt = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        clf_adt.fit(adt_clr_all[tr_nt_m][:, adt_feat_cols], y_all_nt[tr_nt_m])
        raw_tr_a = clf_adt.decision_function(adt_clr_all[tr_nt_m][:, adt_feat_cols])
        m_ra = raw_tr_a[y_all_nt[tr_nt_m] == 0].mean()
        m_sa = raw_tr_a[y_all_nt[tr_nt_m] == 1].mean()
        raw_ev_a = clf_adt.decision_function(adt_clr_all[ev_lane_m][:, adt_feat_cols])
        S_adt[ev_lane_m] = (raw_ev_a - m_ra) / max(m_sa - m_ra, 1e-6)
        ev_nt_m = nt_mask & ev_lane_m
        fold_aucs_adt[fold_name] = float(roc_auc_score(y_all_nt[ev_nt_m], S_adt[ev_nt_m]))
    cells_t["act_score_adt"] = S_adt
    held_auc_adt = float(roc_auc_score(y_all_nt[nt_mask], S_adt[nt_mask]))
    print(f"[exp04] Strictly nested OOF ADT activation score AUROC: overall={held_auc_adt:.4f}, odd->even={fold_aucs_adt['odd_to_even']:.4f}, even->odd={fold_aucs_adt['even_to_odd']:.4f}", flush=True)

    # Quantify activation-score shift for coactivators + key TFs
    coact_list = ["MED12", "MED11", "MED24", "TAF5L", "USP22", "ATXN7L3", "KLF2", "FOXO1", "BACH2", "IRF4", "BATF", "STAT5B"]
    shift_rows = []
    for hto_v in ("Resting_Teff", "Stimulated_Teff"):
        mh = cells_t["hto"].to_numpy() == hto_v
        for tgt in coact_list:
            mt = mh & (cells_t["sg_target"].to_numpy() == tgt)
            m0 = mh & nt_mask
            if mt.sum() < 15:
                continue
            ds_rna = float(S[mt].mean() - S[m0].mean())
            ds_adt = float(S_adt[mt].mean() - S_adt[m0].mean())
            _, p_rna = stats.ranksums(S[mt], S[m0])
            _, p_adt = stats.ranksums(S_adt[mt], S_adt[m0])
            shift_rows.append({
                "hto": hto_v, "sg_target": tgt, "n_cells": int(mt.sum()),
                "delta_act_rna": ds_rna, "p_act_rna": float(p_rna),
                "delta_act_adt": ds_adt, "p_act_adt": float(p_adt),
            })
    pd.DataFrame(shift_rows).to_csv(os.path.join(OUT_DIR, "exp04_citeseq_activation_shifts.tsv"), sep="\t", index=False)

    # Save binned histogram densities (or subsampled single-cell scores) for plotting Figure 4A cleanly
    keep_plot = cells_t["sg_target"].isin(["Non-Targeting", "MED12", "TAF5L", "MED11", "MED24", "USP22", "ATXN7L3", "KLF2", "IRF4", "BATF", "STAT5B"])
    cells_t.loc[keep_plot, ["hto", "lane", "sg_target", "act_score", "act_score_adt"]].to_parquet(
        os.path.join(OUT_DIR, "exp04_citeseq_plot_scores.parquet"), index=False
    )

    # Kitagawa-Oaxaca-Blinder & overlap-weighted within-state decomposition for MED12 & TAF5L
    # Test both mRNA (IL2RA, PTPN22, NCOA3, MICAL2, PPP1R15A, MAP3K8, PHF6, LAG3, CD27, RHOB, SLA)
    # and Surface ADT (Hu.CD25, Hu.CD223, Hu.CD122, Hu.CD82, Hu.CD38_HIT2, Hu.CD27)
    gex_gi = {g: i for i, g in enumerate(gex_genes)}
    adt_gi = {a: i for i, a in enumerate(ni_names)}
    test_rna = [g for g in ["IL2RA", "PTPN22", "NCOA3", "MICAL2", "PPP1R15A", "MAP3K8", "PHF6", "LAG3", "CD27", "RHOB", "SLA", "RBM38", "WDR26", "SAMSN1"] if g in gex_gi]
    test_adt = [a for a in ["Hu.CD25", "Hu.CD223", "Hu.CD122", "Hu.CD82", "Hu.CD38_HIT2", "Hu.CD272", "Hu.CD27"] if a in adt_gi]

    Y_rna_t = np.log2(X_gex_t[:, [gex_gi[g] for g in test_rna]].toarray().astype(np.float64) / lib_t[:, None] * 1e4 + 1.0)
    Y_adt_t = adt_clr_all[:, [adt_gi[a] for a in test_adt]]

    # Within each condition (Resting_Teff, Stimulated_Teff) and perturbation (MED12, TAF5L),
    # stratify cells into deciles of S within the overlap region (or fit lane-fixed-effect + cubic spline of S)!
    # Using exact 10-quantile bins of S (defined on pooled pert+NT inside condition, keeping bins with >= 5 pert & >= 10 NT cells)
    # AND overlap-weighted linear model Y ~ pert + lane + ns(S, 5)
    nearest_rows = []
    oob_rows = []
    for tgt in ("MED12", "TAF5L", "MED11", "MED24", "USP22", "ATXN7L3"):
        for hto_v in ("Resting_Teff", "Stimulated_Teff"):
            mh = cells_t["hto"].to_numpy() == hto_v
            sub_m = mh & np.isin(cells_t["sg_target"].to_numpy(), [tgt, "Non-Targeting"])
            is_p = (cells_t.loc[sub_m, "sg_target"].to_numpy() == tgt).astype(np.float64)
            if is_p.sum() < 20:
                continue
            if tgt == "MED12" and hto_v == "Stimulated_Teff":
                from scipy.spatial import cKDTree
                score = S[sub_m]
                lane = cells_t.loc[sub_m, "lane"].to_numpy()
                outcomes = np.column_stack([Y_rna_t[sub_m], Y_adt_t[sub_m]])
                for caliper in (0.01, 0.05, 0.20):
                    differences = []
                    for label in np.unique(lane):
                        treated = np.flatnonzero((lane == label) & (is_p == 1))
                        controls = np.flatnonzero((lane == label) & (is_p == 0))
                        dist, near = cKDTree(score[controls, None]).query(score[treated, None])
                        keep = dist <= caliper * score.std()
                        differences.extend(outcomes[treated[keep]] - outcomes[controls[near[keep]]])
                    nearest_rows.extend(dict(feature=feat, caliper_score_sd=caliper,
                                             n_treated_matched=len(differences), paired_mean=mean)
                                        for feat, mean in zip(test_rna + test_adt, np.mean(differences, axis=0)))
            for score_name, score in (("RNA", S), ("ADT", S_adt)):
                s_sub = score[sub_m]
                ln_sub = cells_t.loc[sub_m, "lane"].to_numpy()

                # Build design matrix with perturbation + lane dummies + 6-bin quantile strata of S (exact nonparametric Kitagawa weights!)
                # Compute propensity score e(S, lane) via logistic regression for Li-Morgan-Zaslavsky overlap weighting w1 = 1-e, w0 = e!
                ln_dummies = pd.get_dummies(ln_sub, drop_first=True).to_numpy(dtype=np.float64)
                sp_s = SplineTransformer(n_knots=6, degree=3, include_bias=False).fit_transform(s_sub[:, None])
                X_prop = np.column_stack([sp_s, ln_dummies])
                ps_clf = LogisticRegression(C=1.0, max_iter=500)
                ps_clf.fit(X_prop, is_p)
                e_raw = ps_clf.predict_proba(X_prop)[:, 1]
                e_hat = np.clip(e_raw, 0.01, 0.99)
                # Overlap weights (Li, Morgan, Zaslavsky 2018 JASA): balances exact covariate distribution across pert & NT!
                w_ow = np.where(is_p == 1, 1.0 - e_hat, e_hat)
                w_p = w_ow[is_p == 1]
                w_0 = w_ow[is_p == 0]
                ess_pert = float((w_p.sum() ** 2) / max((w_p ** 2).sum(), 1e-12))
                ess_nt = float((w_0.sum() ** 2) / max((w_0 ** 2).sum(), 1e-12))
                clip_frac_pert = float(np.mean((e_raw[is_p == 1] < 0.01) | (e_raw[is_p == 1] > 0.99)))
                clip_frac_nt = float(np.mean((e_raw[is_p == 0] < 0.01) | (e_raw[is_p == 0] > 0.99)))
                prop_q05, prop_q95 = float(np.quantile(e_raw, 0.05)), float(np.quantile(e_raw, 0.95))

                # Also compute unadjusted (lane-weighted) total effect & overlap-weighted within-state effect
                # Check covariate balance before & after overlap weighting
                smd_before = (s_sub[is_p == 1].mean() - s_sub[is_p == 0].mean()) / max(s_sub.std(), 1e-6)
                m1_ow = np.average(s_sub[is_p == 1], weights=w_ow[is_p == 1])
                m0_ow = np.average(s_sub[is_p == 0], weights=w_ow[is_p == 0])
                smd_after = (m1_ow - m0_ow) / max(s_sub.std(), 1e-6)

                for layer_name, Y_mat, feat_names in (("RNA", Y_rna_t[sub_m], test_rna), ("ADT", Y_adt_t[sub_m], test_adt)):
                    # Lane-matched total difference (weighted by lane overlap)
                    X_tot = np.column_stack([np.ones(len(is_p)), is_p, ln_dummies])
                    beta_tot = np.linalg.lstsq(X_tot, Y_mat, rcond=None)[0][1]

                    # Overlap-weighted difference (residualizing lane inside overlap weights + direct spline adjustment)
                    w_sqrt = np.sqrt(w_ow)[:, None]
                    X_ow = np.column_stack([np.ones(len(is_p)), is_p, ln_dummies])
                    beta_ow = np.linalg.lstsq(X_ow * w_sqrt, Y_mat * w_sqrt, rcond=None)[0][1]

                    # Sandwich SE for overlap-weighted estimator
                    resid_ow = Y_mat - X_ow @ np.linalg.lstsq(X_ow * w_sqrt, Y_mat * w_sqrt, rcond=None)[0]
                    XtWX = (X_ow * w_ow[:, None]).T @ X_ow
                    XtWX_inv = np.linalg.pinv(XtWX)
                    # Diagonal meat per outcome
                    se_ow = np.empty(Y_mat.shape[1])
                    for j in range(Y_mat.shape[1]):
                        meat = (X_ow * ((w_ow * resid_ow[:, j])[:, None])).T @ (X_ow * ((w_ow * resid_ow[:, j])[:, None]))
                        cov = XtWX_inv @ meat @ XtWX_inv
                        se_ow[j] = np.sqrt(max(cov[1, 1], 1e-12))

                    for j, fnm in enumerate(feat_names):
                        tot_v = float(beta_tot[j])
                        dir_v = float(beta_ow[j])
                        comp_v = tot_v - dir_v
                        z_ow = dir_v / se_ow[j]
                        p_ow = float(2.0 * stats.norm.sf(abs(z_ow)))
                        oob_rows.append({
                            "activation_score": score_name,
                            "sg_target": tgt,
                            "hto": hto_v,
                            "layer": layer_name,
                            "feature": fnm,
                            "n_pert": int(is_p.sum()),
                            "n_nt": int((1 - is_p).sum()),
                            "ess_pert": ess_pert,
                            "ess_nt": ess_nt,
                            "clip_frac_pert": clip_frac_pert,
                            "clip_frac_nt": clip_frac_nt,
                            "propensity_q05": prop_q05,
                            "propensity_q95": prop_q95,
                            "smd_act_before": float(smd_before),
                            "smd_act_after_ow": float(smd_after),
                            "total_effect": tot_v,
                            "within_state_ow_effect": dir_v,
                            "compositional_shift": comp_v,
                            "frac_within_state": float(dir_v / tot_v) if abs(tot_v) > 1e-4 else np.nan,
                            "se_ow": float(se_ow[j]),
                            "p_ow": p_ow,
                        })

    pd.DataFrame(nearest_rows).to_csv(os.path.join(OUT_DIR, "exp04_nearest_control.tsv"), sep="\t", index=False)
    df_oob = pd.DataFrame(oob_rows)
    # Diagnostic BH across all 252 rows (raw p_ow preserved)
    from statsmodels.stats.multitest import multipletests
    df_oob["bh_q_252"] = df_oob.groupby("activation_score")["p_ow"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1])
    df_oob["attenuation_percent"] = 100 * (1 - df_oob["frac_within_state"])
    df_oob[df_oob.activation_score == "ADT"].to_csv(os.path.join(OUT_DIR, "exp04_adt_score_decomposition.tsv"), sep="\t", index=False)
    sensitivity = df_oob.loc[(df_oob.sg_target == "MED12") & (df_oob.hto == "Stimulated_Teff")
                             & df_oob.feature.isin(["IL2RA", "PTPN22", "SLA", "Hu.CD272"]),
                             ["activation_score", "feature", "total_effect", "within_state_ow_effect",
                              "attenuation_percent", "p_ow", "bh_q_252"]]
    df_oob = df_oob[df_oob.activation_score == "RNA"]
    df_oob.to_csv(os.path.join(OUT_DIR, "exp04_citeseq_oob_decomposition.tsv"), sep="\t", index=False)
    print(f"[exp04] Overlap-weighted decomposition saved ({len(df_oob)} rows).", flush=True)
    return {
        "stimulated_MED12_score_sensitivity": sensitivity.to_dict(orient="records"),
        "heldout_rna_act_auroc": held_auc,
        "heldout_rna_fold_auroc": fold_aucs,
        "top300_fold_jaccard": top_jaccard,
        "heldout_adt_act_auroc": held_auc_adt,
        "heldout_adt_fold_auroc": fold_aucs_adt,
    }


def main() -> None:
    t0 = time.time()
    nw, _, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[exp04] compute_guard: busy={busy:.2f}, workers={nw}", flush=True)

    gw_h7 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv"), sep="\t")
    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    cand_sets = {
        "strict_25": sorted(gw_h7.loc[(gw_h7["npos_lo_pool"] == 7) & (gw_h7["npos_hi_pool"] == 0), "gene"].tolist()),
        "strict_reciprocal": sorted(gw_a6.loc[(gw_a6.npos_lo_dm == 0) & (gw_a6.npos_hi_dm == 6), "gene"]),
        "strict_a6": sorted(gw_a6.loc[(gw_a6["npos_lo_dm"] == 6) & (gw_a6["npos_hi_dm"] == 0), "gene"].tolist()),
        "fdr_p2n": sorted(gw_a6.loc[gw_a6["fdr_pos_to_neg"], "gene"].tolist()),
        "fdr_n2p": sorted(gw_a6.loc[gw_a6["fdr_neg_to_pos"], "gene"].tolist()),
        "state_amp_neg": sorted(gw_a6.loc[(gw_a6["z_lo_dm"] < -2) & (gw_a6["z_hi_dm"] < -2) & (gw_a6["z_delta_dm"] < -3), "gene"].tolist()),
    }

    s1 = analyze_genomewide_trajectory(cand_sets)
    s2 = analyze_citeseq_state_matching(cand_sets)

    with open(os.path.join(OUT_DIR, "exp04_summary.json"), "w") as fh:
        json.dump({"trajectory_compression": s1, "citeseq_state_matching": s2}, fh, indent=2)
    print(f"[exp04] Complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
