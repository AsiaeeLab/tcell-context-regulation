#!/usr/bin/env python3
"""Pillar 3: Independent replication across arrayed CRISPR-Cas9 KO bulk RNA-seq
(GSE276096, 96 libraries) and single-cell Perturb-CITE-seq RNA + surface
proteins (GSE278572, Mediator + SAGA + 20 TFs).

Outputs in RESULTS_DIR:
  - exp03_summary.json
  - exp03_gse276096_candidates.tsv
  - exp03_gse276096_submodule_summary.tsv
  - exp03_gse278572_rna_effects.tsv
  - exp03_gse278572_adt_effects.tsv
  - exp03_gse278572_saga_med_set_replication.tsv
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, RESULTS, ensure_dirs  # noqa: E402
ensure_dirs()
from src.compute_guard import configure_compute  # noqa: E402

CACHE = str(DATA_CACHE)
GSE276_COUNTS = str(DATA / "gse276096/GSE276096_dedup_counts_all.csv.gz")
GSE278_FEAT = str(DATA / "gse278572/GSE278572_features.tsv.gz")
OUT_DIR = str(RESULTS)
R_SCRIPT = str(PKG_ROOT / "src/r/exp03a_edger_gse276096.R")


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


def build_ensembl_symbol_map() -> str:
    """Create unified Ensembl ID -> HGNC symbol map for GSE276096."""
    feat = pd.read_csv(GSE278_FEAT, sep="\t", header=None, names=["id", "name", "ftype"])
    gex = feat[feat["ftype"] == "Gene Expression"][["id", "name"]].rename(columns={"id": "ensembl_id", "name": "symbol"})
    gw_ids = np.load(os.path.join(CACHE, "gw_gene_ids.npy"), allow_pickle=True).astype(str)
    gw_syms = np.load(os.path.join(CACHE, "gw_genes.npy"), allow_pickle=True).astype(str)
    gw_df = pd.DataFrame({"ensembl_id": gw_ids, "symbol": gw_syms})
    merged = pd.concat([gw_df, gex], ignore_index=True).drop_duplicates("ensembl_id")
    out_map = os.path.join(CACHE, "ensembl_to_symbol.tsv")
    if os.path.exists(out_map) and pd.read_csv(out_map, sep="\t", keep_default_na=False).equals(merged.fillna("").reset_index(drop=True)):
        return out_map
    merged.to_csv(out_map, sep="\t", index=False)
    return out_map


def matched_gene_set_test(
    df_ko: pd.DataFrame,
    lcpm_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    ct: str,
    target_genes: list,
    n_perm: int = 5000,
    seed: int = 20261116,
) -> dict:
    """Test target_genes against 5,000 baseline-CPM and stimulation-induction matched sets."""
    sub_m = meta_df[(meta_df["cell_type"] == ct) & (meta_df["ko"] == "AAVS1")]
    rest_cols = sub_m.loc[sub_m["state"] == "Resting", "sample"].tolist()
    stim_cols = sub_m.loc[sub_m["state"] == "Stimulated", "sample"].tolist()
    lcpm_idx = lcpm_df.set_index("gene")
    base_rest = lcpm_idx[rest_cols].mean(axis=1)
    stim_ind = lcpm_idx[stim_cols].mean(axis=1) - base_rest

    df_m = df_ko.merge(
        pd.DataFrame({"gene": base_rest.index, "base_rest": base_rest.values, "stim_ind": stim_ind.values}),
        on="gene",
        how="inner",
    )
    in_set = df_m["gene"].isin(target_genes).to_numpy()
    k = int(in_set.sum())
    if k < 5:
        return {"n_tested": k}

    # Standardize matching covariates and find 50 nearest background controls per target gene
    b_z = (df_m["base_rest"].to_numpy() - df_m["base_rest"].mean()) / max(df_m["base_rest"].std(), 1e-6)
    i_z = (df_m["stim_ind"].to_numpy() - df_m["stim_ind"].mean()) / max(df_m["stim_ind"].std(), 1e-6)
    bg_idx = np.where(~in_set)[0]
    tgt_idx = np.where(in_set)[0]
    nn_pools = []
    for ti in tgt_idx:
        d2 = (b_z[bg_idx] - b_z[ti]) ** 2 + (i_z[bg_idx] - i_z[ti]) ** 2
        top50 = bg_idx[np.argsort(d2)[:50]]
        nn_pools.append(top50)

    lfc_r = df_m["logFC_rest"].to_numpy()
    lfc_s = df_m["logFC_stim"].to_numpy()
    lfc_i = df_m["logFC_interaction"].to_numpy()

    obs_r = float(lfc_r[tgt_idx].mean())
    obs_s = float(lfc_s[tgt_idx].mean())
    obs_i = float(lfc_i[tgt_idx].mean())
    obs_flip = float(np.mean((lfc_r[tgt_idx] > 0) & (lfc_s[tgt_idx] < 0)))

    rng = np.random.default_rng(seed)
    null_r = np.empty(n_perm)
    null_s = np.empty(n_perm)
    null_i = np.empty(n_perm)
    null_flip = np.empty(n_perm)
    for b in range(n_perm):
        picks = np.array([rng.choice(pool) for pool in nn_pools])
        null_r[b] = lfc_r[picks].mean()
        null_s[b] = lfc_s[picks].mean()
        null_i[b] = lfc_i[picks].mean()
        null_flip[b] = np.mean((lfc_r[picks] > 0) & (lfc_s[picks] < 0))

    # Wilcoxon on non-null background vs target genes
    _, p_wil_i = stats.ranksums(lfc_i[tgt_idx], lfc_i[bg_idx], alternative="less")
    return {
        "n_tested": k,
        "obs_mean_logFC_rest": obs_r,
        "null_mean_logFC_rest": float(null_r.mean()),
        "p_matched_rest_gt": float((1 + (null_r >= obs_r).sum()) / (n_perm + 1)),
        "obs_mean_logFC_stim": obs_s,
        "null_mean_logFC_stim": float(null_s.mean()),
        "p_matched_stim_lt": float((1 + (null_s <= obs_s).sum()) / (n_perm + 1)),
        "obs_mean_interaction": obs_i,
        "null_mean_interaction": float(null_i.mean()),
        "p_matched_interaction_lt": float((1 + (null_i <= obs_i).sum()) / (n_perm + 1)),
        "p_wilcoxon_interaction_lt": float(p_wil_i),
        "obs_frac_flip_p2n": obs_flip,
        "null_frac_flip_p2n": float(null_flip.mean()),
        "p_matched_flip_gt": float((1 + (null_flip >= obs_flip).sum()) / (n_perm + 1)),
    }


def analyze_gse276096(strict_25, strict_a6, fdr_p2n, fdr_n2p, state_amp_neg):
    print("[exp03] Running R edgeR pipeline on GSE276096...", flush=True)
    map_path = build_ensembl_symbol_map()
    cmd = ["Rscript", R_SCRIPT, GSE276_COUNTS, map_path, os.path.join(OUT_DIR, "exp01_census_summary.json"), OUT_DIR]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stdout.strip(), flush=True)

    edger = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_edger_all.tsv"), sep="\t")
    donors_df = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_donor_contrasts.tsv"), sep="\t")
    meta_df = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_sample_meta.tsv"), sep="\t")
    lcpm_teff = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_log2cpm_Teff.tsv"), sep="\t")
    lcpm_treg = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_log2cpm_Treg.tsv"), sep="\t")

    discovery = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    reciprocal = discovery.loc[(discovery.npos_lo_dm == 0) & (discovery.npos_hi_dm == 6), "gene"].tolist()
    cand_union = sorted(set(reciprocal + strict_25 + strict_a6 + fdr_p2n + fdr_n2p + state_amp_neg + ["IL2RA", "PTPN22", "LAG3", "CD27", "IL2"]))
    sub = edger[edger["gene"].isin(cand_union)].copy()

    # Exact donor counts & per-donor paired contrasts
    d_sub = donors_df[donors_df["gene"].isin(cand_union)].copy()
    d_sub["flip_p2n"] = (d_sub["d_rest"] > 0) & (d_sub["d_stim"] < 0)
    d_sub["int_neg"] = d_sub["d_int"] < 0
    d_counts = (
        d_sub.groupby(["cell_type", "ko", "gene"])
        .agg(
            n_donors=("donor", "count"),
            n_donors_flip_p2n=("flip_p2n", "sum"),
            n_donors_int_neg=("int_neg", "sum"),
        )
        .reset_index()
    )
    d_wide_r = d_sub.pivot(index=["cell_type", "ko", "gene"], columns="donor", values="d_rest").add_suffix("_rest").reset_index()
    d_wide_s = d_sub.pivot(index=["cell_type", "ko", "gene"], columns="donor", values="d_stim").add_suffix("_stim").reset_index()
    sub = sub.merge(d_counts, on=["cell_type", "ko", "gene"], how="left")
    sub = sub.merge(d_wide_r, on=["cell_type", "ko", "gene"], how="left")
    sub = sub.merge(d_wide_s, on=["cell_type", "ko", "gene"], how="left")
    sub["in_strict_25"] = sub["gene"].isin(strict_25)
    sub["in_strict_a6"] = sub["gene"].isin(strict_a6)
    sub["in_strict_a6_n2p"] = sub["gene"].isin(reciprocal)
    sub["in_fdr_p2n"] = sub["gene"].isin(fdr_p2n)
    sub["in_fdr_n2p"] = sub["gene"].isin(fdr_n2p)
    sub["in_state_amp_neg"] = sub["gene"].isin(state_amp_neg)

    # Candidate-set BH-FDR within each (cell_type, ko) across strict_25 and fdr_p2n
    sub["FDR_int_strict25"] = np.nan
    sub["FDR_int_fdr_p2n"] = np.nan
    for (ct, ko), grp_idx in sub.groupby(["cell_type", "ko"]).groups.items():
        m25 = sub.loc[grp_idx, "in_strict_25"]
        if m25.any():
            sub.loc[grp_idx[m25.to_numpy()], "FDR_int_strict25"] = bh_fdr(sub.loc[grp_idx[m25.to_numpy()], "PValue_interaction"].to_numpy())
        mp2n = sub.loc[grp_idx, "in_fdr_p2n"]
        if mp2n.any():
            sub.loc[grp_idx[mp2n.to_numpy()], "FDR_int_fdr_p2n"] = bh_fdr(sub.loc[grp_idx[mp2n.to_numpy()], "PValue_interaction"].to_numpy())

    sub.to_csv(os.path.join(OUT_DIR, "exp03_gse276096_candidates.tsv"), sep="\t", index=False)

    # Set-level replication & Mediator submodule comparison (Teff and Treg across all 6 KOs + AAVS1 null)
    kos_all = ["MED12", "MED14", "MED11", "MED31", "MED24", "MED30", "AAVS1_1_vs_3"]
    submod_rows = []
    set_tests = {}
    for ct, lcpm in (("Teff", lcpm_teff), ("Treg", lcpm_treg)):
        set_tests[ct] = {}
        for ko in kos_all:
            df_ko = edger[(edger["cell_type"] == ct) & (edger["ko"] == ko)]
            t25 = matched_gene_set_test(df_ko, lcpm, meta_df, ct, strict_25, n_perm=5000, seed=20261116)
            tp2n = matched_gene_set_test(df_ko, lcpm, meta_df, ct, fdr_p2n, n_perm=5000, seed=20261117)
            ta6 = matched_gene_set_test(df_ko, lcpm, meta_df, ct, strict_a6, n_perm=5000, seed=20261118)
            set_tests[ct][ko] = {"strict_25": t25, "strict_active6": ta6, "fdr_p2n": tp2n}
            submod_rows.append({
                "cell_type": ct,
                "ko": ko,
                "n_tested_25": t25.get("n_tested", 0),
                "mean_rest_25": t25.get("obs_mean_logFC_rest", np.nan),
                "p_matched_rest_25": t25.get("p_matched_rest_gt", np.nan),
                "mean_stim_25": t25.get("obs_mean_logFC_stim", np.nan),
                "p_matched_stim_25": t25.get("p_matched_stim_lt", np.nan),
                "mean_int_25": t25.get("obs_mean_interaction", np.nan),
                "p_matched_int_25": t25.get("p_matched_interaction_lt", np.nan),
                "frac_flip_25": t25.get("obs_frac_flip_p2n", np.nan),
                "p_matched_flip_25": t25.get("p_matched_flip_gt", np.nan),
                "n_tested_fdr_p2n": tp2n.get("n_tested", 0),
                "mean_rest_fdr_p2n": tp2n.get("obs_mean_logFC_rest", np.nan),
                "mean_stim_fdr_p2n": tp2n.get("obs_mean_logFC_stim", np.nan),
                "mean_int_fdr_p2n": tp2n.get("obs_mean_interaction", np.nan),
                "p_matched_int_fdr_p2n": tp2n.get("p_matched_interaction_lt", np.nan),
                "frac_flip_fdr_p2n": tp2n.get("obs_frac_flip_p2n", np.nan),
                "p_matched_flip_fdr_p2n": tp2n.get("p_matched_flip_gt", np.nan),
                "n_tested_72": ta6.get("n_tested", 0),
                "mean_rest_72": ta6.get("obs_mean_logFC_rest", np.nan),
                "p_matched_rest_72": ta6.get("p_matched_rest_gt", np.nan),
                "mean_stim_72": ta6.get("obs_mean_logFC_stim", np.nan),
                "p_matched_stim_72": ta6.get("p_matched_stim_lt", np.nan),
                "mean_int_72": ta6.get("obs_mean_interaction", np.nan),
                "p_matched_int_72": ta6.get("p_matched_interaction_lt", np.nan),
                "frac_flip_72": ta6.get("obs_frac_flip_p2n", np.nan),
                "p_matched_flip_72": ta6.get("p_matched_flip_gt", np.nan),
            })

    df_submod = pd.DataFrame(submod_rows)
    df_submod.to_csv(os.path.join(OUT_DIR, "exp03_gse276096_submodule_summary.tsv"), sep="\t", index=False)

    # Extract concise summary of Teff MED12 KO replication on strict_25 & key loci
    teff_m12_25 = sub[(sub["cell_type"] == "Teff") & (sub["ko"] == "MED12") & (sub["in_strict_25"])]
    teff_m12_p2n = sub[(sub["cell_type"] == "Teff") & (sub["ko"] == "MED12") & (sub["in_fdr_p2n"])]
    print(
        f"[exp03] GSE276096 Teff MED12 KO: strict_25 tested={len(teff_m12_25)}, "
        f"reversing (+ -> -)={int(((teff_m12_25['logFC_rest'] > 0) & (teff_m12_25['logFC_stim'] < 0)).sum())}, "
        f"neg interaction (P<0.05)={int(((teff_m12_25['logFC_interaction'] < 0) & (teff_m12_25['PValue_interaction'] < 0.05)).sum())}, "
        f"FDR_p2n tested={len(teff_m12_p2n)}, set-level p_int={set_tests['Teff']['MED12']['fdr_p2n']['p_matched_interaction_lt']:.4g}",
        flush=True,
    )
    return {
        "set_tests": set_tests,
        "teff_med12_strict25_tested": int(len(teff_m12_25)),
        "teff_med12_strict25_flip_p2n": int(((teff_m12_25["logFC_rest"] > 0) & (teff_m12_25["logFC_stim"] < 0)).sum()),
        "teff_med12_strict25_int_neg_p05": int(((teff_m12_25["logFC_interaction"] < 0) & (teff_m12_25["PValue_interaction"] < 0.05)).sum()),
        "teff_med12_strict25_int_neg_fdr10": int(((teff_m12_25["logFC_interaction"] < 0) & (teff_m12_25["FDR_int_strict25"] < 0.10)).sum()),
        "teff_med12_fdr_p2n_tested": int(len(teff_m12_p2n)),
        "teff_med12_fdr_p2n_flip": int(((teff_m12_p2n["logFC_rest"] > 0) & (teff_m12_p2n["logFC_stim"] < 0)).sum()),
    }


def validate_surface(df_adt, cache=CACHE):
    """Teff MED12 directional intersection; NT pairs are compared with the other seven guides."""
    from itertools import combinations
    cells = pd.read_parquet(os.path.join(cache, "gse278572_cells_qc.parquet"))
    mask = cells.hto.isin(["Resting_Teff", "Stimulated_Teff"]) & cells.sg_target.isin(["MED12", "Non-Targeting"])
    counts = np.load(os.path.join(cache, "gse278572_adt_qc.npy"), mmap_mode="r")[mask]
    cells = cells[mask].reset_index(drop=True)
    names = np.load(os.path.join(cache, "gse278572_adt_names.npy"), allow_pickle=True).astype(str)
    iso = np.char.startswith(names, "Isotype_")
    log = np.log1p(counts.astype(float))
    raw = log[:, ~iso]
    values = np.stack([raw - raw.mean(1, keepdims=True),
                       (raw - log[:, iso].mean(1, keepdims=True)) / np.log(2),
                       raw / np.log(2)], axis=1)
    states = ["Resting_Teff", "Stimulated_Teff"]
    grouped = {}
    for (state, lane, guide), rows in cells.groupby(["hto", "lane", "feature_call"]):
        grouped[state, lane, guide] = (len(rows), values[rows.index].sum(0))

    def contrast(treat, controls):
        eff = []
        for state in states:
            diff, weights = [], []
            for lane in sorted(cells.lane.unique()):
                groups = [[grouped[state, lane, g] for g in guides if (state, lane, g) in grouped]
                          for guides in [treat, controls]]
                n, m = [sum(k for k, _ in group) for group in groups]
                if n >= 3 and m >= 10:
                    target, ref = [sum(v for _, v in group) / size for group, size in zip(groups, (n, m))]
                    diff.append(target - ref)
                    weights.append(n*m/(n+m))
            eff.append(np.average(diff, weights=weights, axis=0))
        return np.stack(eff)

    def screen(e):
        return (e[0, 0] > .02) & (e[1, 0] < -.02) & (e[0, 1] > 0) & (e[1, 1] < 0)

    nt = sorted(cells.loc[cells.sg_target == "Non-Targeting", "feature_call"].unique())
    med = sorted(cells.loc[cells.sg_target == "MED12", "feature_call"].unique())
    pool = contrast(med, nt)
    ab = names[~iso]
    result = pd.DataFrame({"antibody": ab, "pooled_threshold_call": screen(pool)})
    guides_pass = []
    for label, e in [("pooled", pool)] + [(g, contrast([g], nt)) for g in med]:
        for i, state in enumerate(states):
            for j, metric in enumerate(["clr", "isotype", "uncentered_log2"]):
                result[f"{label}_{state}_{metric}"] = e[i, j]
        if label != "pooled":
            result[label + "_passes_threshold"] = screen(e)
            guides_pass.append(screen(e))
    result["both_guides_pass_threshold"] = np.logical_and.reduce(guides_pass)
    arms = []
    for i, state in enumerate(states):
        sub = df_adt[(df_adt.sg_target == "MED12") & (df_adt.hto == state)].set_index("antibody").loc[ab]
        for j, metric in enumerate(["clr", "dsb"]):
            np.testing.assert_allclose(sub[metric + "_diff"], pool[i, j], atol=1e-10)
            p = sub[metric + "_p"].to_numpy() / 2
            arms.append(np.where((1 if i == 0 else -1) * sub[metric + "_diff"] > 0, p, 1-p))
    result["directional_iut_p"] = np.maximum.reduce(arms)
    result["directional_iut_q_130"] = bh_fdr(result.directional_iut_p)
    result["validated"] = result.both_guides_pass_threshold & (result.directional_iut_q_130 < .05)
    result.to_csv(os.path.join(OUT_DIR, "exp03_med12_surface_validation.tsv"), sep="\t", index=False)
    pairs = []
    for pair in combinations(nt, 2):
        passed = screen(contrast(pair, sorted(set(nt) - set(pair))))
        pairs.append({"guide_1": pair[0], "guide_2": pair[1], "n_threshold_calls": int(passed.sum()),
                      "antibodies": ",".join(ab[passed])})
    pd.DataFrame(pairs).to_csv(os.path.join(OUT_DIR, "exp03_surface_nt_pairs.tsv"), sep="\t", index=False)
    columns = ["pooled_threshold_call", "both_guides_pass_threshold", "directional_iut_p", "directional_iut_q_130", "validated"]
    keys = result.set_index("antibody")
    attach = (df_adt.sg_target == "MED12") & df_adt.hto.isin(states)
    for col in columns:
        df_adt[col] = df_adt.antibody.map(keys[col]).where(attach)
    summary = {"assay": "Teff; two pooled donors across eight technical lanes",
               "tested": len(ab), "pooled_threshold_calls": ab[screen(pool)].tolist(),
               "validated": ab[result.validated].tolist(),
               "nt_pairs": len(pairs), "nt_pairs_at_least_observed": int(sum(p["n_threshold_calls"] >= screen(pool).sum() for p in pairs)),
               "clr_isotype_r": {s: float(np.corrcoef(pool[i, 0], pool[i, 1])[0, 1]) for i, s in enumerate(states)}}
    summary["threshold_pair_false_call_rate"] = summary["nt_pairs_at_least_observed"] / len(pairs)
    summary["pooled_threshold_receptor_details"] = result.loc[result.pooled_threshold_call, [
        "antibody", "pooled_Stimulated_Teff_clr", "pooled_Stimulated_Teff_isotype",
        "pooled_Stimulated_Teff_uncentered_log2", "both_guides_pass_threshold",
        "directional_iut_q_130", "validated"]].to_dict(orient="records")
    return df_adt, summary


def cas9_directional_validation(gw):
    donor = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_donor_contrasts.tsv"), sep="\t")
    fit = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_edger_all.tsv"), sep="\t")
    donor = donor.query("ko == 'MED12' and cell_type == 'Teff'")
    fit = fit.query("ko == 'MED12' and cell_type == 'Teff'").set_index("gene")
    frames = []
    for tag, sign in [("p2n", 1), ("n2p", -1)]:
        genes = gw.loc[(gw.npos_lo_dm == (6 if sign == 1 else 0)) &
                       (gw.npos_hi_dm == (0 if sign == 1 else 6)), "gene"]
        sub = fit.loc[fit.index.isin(genes)].copy()
        sub["original_set"] = tag
        sub["reversed"] = (sub.logFC_rest * sign > 0) & (sub.logFC_stim * sign < 0)
        d = donor[donor.gene.isin(genes)].copy()
        d["reversed"] = (d.d_rest*sign > 0) & (d.d_stim*sign < 0)
        sub["n_donors_reversed"] = d.groupby("gene").reversed.sum()
        p_r = np.where(sign * sub.logFC_rest > 0, sub.PValue_rest/2, 1-sub.PValue_rest/2)
        p_s = np.where(sign * sub.logFC_stim < 0, sub.PValue_stim/2, 1-sub.PValue_stim/2)
        sub["directional_iut_p"] = np.maximum(p_r, p_s)
        sub["directional_iut_q_in_set"] = bh_fdr(sub.directional_iut_p)
        frames.append(sub)
    genes = pd.concat(frames)
    genes.to_csv(os.path.join(OUT_DIR, "exp03_med12_cas9_gene_validation.tsv"), sep="\t")
    return {tag: {"expressed": len(group), "pooled_reversals": int(group.reversed.sum()),
                  "all_three_donors": sorted(group.index[group.n_donors_reversed == 3].tolist()),
                  "directional_bh": int((group.directional_iut_q_in_set < .05).sum())}
            for tag, group in genes.groupby("original_set")}



def analyze_gse278572(strict_25, strict_a6, fdr_p2n, fdr_n2p, state_amp_neg):
    print("[exp03] Loading GSE278572 Perturb-CITE-seq cache...", flush=True)
    X_gex = sparse.load_npz(os.path.join(CACHE, "gse278572_gex_qc.npz"))
    X_adt = np.load(os.path.join(CACHE, "gse278572_adt_qc.npy"))
    gex_genes = np.load(os.path.join(CACHE, "gse278572_gex_genes.npy"), allow_pickle=True).astype(str)
    adt_names = np.load(os.path.join(CACHE, "gse278572_adt_names.npy"), allow_pickle=True).astype(str)
    cells = pd.read_parquet(os.path.join(CACHE, "gse278572_cells_qc.parquet"))

    # Compute lane-specific CPM normalization on pseudobulks (target x hto x lane) AND single-cell CLR + DSB-isotype ADT
    iso_mask = np.char.startswith(adt_names.astype(str), "Isotype_")
    non_iso_mask = ~iso_mask
    adt_ab = adt_names[non_iso_mask]

    # Single-cell ADT normalizations:
    # 1) CLR across non-isotype ADTs per cell
    adt_ni = X_adt[:, non_iso_mask].astype(np.float64)
    adt_log = np.log1p(adt_ni)
    adt_clr = adt_log - adt_log.mean(axis=1, keepdims=True)
    # 2) Isotype-referenced log2 enrichment per cell
    iso_geomean = np.exp(np.log1p(X_adt[:, iso_mask].astype(np.float64)).mean(axis=1, keepdims=True)) - 1.0
    adt_dsb = np.log2((adt_ni + 1.0) / (iso_geomean + 1.0))

    # Candidate RNA genes of interest + expressed genes
    gex_gi = {g: i for i, g in enumerate(gex_genes)}
    cand_rna = sorted(set(strict_25 + strict_a6 + fdr_p2n + fdr_n2p + state_amp_neg +
                          ["IL2RA", "PTPN22", "LAG3", "CD27", "IL2", "NCOA3", "MAP3K8", "PPP1R15A",
                           "KLF2", "FOXO1", "BACH2", "ETS1", "IRF4", "BATF", "STAT5B", "MYC", "PRDM1", "CBFB",
                           "MED12", "TAF5L", "USP22", "ATXN7L3", "MED11", "MED24"]))
    cand_rna = [g for g in cand_rna if g in gex_gi]
    cand_rna_idx = np.array([gex_gi[g] for g in cand_rna])

    # Single-cell log2(CP10K + 1) for candidate RNA + full matrix pseudobulks for set tests
    lib_sizes = np.maximum(cells["gex_umi"].to_numpy(dtype=np.float64), 1.0)[:, None]
    X_cand_sc = np.log2(X_gex[:, cand_rna_idx].toarray().astype(np.float64) / lib_sizes * 1e4 + 1.0)

    # Also build lane x hto x target pseudobulk counts for ALL GEX genes to compute genome-wide logFCs for coactivators
    targets_all = sorted(cells["sg_target"].unique())
    coactivators = ["MED12", "MED11", "MED24", "TAF5L", "USP22", "ATXN7L3"]
    htos = ["Resting_Teff", "Stimulated_Teff", "Resting_Treg", "Stimulated_Treg"]
    lanes = sorted(cells["lane"].unique())

    # Helper: lane-blocked within-condition single-cell OLS (equivalent to fixed-effect lane adjustment)
    # Using exact residualization within (hto, lane) against Non-Targeting!
    rna_rows = []
    adt_rows = []

    hto_arr = cells["hto"].to_numpy()
    lane_arr = cells["lane"].to_numpy()
    tgt_arr = cells["sg_target"].to_numpy()

    for hto in htos:
        m_h = (hto_arr == hto)
        # Pre-compute lane-specific Non-Targeting means and pooled variance weights for fast vectorized t-tests
        nt_by_lane = {}
        for ln in lanes:
            idx_nt = np.where(m_h & (lane_arr == ln) & (tgt_arr == "Non-Targeting"))[0]
            if len(idx_nt) >= 10:
                nt_by_lane[ln] = {
                    "n": len(idx_nt),
                    "rna_mean": X_cand_sc[idx_nt].mean(axis=0),
                    "rna_ss": np.sum((X_cand_sc[idx_nt] - X_cand_sc[idx_nt].mean(axis=0)) ** 2, axis=0),
                    "clr_mean": adt_clr[idx_nt].mean(axis=0),
                    "clr_ss": np.sum((adt_clr[idx_nt] - adt_clr[idx_nt].mean(axis=0)) ** 2, axis=0),
                    "dsb_mean": adt_dsb[idx_nt].mean(axis=0),
                    "dsb_ss": np.sum((adt_dsb[idx_nt] - adt_dsb[idx_nt].mean(axis=0)) ** 2, axis=0),
                }

        for tgt in targets_all:
            if tgt == "Non-Targeting":
                continue
            # Inverse-variance (cell-count harmonic weight n_t * n_0 / (n_t + n_0)) lane-stratified contrast
            w_sum = 0.0
            n_tot_t = 0
            rna_num = np.zeros(len(cand_rna))
            rna_vnum = np.zeros(len(cand_rna))
            clr_num = np.zeros(len(adt_ab))
            clr_vnum = np.zeros(len(adt_ab))
            dsb_num = np.zeros(len(adt_ab))
            dsb_vnum = np.zeros(len(adt_ab))
            df_tot = 0

            for ln, nt_d in nt_by_lane.items():
                idx_t = np.where(m_h & (lane_arr == ln) & (tgt_arr == tgt))[0]
                nt_n = nt_d["n"]
                t_n = len(idx_t)
                if t_n < 3:
                    continue
                n_tot_t += t_n
                w = (t_n * nt_n) / (t_n + nt_n)
                w_sum += w
                df_tot += (t_n + nt_n - 2)

                mt_r = X_cand_sc[idx_t].mean(axis=0)
                st_r = np.sum((X_cand_sc[idx_t] - mt_r) ** 2, axis=0)
                rna_num += w * (mt_r - nt_d["rna_mean"])
                rna_vnum += st_r + nt_d["rna_ss"]

                mt_c = adt_clr[idx_t].mean(axis=0)
                st_c = np.sum((adt_clr[idx_t] - mt_c) ** 2, axis=0)
                clr_num += w * (mt_c - nt_d["clr_mean"])
                clr_vnum += st_c + nt_d["clr_ss"]

                mt_d = adt_dsb[idx_t].mean(axis=0)
                st_d = np.sum((adt_dsb[idx_t] - mt_d) ** 2, axis=0)
                dsb_num += w * (mt_d - nt_d["dsb_mean"])
                dsb_vnum += st_d + nt_d["dsb_ss"]

            if w_sum <= 0 or n_tot_t < 15 or df_tot <= 5:
                continue

            # Fixed-effect lane-blocked difference & t-stat
            # Under block model: Var(sum w_l d_l / sum w_l) = sigma^2 / sum w_l
            rna_diff = rna_num / w_sum
            rna_se = np.sqrt(np.maximum(rna_vnum / df_tot, 1e-12) / w_sum)
            rna_t = rna_diff / rna_se
            rna_p = 2.0 * stats.t.sf(np.abs(rna_t), df=df_tot)

            clr_diff = clr_num / w_sum
            clr_se = np.sqrt(np.maximum(clr_vnum / df_tot, 1e-12) / w_sum)
            clr_t = clr_diff / clr_se
            clr_p = 2.0 * stats.t.sf(np.abs(clr_t), df=df_tot)

            dsb_diff = dsb_num / w_sum
            dsb_se = np.sqrt(np.maximum(dsb_vnum / df_tot, 1e-12) / w_sum)
            dsb_t = dsb_diff / dsb_se
            dsb_p = 2.0 * stats.t.sf(np.abs(dsb_t), df=df_tot)

            for j, g in enumerate(cand_rna):
                rna_rows.append({
                    "hto": hto, "sg_target": tgt, "n_cells": n_tot_t, "gene": g,
                    "log2fc_cp10k": float(rna_diff[j]), "se": float(rna_se[j]),
                    "t_stat": float(rna_t[j]), "p_val": float(rna_p[j]),
                })
            for j, ab in enumerate(adt_ab):
                adt_rows.append({
                    "hto": hto, "sg_target": tgt, "n_cells": n_tot_t, "antibody": ab,
                    "clr_diff": float(clr_diff[j]), "clr_se": float(clr_se[j]),
                    "clr_t": float(clr_t[j]), "clr_p": float(clr_p[j]),
                    "dsb_diff": float(dsb_diff[j]), "dsb_se": float(dsb_se[j]),
                    "dsb_t": float(dsb_t[j]), "dsb_p": float(dsb_p[j]),
                })

    df_rna = pd.DataFrame(rna_rows)
    df_adt = pd.DataFrame(adt_rows)
    df_rna.to_csv(os.path.join(OUT_DIR, "exp03_gse278572_rna_effects.tsv"), sep="\t", index=False)
    df_adt, surface = validate_surface(df_adt)
    df_adt.to_csv(os.path.join(OUT_DIR, "exp03_gse278572_adt_effects.tsv"), sep="\t", index=False)

    # Immediate sanity gate on MED12 Teff IL2RA & Hu.CD25
    m12_r = df_rna[(df_rna["sg_target"] == "MED12") & (df_rna["gene"] == "IL2RA")].set_index("hto")
    m12_cd25 = df_adt[(df_adt["sg_target"] == "MED12") & (df_adt["antibody"] == "Hu.CD25")].set_index("hto")
    print(
        f"[SANITY] GSE278572 MED12 Teff IL2RA RNA: Rest={m12_r.loc['Resting_Teff','log2fc_cp10k']:+.4f}, "
        f"Stim={m12_r.loc['Stimulated_Teff','log2fc_cp10k']:+.4f} | "
        f"Hu.CD25 ADT CLR: Rest={m12_cd25.loc['Resting_Teff','clr_diff']:+.4f}, "
        f"Stim={m12_cd25.loc['Stimulated_Teff','clr_diff']:+.4f}",
        flush=True,
    )
    if not (m12_r.loc["Resting_Teff", "log2fc_cp10k"] > 0 and m12_r.loc["Stimulated_Teff", "log2fc_cp10k"] < 0):
        raise RuntimeError("RE-PLAN TRIGGER: GSE278572 MED12 Teff IL2RA failed +Rest/-Stim check!")

    # Genome-wide pseudobulk set-level replication for MED12, MED11, MED24, TAF5L (SAGA), USP22, ATXN7L3 in Teff
    # Compute full-transcriptome lane-adjusted log2(CPM+1) diffs for each coactivator in Resting_Teff & Stimulated_Teff
    set_rep_rows = []
    for ct_tag in ("Teff", "Treg"):
        h_rest = f"Resting_{ct_tag}"
        h_stim = f"Stimulated_{ct_tag}"
        # Expression mask in Non-Targeting cells (>= 2 CPM on average)
        nt_r_m = (hto_arr == h_rest) & (tgt_arr == "Non-Targeting")
        nt_s_m = (hto_arr == h_stim) & (tgt_arr == "Non-Targeting")
        nt_r_sum = np.asarray(X_gex[nt_r_m].sum(axis=0)).ravel()
        nt_s_sum = np.asarray(X_gex[nt_s_m].sum(axis=0)).ravel()
        nt_r_cpm = nt_r_sum / max(1.0, nt_r_sum.sum()) * 1e6
        nt_s_cpm = nt_s_sum / max(1.0, nt_s_sum.sum()) * 1e6
        expr_m = np.maximum(nt_r_cpm, nt_s_cpm) >= 5.0
        eg = gex_genes[expr_m]
        ind_ref = np.log2((nt_s_cpm[expr_m] + 1.0) / (nt_r_cpm[expr_m] + 1.0))
        base_ref = np.log2(nt_r_cpm[expr_m] + 1.0)
        egi = {g: i for i, g in enumerate(eg)}

        for coact in coactivators:
            def lane_pb_lfc(hto_val):
                accs = []
                ws = []
                for ln in lanes:
                    i_t = (hto_arr == hto_val) & (lane_arr == ln) & (tgt_arr == coact)
                    i_0 = (hto_arr == hto_val) & (lane_arr == ln) & (tgt_arr == "Non-Targeting")
                    if i_t.sum() >= 5 and i_0.sum() >= 20:
                        st = np.asarray(X_gex[i_t].sum(axis=0)).ravel()
                        s0 = np.asarray(X_gex[i_0].sum(axis=0)).ravel()
                        ct_cpm = st[expr_m] / max(1.0, st.sum()) * 1e6
                        c0_cpm = s0[expr_m] / max(1.0, s0.sum()) * 1e6
                        accs.append(np.log2((ct_cpm + 1.0) / (c0_cpm + 1.0)))
                        ws.append(i_t.sum())
                if not accs:
                    return None
                w = np.array(ws, dtype=np.float64)
                w /= w.sum()
                return np.sum(np.vstack(accs) * w[:, None], axis=0)

            lfc_r = lane_pb_lfc(h_rest)
            lfc_s = lane_pb_lfc(h_stim)
            if lfc_r is None or lfc_s is None:
                continue
            delta_co = lfc_s - lfc_r
            for set_name, gl in (("strict_25", strict_25), ("strict_active6", strict_a6), ("fdr_p2n", fdr_p2n)):
                t_idx = np.array([egi[g] for g in gl if g in egi])
                bg_idx = np.array([i for i in range(len(eg)) if i not in set(t_idx)])
                # Matched 2,000 random sets on base_ref & ind_ref
                bz = (base_ref - base_ref.mean()) / max(base_ref.std(), 1e-6)
                iz = (ind_ref - ind_ref.mean()) / max(ind_ref.std(), 1e-6)
                pools = [bg_idx[np.argsort((bz[bg_idx] - bz[ti]) ** 2 + (iz[bg_idx] - iz[ti]) ** 2)[:50]] for ti in t_idx]
                rng = np.random.default_rng(777 + len(set_rep_rows))
                n_b = 2000
                null_i = np.empty(n_b)
                null_f = np.empty(n_b)
                for b in range(n_b):
                    pk = np.array([rng.choice(pl) for pl in pools])
                    null_i[b] = delta_co[pk].mean()
                    null_f[b] = np.mean((lfc_r[pk] > 0) & (lfc_s[pk] < 0))
                obs_i = float(delta_co[t_idx].mean())
                obs_f = float(np.mean((lfc_r[t_idx] > 0) & (lfc_s[t_idx] < 0)))
                set_rep_rows.append({
                    "cell_type": ct_tag,
                    "coactivator": coact,
                    "gene_set": set_name,
                    "n_tested": len(t_idx),
                    "mean_rest_lfc": float(lfc_r[t_idx].mean()),
                    "mean_stim_lfc": float(lfc_s[t_idx].mean()),
                    "mean_delta": obs_i,
                    "p_matched_delta_lt": float((1 + (null_i <= obs_i).sum()) / (n_b + 1)),
                    "frac_flip_p2n": obs_f,
                    "null_frac_flip_p2n": float(null_f.mean()),
                    "p_matched_flip_gt": float((1 + (null_f >= obs_f).sum()) / (n_b + 1)),
                })

    df_setrep = pd.DataFrame(set_rep_rows)
    df_setrep.to_csv(os.path.join(OUT_DIR, "exp03_gse278572_saga_med_set_replication.tsv"), sep="\t", index=False)

    # Summarize protein-level interactions for key matched antibodies
    key_abs = ["Hu.CD25", "Hu.CD223", "Hu.CD122", "Hu.CD82", "Hu.CD38_HIT2", "Hu.CD272", "HuMs.integrin.b7", "Hu.CD27", "Hu.CD69", "Hu.CD137", "Hu.CD152"]
    adt_piv = {}
    for ab in key_abs:
        sub_ab = df_adt[(df_adt["antibody"] == ab) & (df_adt["sg_target"].isin(coactivators))]
        if len(sub_ab) == 0:
            continue
        adt_piv[ab] = sub_ab.pivot(index="sg_target", columns="hto", values="clr_diff").to_dict()

    print("[exp03] GSE278572 Perturb-CITE-seq complete.", flush=True)
    return {
        "n_cells_qc": int(len(cells)),
        "set_replication_rows": set_rep_rows,
        "key_surface_proteins_clr": adt_piv,
        "surface_validation": surface,
    }


def compute_lineage_and_module_tests(strict_25, strict_a6, fdr_p2n):
    """Formal between-lineage (Teff vs Treg 3-way interaction) and between-module difference tests."""
    from scipy import stats
    rows = []
    # 1. GSE276096 Cas9 (3 paired donors)
    donors_df = pd.read_csv(os.path.join(OUT_DIR, "exp03a_gse276096_donor_contrasts.tsv"), sep="\t")
    for set_name, gl in (("strict_25", strict_25), ("strict_72", strict_a6), ("fdr_p2n", fdr_p2n)):
        sub = donors_df[donors_df["gene"].isin(gl)]
        d_means = sub.groupby(["cell_type", "ko", "donor"])["d_int"].mean().reset_index()
        # Between-lineage Teff vs Treg (paired by donor)
        for ko in ("MED12", "MED14", "MED11", "MED31", "MED24", "MED30"):
            teff_d = d_means[(d_means["cell_type"] == "Teff") & (d_means["ko"] == ko)].set_index("donor")["d_int"]
            treg_d = d_means[(d_means["cell_type"] == "Treg") & (d_means["ko"] == ko)].set_index("donor")["d_int"]
            common_d = sorted(set(teff_d.index) & set(treg_d.index))
            if len(common_d) >= 2:
                diff = teff_d.loc[common_d].to_numpy() - treg_d.loc[common_d].to_numpy()
                t_stat, p_val = stats.ttest_1samp(diff, 0.0)
                rows.append({
                    "cohort": "GSE276096_Cas9_KO",
                    "test_type": "between_lineage_Teff_vs_Treg",
                    "comparison": f"{ko}_Teff_minus_Treg",
                    "gene_set": set_name,
                    "n_units": len(common_d),
                    "unit_type": "paired_donors",
                    "delta_a": float(teff_d.loc[common_d].mean()),
                    "delta_b": float(treg_d.loc[common_d].mean()),
                    "diff_a_minus_b": float(diff.mean()),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                })
        # Between-module in Teff (MED12 vs MED24 Tail, MED12 vs MED11 Head, MED12 vs MED14 Backbone)
        for ko_b in ("MED24", "MED11", "MED14"):
            a_d = d_means[(d_means["cell_type"] == "Teff") & (d_means["ko"] == "MED12")].set_index("donor")["d_int"]
            b_d = d_means[(d_means["cell_type"] == "Teff") & (d_means["ko"] == ko_b)].set_index("donor")["d_int"]
            common_d = sorted(set(a_d.index) & set(b_d.index))
            if len(common_d) >= 2:
                diff = a_d.loc[common_d].to_numpy() - b_d.loc[common_d].to_numpy()
                t_stat, p_val = stats.ttest_1samp(diff, 0.0)
                rows.append({
                    "cohort": "GSE276096_Cas9_KO",
                    "test_type": "between_module_Teff",
                    "comparison": f"MED12_minus_{ko_b}",
                    "gene_set": set_name,
                    "n_units": len(common_d),
                    "unit_type": "paired_donors",
                    "delta_a": float(a_d.loc[common_d].mean()),
                    "delta_b": float(b_d.loc[common_d].mean()),
                    "diff_a_minus_b": float(diff.mean()),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                })

    # 2. GSE278572 Perturb-CITE-seq (8 lanes)
    X_gex = sparse.load_npz(os.path.join(CACHE, "gse278572_gex_qc.npz"))
    gex_genes = np.load(os.path.join(CACHE, "gse278572_gex_genes.npy"), allow_pickle=True).astype(str)
    cells = pd.read_parquet(os.path.join(CACHE, "gse278572_cells_qc.parquet"))
    lib = np.maximum(cells["gex_umi"].to_numpy(dtype=np.float64), 1.0)
    ggi = {g: i for i, g in enumerate(gex_genes)}
    lanes = sorted(cells["lane"].unique().tolist())

    def lane_set_deltas(ct_tag, coact, gl):
        idx = [ggi[g] for g in gl if g in ggi]
        h_r, h_s = f"Resting_{ct_tag}", f"Stimulated_{ct_tag}"
        vals = {}
        for ln in lanes:
            mr_p = (cells["hto"] == h_r) & (cells["lane"] == ln) & (cells["sg_target"] == coact)
            mr_0 = (cells["hto"] == h_r) & (cells["lane"] == ln) & (cells["sg_target"] == "Non-Targeting")
            ms_p = (cells["hto"] == h_s) & (cells["lane"] == ln) & (cells["sg_target"] == coact)
            ms_0 = (cells["hto"] == h_s) & (cells["lane"] == ln) & (cells["sg_target"] == "Non-Targeting")
            if mr_p.sum() < 2 or ms_p.sum() < 2 or mr_0.sum() < 5 or ms_0.sum() < 5:
                continue
            r_p = np.log2(np.asarray(X_gex[mr_p.to_numpy()][:, idx].toarray()).mean(axis=0) / lib[mr_p].mean() * 1e4 + 1.0)
            r_0 = np.log2(np.asarray(X_gex[mr_0.to_numpy()][:, idx].toarray()).mean(axis=0) / lib[mr_0].mean() * 1e4 + 1.0)
            s_p = np.log2(np.asarray(X_gex[ms_p.to_numpy()][:, idx].toarray()).mean(axis=0) / lib[ms_p].mean() * 1e4 + 1.0)
            s_0 = np.log2(np.asarray(X_gex[ms_0.to_numpy()][:, idx].toarray()).mean(axis=0) / lib[ms_0].mean() * 1e4 + 1.0)
            vals[ln] = float(np.mean((s_p - s_0) - (r_p - r_0)))
        return vals

    for set_name, gl in (("strict_25", strict_25), ("strict_72", strict_a6), ("fdr_p2n", fdr_p2n)):
        for coact in ("MED12", "TAF5L", "MED11", "MED24", "USP22", "ATXN7L3"):
            d_teff = lane_set_deltas("Teff", coact, gl)
            d_treg = lane_set_deltas("Treg", coact, gl)
            cl = sorted(set(d_teff) & set(d_treg))
            if len(cl) >= 3:
                diff = np.array([d_teff[l] - d_treg[l] for l in cl])
                t_stat, p_val = stats.ttest_1samp(diff, 0.0)
                rows.append({
                    "cohort": "GSE278572_PerturbCITEseq",
                    "test_type": "between_lineage_Teff_vs_Treg",
                    "comparison": f"{coact}_Teff_minus_Treg",
                    "gene_set": set_name,
                    "n_units": len(cl),
                    "unit_type": "technical_lanes_2_pooled_donors",
                    "delta_a": float(np.mean([d_teff[l] for l in cl])),
                    "delta_b": float(np.mean([d_treg[l] for l in cl])),
                    "diff_a_minus_b": float(diff.mean()),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                })
        # Between-module in Teff (MED12 vs MED24 Tail, TAF5L vs USP22 DUB, TAF5L vs ATXN7L3 DUB)
        for ca, cb in (("MED12", "MED24"), ("TAF5L", "USP22"), ("TAF5L", "ATXN7L3")):
            da = lane_set_deltas("Teff", ca, gl)
            db = lane_set_deltas("Teff", cb, gl)
            cl = sorted(set(da) & set(db))
            if len(cl) >= 3:
                diff = np.array([da[l] - db[l] for l in cl])
                t_stat, p_val = stats.ttest_1samp(diff, 0.0)
                rows.append({
                    "cohort": "GSE278572_PerturbCITEseq",
                    "test_type": "between_module_Teff",
                    "comparison": f"{ca}_minus_{cb}",
                    "gene_set": set_name,
                    "n_units": len(cl),
                    "unit_type": "technical_lanes_2_pooled_donors",
                    "delta_a": float(np.mean([da[l] for l in cl])),
                    "delta_b": float(np.mean([db[l] for l in cl])),
                    "diff_a_minus_b": float(diff.mean()),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(OUT_DIR, "exp03_lineage_and_module_tests.tsv"), sep="\t", index=False)
    print(f"[exp03] Saved exp03_lineage_and_module_tests.tsv ({len(df_out)} tests)")
    return rows


def main() -> None:
    t0 = time.time()
    nw, _, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[exp03] compute_guard: busy={busy:.2f}, workers={nw}", flush=True)

    gw_h7 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv"), sep="\t")
    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")

    strict_25 = sorted(gw_h7.loc[(gw_h7["npos_lo_pool"] == 7) & (gw_h7["npos_hi_pool"] == 0), "gene"].tolist())
    strict_a6 = sorted(gw_a6.loc[(gw_a6["npos_lo_dm"] == 6) & (gw_a6["npos_hi_dm"] == 0), "gene"].tolist())
    fdr_p2n = sorted(gw_a6.loc[gw_a6["fdr_pos_to_neg"], "gene"].tolist())
    fdr_n2p = sorted(gw_a6.loc[gw_a6["fdr_neg_to_pos"], "gene"].tolist())
    state_amp_neg = sorted(gw_a6.loc[(gw_a6["z_lo_dm"] < -2) & (gw_a6["z_hi_dm"] < -2) & (gw_a6["z_delta_dm"] < -3), "gene"].tolist())

    res_276 = analyze_gse276096(strict_25, strict_a6, fdr_p2n, fdr_n2p, state_amp_neg)
    res_278 = analyze_gse278572(strict_25, strict_a6, fdr_p2n, fdr_n2p, state_amp_neg)
    from module_validation import validate_modules
    validate_modules(CACHE, OUT_DIR)
    res_276["strict_gene_validation"] = cas9_directional_validation(gw_a6)
    lin_mod = compute_lineage_and_module_tests(strict_25, strict_a6, fdr_p2n)

    summary = {"gse276096": res_276, "gse278572": res_278, "lineage_and_module_tests": lin_mod}
    with open(os.path.join(OUT_DIR, "exp03_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[exp03] All Pillar 3 analyses finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
