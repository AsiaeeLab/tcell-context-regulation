#!/usr/bin/env python3
"""Pillar 2: Architectural specificity across general transcriptional and
chromatin complexes (Mediator kinase vs tail/core, SAGA core vs DUB, TFIID,
BAF/SWI-SNF, PAF1C, Integrator, and CCR4-NOT).

Outputs in RESULTS_DIR:
  - exp02_complex_summary.json
  - exp02_subunit_profiles_per_locus.tsv
  - exp02_subunit_corr_genomewide.tsv
  - exp02_subunit_corr_reversing.tsv
  - exp02_module_permutation.tsv
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd

from pathlib import Path
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, FIGURES, RESULTS, TABLES, ensure_dirs, resolve_first
ensure_dirs()

from src.compute_guard import configure_compute  # noqa: E402

CACHE = str(DATA_CACHE)
OUT_DIR = str(RESULTS)

MODULES = {
    "Mediator_Kinase_Active": ["MED12", "CCNC"],
    "Mediator_Kinase_Buffered": ["CDK8", "CDK19", "MED13"],
    "Mediator_Tail_Core": ["MED15", "MED23"],
    "SAGA_Core_Active": ["TADA1", "TAF6L", "SUPT20H", "SGF29"],
    "SAGA_DUB_Active": ["USP22", "ATXN7L3"],
    "TFIID_Active": ["TAF13"],
    "BAF_Active": ["SMARCB1", "SMARCE1", "ARID2"],
    "PAF1C_Active": ["LEO1"],
    "Integrator_Active": ["INTS10", "INTS14"],
    "CCR4_NOT_Active": ["CNOT4"],
}

ALL_SUBUNITS = [s for lst in MODULES.values() for s in lst]
B_PERM = 20000
MIN_CPM = 5.0


def donor_matched_subunit_effect(X_sub, grp, cnd, dnr, donors, sub, cond, ref_d, pc=1.0):
    effs = []
    for d in donors:
        idx = (grp == sub) & (cnd == cond) & (dnr == d)
        if idx.any():
            effs.append(np.log2((X_sub[idx].mean(axis=0, dtype=np.float64) + pc) / (ref_d[d] + pc)))
    return np.mean(effs, axis=0) if effs else np.full(X_sub.shape[1], np.nan)


def main() -> None:
    t0 = time.time()
    nw, _, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[exp02] compute_guard: busy={busy:.2f}, workers={nw}", flush=True)

    X = np.load(os.path.join(CACHE, "gw_cpm.npy"))
    gn = np.load(os.path.join(CACHE, "gw_genes.npy"), allow_pickle=True).astype(str)
    meta = pd.read_csv(os.path.join(CACHE, "gw_meta.tsv"), sep="\t")
    grp = meta["grp"].to_numpy()
    cnd = meta["cond"].to_numpy()
    dnr = meta["donor"].to_numpy()
    donors = sorted(np.unique(dnr))

    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    gw_h7 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv"), sep="\t")
    expr_genes = set(gw_a6["gene"])
    expr_mask = np.isin(gn, list(expr_genes))
    X_sub = X[:, expr_mask].astype(np.float32)
    gn_sub = gn[expr_mask]
    gi = {g: i for i, g in enumerate(gn_sub)}

    strict_25 = sorted(gw_h7.loc[(gw_h7["npos_lo_pool"] == 7) & (gw_h7["npos_hi_pool"] == 0), "gene"].tolist())
    strict_a6 = sorted(gw_a6.loc[(gw_a6["npos_lo_dm"] == 6) & (gw_a6["npos_hi_dm"] == 0), "gene"].tolist())
    fdr_p2n = sorted(gw_a6.loc[gw_a6["fdr_pos_to_neg"], "gene"].tolist())
    fdr_n2p = sorted(gw_a6.loc[gw_a6["fdr_neg_to_pos"], "gene"].tolist())
    rev_union = sorted(set(strict_25 + strict_a6 + fdr_p2n))
    rev_idx = np.array([gi[g] for g in rev_union if g in gi])

    ref_rest = {d: X_sub[(grp == "NTC") & (cnd == "Rest") & (dnr == d)].mean(axis=0, dtype=np.float64) for d in donors}
    ref_8h = {d: X_sub[(grp == "NTC") & (cnd == "Stim8hr") & (dnr == d)].mean(axis=0, dtype=np.float64) for d in donors}
    ref_48h = {d: X_sub[(grp == "NTC") & (cnd == "Stim48hr") & (dnr == d)].mean(axis=0, dtype=np.float64) for d in donors}

    E_rest = {}
    E_8h = {}
    E_48h = {}
    Delta = {}
    for s in ALL_SUBUNITS:
        E_rest[s] = donor_matched_subunit_effect(X_sub, grp, cnd, dnr, donors, s, "Rest", ref_rest)
        E_8h[s] = donor_matched_subunit_effect(X_sub, grp, cnd, dnr, donors, s, "Stim8hr", ref_8h)
        E_48h[s] = donor_matched_subunit_effect(X_sub, grp, cnd, dnr, donors, s, "Stim48hr", ref_48h)
        Delta[s] = E_48h[s] - E_rest[s]

    # Genomewide & reversing-set pairwise correlation matrices of Delta (48h - Rest)
    df_delta = pd.DataFrame({s: Delta[s] for s in ALL_SUBUNITS}, index=gn_sub)
    df_rest = pd.DataFrame({s: E_rest[s] for s in ALL_SUBUNITS}, index=gn_sub)
    df_48h = pd.DataFrame({s: E_48h[s] for s in ALL_SUBUNITS}, index=gn_sub)

    corr_gw = df_delta.corr()
    corr_rev = df_delta.iloc[rev_idx].corr()
    corr_rest_gw = df_rest.corr()
    corr_48h_gw = df_48h.corr()
    corr_gw.to_csv(os.path.join(OUT_DIR, "exp02_subunit_corr_genomewide.tsv"), sep="\t")
    corr_rev.to_csv(os.path.join(OUT_DIR, "exp02_subunit_corr_reversing.tsv"), sep="\t")

    # Subunit-level reversal summary on strict_25, fdr_p2n, and IL2RA/PTPN22/LAG3/CD27
    focus_genes = sorted(set(rev_union + ["CD27", "IL2", "LAG3", "IL2RA", "PTPN22", "NCOA3", "MAP3K8", "PPP1R15A"]))
    prof_rows = []
    for mod, subs in MODULES.items():
        for s in subs:
            er = E_rest[s]
            es = E_48h[s]
            dl = Delta[s]
            r25 = [gi[g] for g in strict_25 if g in gi]
            ra6 = [gi[g] for g in strict_a6 if g in gi]
            rp2n = [gi[g] for g in fdr_p2n if g in gi]
            # Fraction of strict_25 and fdr_p2n that flip + -> - under this single subunit
            frac25_flip = float(np.mean((er[r25] > 0) & (es[r25] < 0)))
            frac_p2n_flip = float(np.mean((er[rp2n] > 0) & (es[rp2n] < 0)))
            prof_rows.append({
                "module": mod,
                "subunit": s,
                "mean_rest_strict25": float(np.mean(er[r25])),
                "mean_48h_strict25": float(np.mean(es[r25])),
                "mean_delta_strict25": float(np.mean(dl[r25])),
                "frac_strict25_flip_p2n": frac25_flip,
                "frac_fdr_p2n_flip_p2n": frac_p2n_flip,
                "IL2RA_rest": float(er[gi["IL2RA"]]),
                "IL2RA_48h": float(es[gi["IL2RA"]]),
                "PTPN22_rest": float(er[gi["PTPN22"]]),
                "PTPN22_48h": float(es[gi["PTPN22"]]),
                "LAG3_rest": float(er[gi["LAG3"]]),
                "LAG3_48h": float(es[gi["LAG3"]]),
                "CD27_rest": float(er[gi["CD27"]]),
                "CD27_48h": float(es[gi["CD27"]]),
                "corr_delta_with_MED12_gw": float(corr_gw.loc[s, "MED12"]),
                "corr_delta_with_TADA1_gw": float(corr_gw.loc[s, "TADA1"]),
            })
    df_prof = pd.DataFrame(prof_rows)
    df_prof.to_csv(os.path.join(OUT_DIR, "exp02_subunit_profiles_per_locus.tsv"), sep="\t", index=False)

    # Module-level permutation (within-donor condition label swap, B=20,000) for IL2RA and strict_25 composite
    rng = np.random.default_rng(20261117)
    keep_cond = np.isin(cnd, ["Rest", "Stim48hr"])
    X_perm = X_sub[keep_cond][:, [gi[g] for g in ["IL2RA", "PTPN22", "LAG3", "CD27"] + strict_25]].astype(np.float64)
    grp_p = grp[keep_cond]
    cnd_p = cnd[keep_cond]
    dnr_p = dnr[keep_cond]

    # Pre-index per donor rows for fast condition-label permutation
    donor_idx = {d: np.where(dnr_p == d)[0] for d in donors}
    donor_is_48 = {d: (cnd_p[donor_idx[d]] == "Stim48hr") for d in donors}

    # Precompute group memberships per (donor, subunit/NTC) inside donor_idx[d]
    perm_targets = ["IL2RA", "PTPN22", "LAG3", "CD27"]
    s25_cols = list(range(4, 4 + len(strict_25)))

    obs_mod = {}
    for mod, subs in MODULES.items():
        # Average Delta across subunits at IL2RA, PTPN22, LAG3, CD27, and mean across strict_25
        vals_sub = {}
        for j, nm in enumerate(perm_targets):
            vals_sub[nm] = float(np.mean([Delta[s][gi[nm]] for s in subs]))
        vals_sub["strict25_mean"] = float(np.mean([Delta[s][[gi[g] for g in strict_25]].mean() for s in subs]))
        obs_mod[mod] = vals_sub

    # Fast exact within-donor condition-label permutation over pseudobulks (all donors)
    # Note: in Rest vs Stim48hr, within each donor d, permute the Stim48hr/Rest labels across all kept pseudobulks of donor d
    # Wait: swapping labels across ALL pseudobulks inside donor d keeps total Rest/Stim48 counts per donor fixed;
    # to maintain group sizes per subunit we swap Rest vs Stim48hr indicator within each (donor, grp) pair!
    # Wait: swapping Rest<->Stim48hr coin flip per donor across all groups is 2^4 = 16 states, whereas swapping
    # condition labels across all pseudobulks inside each donor (stratified by donor) is the exact SPEC 8.1 permutation!
    # Let's run the stratified-within-donor pseudobulk condition-label permutation (B=20,000) across the modules.
    mod_names = list(MODULES.keys())
    null_counts_il2ra = {m: 0 for m in mod_names}
    null_counts_s25 = {m: 0 for m in mod_names}
    null_counts_ptpn22 = {m: 0 for m in mod_names}

    # Map integer group IDs for fast bincount aggregation
    needed_grps = ["NTC"] + ALL_SUBUNITS
    grp_to_id = {g: i for i, g in enumerate(needed_grps)}
    gid_p = np.array([grp_to_id.get(g, -1) for g in grp_p], dtype=np.int32)
    valid_p = gid_p >= 0
    X_perm = X_perm[valid_p]
    gid_p = gid_p[valid_p]
    cnd_p = cnd_p[valid_p]
    dnr_p = dnr_p[valid_p]
    donor_rows = [np.where(dnr_p == d)[0] for d in donors]
    donor_gids = [gid_p[r] for r in donor_rows]
    donor_c48 = [(cnd_p[r] == "Stim48hr") for r in donor_rows]
    n_grps = len(needed_grps)
    n_cols_p = X_perm.shape[1]

    for b in range(B_PERM):
        # Accumulate donor-matched delta per subunit across 4 donors
        delta_acc = np.zeros((n_grps, n_cols_p), dtype=np.float64)
        delta_n = np.zeros(n_grps, dtype=np.float64)
        for di in range(len(donors)):
            rows = donor_rows[di]
            gids_d = donor_gids[di]
            perm_c48 = rng.permutation(donor_c48[di])
            Xd = X_perm[rows]
            # Sum CPM and counts per group for Rest (!perm_c48) and Stim48hr (perm_c48)
            r_mask = ~perm_c48
            s_mask = perm_c48
            cnt_r = np.bincount(gids_d[r_mask], minlength=n_grps)
            cnt_s = np.bincount(gids_d[s_mask], minlength=n_grps)
            # Only compute for groups present in both permuted conditions in donor di
            ok_g = (cnt_r > 0) & (cnt_s > 0)
            if not ok_g[0]:
                continue
            sum_r = np.zeros((n_grps, n_cols_p), dtype=np.float64)
            sum_s = np.zeros((n_grps, n_cols_p), dtype=np.float64)
            np.add.at(sum_r, gids_d[r_mask], Xd[r_mask])
            np.add.at(sum_s, gids_d[s_mask], Xd[s_mask])
            ref_r = sum_r[0] / cnt_r[0]
            ref_s = sum_s[0] / cnt_s[0]
            for gi_id in range(1, n_grps):
                if ok_g[gi_id]:
                    mr = sum_r[gi_id] / cnt_r[gi_id]
                    ms = sum_s[gi_id] / cnt_s[gi_id]
                    delta_acc[gi_id] += (np.log2((ms + 1.0) / (ref_s + 1.0)) - np.log2((mr + 1.0) / (ref_r + 1.0)))
                    delta_n[gi_id] += 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            delta_mean = delta_acc / np.maximum(delta_n[:, None], 1.0)
        for m in mod_names:
            ids = [grp_to_id[s] for s in MODULES[m]]
            mv = delta_mean[ids].mean(axis=0)
            if abs(mv[0]) >= abs(obs_mod[m]["IL2RA"]):
                null_counts_il2ra[m] += 1
            if abs(mv[1]) >= abs(obs_mod[m]["PTPN22"]):
                null_counts_ptpn22[m] += 1
            if abs(mv[4:].mean()) >= abs(obs_mod[m]["strict25_mean"]):
                null_counts_s25[m] += 1

    perm_rows = []
    for m in mod_names:
        perm_rows.append({
            "module": m,
            "subunits": ",".join(MODULES[m]),
            "obs_delta_IL2RA": obs_mod[m]["IL2RA"],
            "perm_p_IL2RA": (1 + null_counts_il2ra[m]) / (B_PERM + 1),
            "obs_delta_PTPN22": obs_mod[m]["PTPN22"],
            "perm_p_PTPN22": (1 + null_counts_ptpn22[m]) / (B_PERM + 1),
            "obs_delta_strict25_mean": obs_mod[m]["strict25_mean"],
            "perm_p_strict25_mean": (1 + null_counts_s25[m]) / (B_PERM + 1),
        })
    df_perm = pd.DataFrame(perm_rows)
    df_perm.to_csv(os.path.join(OUT_DIR, "exp02_module_permutation.tsv"), sep="\t", index=False)

    summary = {
        "n_subunits_profiled": len(ALL_SUBUNITS),
        "module_permutation": perm_rows,
        "mean_within_axis_corr_gw": float(corr_gw.loc[["MED12","CCNC","TADA1","TAF6L","SUPT20H","SGF29"], ["MED12","CCNC","TADA1","TAF6L","SUPT20H","SGF29"]].to_numpy()[np.triu_indices(6, 1)].mean()),
        "mean_axis_vs_dub_corr_gw": float(corr_gw.loc[["MED12","CCNC","TADA1","TAF6L","SUPT20H","SGF29"], ["USP22","ATXN7L3"]].to_numpy().mean()),
        "mean_axis_vs_tail_corr_gw": float(corr_gw.loc[["MED12","CCNC","TADA1","TAF6L","SUPT20H","SGF29"], ["MED15","MED23"]].to_numpy().mean()),
        "mean_axis_vs_tfiid_baf_paf_corr_gw": float(corr_gw.loc[["MED12","CCNC","TADA1","TAF6L","SUPT20H","SGF29"], ["TAF13","SMARCB1","SMARCE1","LEO1"]].to_numpy().mean()),
    }
    with open(os.path.join(OUT_DIR, "exp02_complex_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[exp02] Complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
