#!/usr/bin/env python3
"""Pillar 1: Target-agnostic coactivator curation, donor-matched calibration,
joint full-genome empirical null (B=10,000), symmetric sign-reversal classes,
and donor/batch/guide/seed off-target robustness.

Outputs in RESULTS_DIR:
  - exp01_subunit_qc_ledger.tsv
  - exp01_census_summary.json
  - exp01_genomewide_<panel>_<arm>.tsv
  - exp01_donor_and_guide_robustness.tsv
  - exp01_hartman_seed_audit.tsv
  - table_S1_reversing_loci_master.tsv
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, RESULTS, ensure_dirs  # noqa: E402
ensure_dirs()

from src.anndata_io import read_frame  # noqa: E402
from src.compute_guard import apply_single_thread_blas, configure_compute  # noqa: E402

CACHE = str(DATA_CACHE)
HARTMAN_DIR = str(DATA / "hartman-offtarget")
BY_GUIDE = str(DATA / "gwcd4i-upstream/GWCD4i.DE_stats.by_guide.h5mu")
OUT_DIR = str(RESULTS)

ACTIVE_6 = ["MED12", "CCNC", "TADA1", "TAF6L", "SUPT20H", "SGF29"]
HIST_7 = ["MED12", "TADA1", "TAF6L", "SUPT20H", "CCNC", "SGF29", "CDK8"]
ACTIVE_8_DUB = ACTIVE_6 + ["USP22", "ATXN7L3"]

MEDIATOR_ALL = [
    "MED1", "MED4", "MED8", "MED10", "MED12", "MED13", "MED13L", "MED14",
    "MED15", "MED16", "MED19", "MED20", "MED23", "MED24", "MED25", "MED30",
    "CCNC", "CDK8", "CDK19",
]
SAGA_ALL = [
    "TADA1", "TADA2A", "TADA2B", "TADA3", "TAF5L", "TAF6L", "SUPT20H",
    "SUPT3H", "SUPT7L", "SGF29", "USP22", "ATXN7L3", "ATXN7", "KAT2A",
    "KAT2B", "TRRAP", "ENY2",
]

ARMS = [("Rest_vs_Stim48hr", "Stim48hr"), ("Rest_vs_Stim8hr", "Stim8hr")]
HYPO_LOCI = ["IL2RA", "PTPN22", "LAG3", "CD27", "IL2", "NCOA3", "MAP3K8", "PPP1R15A"]
MIN_CPM = 5.0
B_SHAM = 10000
B_PERM = 20000
SEED_SHAM = 20261116


# Globals populated in worker processes for zero-copy fork/shared access
_G_DATA = {}


def _init_worker(payload):
    apply_single_thread_blas()
    _G_DATA.clear()
    _G_DATA.update(payload)


def pct_rank(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    pct = np.empty(len(v), dtype=np.float64)
    pct[order] = (np.arange(len(v)) + 0.5) / len(v) * 100.0
    return pct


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


def compute_panel_effects(X_sub, grp_arr, cnd_arr, dnr_arr, subunits, c_hi, pc=1.0):
    """Compute both donor-matched and pooled-NTC subunit effects on Rest and c_hi."""
    donors = sorted(np.unique(dnr_arr))
    ntc_lo = np.where((grp_arr == "NTC") & (cnd_arr == "Rest"))[0]
    ntc_hi = np.where((grp_arr == "NTC") & (cnd_arr == c_hi))[0]
    ref_lo_pool = X_sub[ntc_lo].mean(axis=0, dtype=np.float64)
    ref_hi_pool = X_sub[ntc_hi].mean(axis=0, dtype=np.float64)

    ref_lo_d = {d: X_sub[(grp_arr == "NTC") & (cnd_arr == "Rest") & (dnr_arr == d)].mean(axis=0, dtype=np.float64) for d in donors}
    ref_hi_d = {d: X_sub[(grp_arr == "NTC") & (cnd_arr == c_hi) & (dnr_arr == d)].mean(axis=0, dtype=np.float64) for d in donors}

    nG = X_sub.shape[1]
    M = len(subunits)
    E_lo_pool = np.zeros((M, nG), dtype=np.float64)
    E_hi_pool = np.zeros((M, nG), dtype=np.float64)
    E_lo_dm = np.zeros((M, nG), dtype=np.float64)
    E_hi_dm = np.zeros((M, nG), dtype=np.float64)

    dc_counts_lo = []
    dc_counts_hi = []
    pool_counts_lo = []
    pool_counts_hi = []

    for i, s in enumerate(subunits):
        r_lo = np.where((grp_arr == s) & (cnd_arr == "Rest"))[0]
        r_hi = np.where((grp_arr == s) & (cnd_arr == c_hi))[0]
        pool_counts_lo.append(len(r_lo))
        pool_counts_hi.append(len(r_hi))
        E_lo_pool[i] = np.log2((X_sub[r_lo].mean(axis=0, dtype=np.float64) + pc) / (ref_lo_pool + pc))
        E_hi_pool[i] = np.log2((X_sub[r_hi].mean(axis=0, dtype=np.float64) + pc) / (ref_hi_pool + pc))

        d_map_lo = {}
        d_eff_lo = []
        for d in donors:
            idx_d = r_lo[dnr_arr[r_lo] == d]
            if len(idx_d) > 0:
                d_map_lo[d] = len(idx_d)
                d_eff_lo.append(np.log2((X_sub[idx_d].mean(axis=0, dtype=np.float64) + pc) / (ref_lo_d[d] + pc)))
        dc_counts_lo.append(d_map_lo)
        E_lo_dm[i] = np.mean(d_eff_lo, axis=0)

        d_map_hi = {}
        d_eff_hi = []
        for d in donors:
            idx_d = r_hi[dnr_arr[r_hi] == d]
            if len(idx_d) > 0:
                d_map_hi[d] = len(idx_d)
                d_eff_hi.append(np.log2((X_sub[idx_d].mean(axis=0, dtype=np.float64) + pc) / (ref_hi_d[d] + pc)))
        dc_counts_hi.append(d_map_hi)
        E_hi_dm[i] = np.mean(d_eff_hi, axis=0)

    return {
        "donors": donors,
        "ref_lo_pool": ref_lo_pool,
        "ref_hi_pool": ref_hi_pool,
        "E_lo_pool": E_lo_pool,
        "E_hi_pool": E_hi_pool,
        "E_lo_dm": E_lo_dm,
        "E_hi_dm": E_hi_dm,
        "dc_counts_lo": dc_counts_lo,
        "dc_counts_hi": dc_counts_hi,
        "pool_counts_lo": pool_counts_lo,
        "pool_counts_hi": pool_counts_hi,
    }


def _sham_batch_worker(task):
    """Run a batch of donor-by-condition matched disjoint NTC sham replicates."""
    batch_id, n_reps, seed, panel_specs = task
    rng = np.random.default_rng(seed)
    ntc_dc = _G_DATA["ntc_dc"]          # dict (cond, donor) -> array (n_pb, nG)
    ntc_dc_sum = _G_DATA["ntc_dc_sum"]  # dict (cond, donor) -> array (nG,)
    donors = _G_DATA["donors"]
    nG = _G_DATA["nG"]
    pc = 1.0

    # We collect per-replicate summary arrays for every panel and condition
    # Panels are nested or independent; draw disjoint NTC sham groups per panel for clean calibration
    out = {}
    for pname, spec in panel_specs.items():
        M = spec["M"]
        out[pname] = {
            "sgn_dm_Rest": np.zeros((n_reps, nG), dtype=np.float32),
            "sgn_dm_Stim8hr": np.zeros((n_reps, nG), dtype=np.float32),
            "sgn_dm_Stim48hr": np.zeros((n_reps, nG), dtype=np.float32),
            "sgn_pool_Rest": np.zeros((n_reps, nG), dtype=np.float32),
            "sgn_pool_Stim8hr": np.zeros((n_reps, nG), dtype=np.float32),
            "sgn_pool_Stim48hr": np.zeros((n_reps, nG), dtype=np.float32),
            "abs_pool_Rest": np.zeros((n_reps, nG), dtype=np.float32),
            "abs_pool_Stim8hr": np.zeros((n_reps, nG), dtype=np.float32),
            "abs_pool_Stim48hr": np.zeros((n_reps, nG), dtype=np.float32),
            "npos_dm": {c: np.zeros((n_reps, nG), dtype=np.uint8) for c in ("Rest", "Stim8hr", "Stim48hr")},
            "npos_pool": {c: np.zeros((n_reps, nG), dtype=np.uint8) for c in ("Rest", "Stim8hr", "Stim48hr")},
            "minabs_dm": {c: np.zeros((n_reps, nG), dtype=np.float32) for c in ("Rest", "Stim8hr", "Stim48hr")},
        }

    for r in range(n_reps):
        for pname, spec in panel_specs.items():
            M = spec["M"]
            for cond in ("Rest", "Stim8hr", "Stim48hr"):
                dc_list = spec["dc_counts"][cond]  # list length M of dicts {donor: k}
                # Sample disjoint NTC indices per (cond, donor) across all M subunits
                used_by_d = {}
                ref_d = {}
                sum_all_pool = np.zeros(nG, dtype=np.float64)
                n_all_pool = 0
                sum_used_pool = np.zeros(nG, dtype=np.float64)
                n_used_pool = 0
                for d in donors:
                    n_need = sum(dm.get(d, 0) for dm in dc_list)
                    mat_d = ntc_dc[(cond, d)]
                    n_tot_d = len(mat_d)
                    perm_d = rng.choice(n_tot_d, size=n_need, replace=False)
                    used_by_d[d] = perm_d
                    sum_used_d = mat_d[perm_d].sum(axis=0, dtype=np.float64)
                    ref_d[d] = (ntc_dc_sum[(cond, d)] - sum_used_d) / (n_tot_d - n_need)
                    sum_all_pool += ntc_dc_sum[(cond, d)]
                    n_all_pool += n_tot_d
                    sum_used_pool += sum_used_d
                    n_used_pool += n_need
                ref_pool = (sum_all_pool - sum_used_pool) / (n_all_pool - n_used_pool)

                # Slice indices for each of the M sham subunits
                offsets = {d: 0 for d in donors}
                E_dm = np.zeros((M, nG), dtype=np.float64)
                E_pool = np.zeros((M, nG), dtype=np.float64)
                for s_idx, dm in enumerate(dc_list):
                    acc_dm = np.zeros(nG, dtype=np.float64)
                    n_d_used = 0
                    sum_s_pool = np.zeros(nG, dtype=np.float64)
                    n_s_pool = 0
                    for d, k in dm.items():
                        if k == 0:
                            continue
                        off = offsets[d]
                        sel = used_by_d[d][off:off + k]
                        offsets[d] = off + k
                        sub_x = ntc_dc[(cond, d)][sel]
                        sum_d_s = sub_x.sum(axis=0, dtype=np.float64)
                        acc_dm += np.log2((sum_d_s / k + pc) / (ref_d[d] + pc))
                        n_d_used += 1
                        sum_s_pool += sum_d_s
                        n_s_pool += k
                    E_dm[s_idx] = acc_dm / n_d_used
                    E_pool[s_idx] = np.log2((sum_s_pool / n_s_pool + pc) / (ref_pool + pc))

                out[pname][f"sgn_dm_{cond}"][r] = E_dm.mean(axis=0)
                out[pname][f"sgn_pool_{cond}"][r] = E_pool.mean(axis=0)
                out[pname][f"abs_pool_{cond}"][r] = np.abs(E_pool).mean(axis=0)
                out[pname]["npos_dm"][cond][r] = (E_dm > 0).sum(axis=0).astype(np.uint8)
                out[pname]["npos_pool"][cond][r] = (E_pool > 0).sum(axis=0).astype(np.uint8)
                out[pname]["minabs_dm"][cond][r] = np.min(np.abs(E_dm), axis=0).astype(np.float32)

    return out


def build_qc_ledger() -> pd.DataFrame:
    de = pd.read_parquet(os.path.join(CACHE, "gwcd4i_de_suppl_qc.parquet"))
    rows = []
    for cpx, members in [("Mediator", MEDIATOR_ALL), ("SAGA", SAGA_ALL)]:
        for g in members:
            sub = de[de["target_contrast_gene_name"] == g]
            conds = set(sub["culture_condition"])
            present_all3 = {"Rest", "Stim8hr", "Stim48hr"}.issubset(conds)
            rec = {"complex": cpx, "subunit": g, "present_all3": present_all3}
            ok_intrinsic = present_all3
            ok_active = present_all3
            for c in ("Rest", "Stim8hr", "Stim48hr"):
                sc = sub[sub["culture_condition"] == c]
                if len(sc) == 0:
                    rec[f"cells_{c}"] = 0
                    rec[f"degs_{c}"] = 0
                    rec[f"ontarget_{c}"] = False
                    rec[f"ng_{c}"] = 0
                    rec[f"gcorr_{c}"] = np.nan
                    ok_intrinsic = False
                    ok_active = False
                    continue
                r0 = sc.iloc[0]
                rec[f"cells_{c}"] = int(r0["n_cells_target"])
                rec[f"degs_{c}"] = int(r0["n_downstream"])
                ot = bool(r0["ontarget_significant"])
                ng = float(r0["n_guides"])
                nb = bool(r0["neighboring_gene_KD"])
                doff = bool(r0["distal_offtarget_flag"])
                lgex = bool(r0["low_target_gex"])
                gc = float(r0["guide_correlation_all"]) if pd.notna(r0["guide_correlation_all"]) else np.nan
                rec[f"ontarget_{c}"] = ot
                rec[f"ng_{c}"] = ng
                rec[f"gcorr_{c}"] = gc
                if not (ot and ng >= 2 and not nb and not doff and not lgex):
                    ok_intrinsic = False
                if not (ot and ng >= 2 and not nb and not doff and not lgex and int(r0["n_downstream"]) >= 100 and (np.isnan(gc) or gc > 0.10)):
                    ok_active = False
            rec["passes_intrinsic_qc"] = ok_intrinsic
            rec["passes_target_agnostic_active"] = ok_active
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "exp01_subunit_qc_ledger.tsv"), sep="\t", index=False)
    print(f"[exp01] Target-agnostic active subunits: {list(df.loc[df['passes_target_agnostic_active'], 'subunit'])}", flush=True)
    return df


def fetch_promoter_sequences_ucsc(genes_df: pd.DataFrame, pad: int = 1000) -> dict:
    """Fetch +/- pad bp around human hg38 TSS via UCSC REST API in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    def _one(r):
        g = r.gene_name
        chrom = str(r.chrom)
        if not chrom.startswith("chr"):
            chrom = "chr" + chrom
        tss = int(r.tss)
        start = max(0, tss - pad)
        end = tss + pad
        url = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={chrom};start={start};end={end}"
        try:
            with urllib.request.urlopen(url, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return g, data.get("dna", "").upper()
        except Exception:
            return g, ""

    rows = list(genes_df.itertuples())
    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(ex.map(_one, rows))


def guide_and_weight_checks(rob, cache=CACHE):
    """Rebuild physical-guide and subunit effects against within-donor NT controls."""
    meta = pd.read_csv(os.path.join(cache, "gw_meta.tsv"), sep="\t")
    names = np.load(os.path.join(cache, "gw_genes.npy"), allow_pickle=True)
    indices = pd.Index(names).get_indexer(rob.gene)
    assert (indices >= 0).all()
    x = np.load(os.path.join(cache, "gw_cpm.npy"), mmap_mode="r")[:, indices].astype(float)
    states = ("Rest", "Stim48hr")
    donors = sorted(meta.donor.unique())
    cols = ["n_cells", "total_counts"]
    # Each array is donor x state x gene. Missing guide/donor combinations stay missing.
    template = np.full((len(donors), 2, len(indices)), np.nan)
    methods = {k: [] for k in ("equal", "cell_weighted", "count_weighted", "matched_nt")}
    guides = {}
    guide_rows = []
    for sub in ACTIVE_6:
        sub_effects = {k: template.copy() for k in methods}
        ids = sorted(meta.loc[meta.grp == sub, "guide_id"].unique())
        assert len(ids) == 2
        for g in ids:
            guides[sub, g] = template.copy()
        for di, d in enumerate(donors):
            for si, state in enumerate(states):
                group = (meta.donor == d) & (meta.cond == state)
                nt = meta[group & (meta.grp == "NTC")]
                ko = meta[group & (meta.grp == sub)]
                if ko.empty:
                    continue
                ref = x[nt.index].mean(0)
                for g, rows in ko.groupby("guide_id"):
                    guides[sub, g][di, si] = np.log2((x[rows.index].mean(0) + 1) / (ref + 1))
                for key, weight in zip(("equal", "cell_weighted", "count_weighted"), (None, *cols)):
                    target = np.average(x[ko.index], axis=0, weights=None if weight is None else ko[weight])
                    ctrl = np.average(x[nt.index], axis=0, weights=None if weight is None else nt[weight])
                    sub_effects[key][di, si] = np.log2((target + 1) / (ctrl + 1))
                # Match on log cell count and log library size within donor/state.
                nt_cov = np.log1p(nt[cols].to_numpy())
                from scipy.spatial import cKDTree
                near = cKDTree(nt_cov).query(np.log1p(ko[cols].to_numpy()), k=25)[1]
                matched_ref = x[nt.index.to_numpy()[near]].mean(axis=(0, 1))
                sub_effects["matched_nt"][di, si] = np.log2((x[ko.index].mean(0) + 1) / (matched_ref + 1))
        for key, effects in sub_effects.items():
            methods[key].append(effects)

    arms = {}
    for (sub, guide), eff in guides.items():
        paired = np.isfinite(eff[:, :, 0]).all(axis=1)
        arms[sub, guide] = np.nanmean(eff, axis=0)
        for state_i, state in enumerate(states):
            frame = pd.DataFrame({"gene": rob.gene, "subunit": sub, "guide_id": guide,
                                  "state": state, "n_donors": np.isfinite(eff[:, state_i, 0]).sum(),
                                  "n_paired_donors": paired.sum(), "effect": arms[sub, guide][state_i],
                                  "paired_effect": eff[paired, state_i].mean(0)})
            guide_rows.append(frame)
    pd.concat(guide_rows).to_csv(os.path.join(OUT_DIR, "exp01_physical_guide_effects.tsv"), sep="\t", index=False)

    tests = {k: np.nanmean(v, axis=1) for k, v in methods.items()}
    tests["every_subunit_donor"] = np.concatenate(methods["equal"], axis=0)
    tests["all_physical_guides"] = np.stack(list(arms.values()))
    tests["all_paired_physical_guides"] = np.stack([
        eff[np.isfinite(eff[:, :, 0]).all(axis=1)].mean(0) for eff in guides.values()])
    tests["MED12_physical_guides"] = np.stack([a for (s, g), a in arms.items() if s == "MED12"])
    positions, coverage = [], []
    with h5py.File(BY_GUIDE, "r") as src:
        for ordinal, key in enumerate(("guide_1", "guide_2"), start=1):
            mod = src["mod"][key]
            obs = read_frame(mod["obs"]).reset_index(drop=True)
            var = read_frame(mod["var"])
            # The upstream position analysis has no effect for some candidate genes.
            column = {str(g): i for i, g in enumerate(var.gene_name)}
            gene_index = np.array([column.get(g, -1) for g in rob.gene])
            estimates = []
            for state, arm in zip(states, ("rest", "stim48")):
                rows = obs[obs.target_contrast_gene_name.isin(ACTIVE_6) & obs.culture_condition.eq(state)]
                vec = mod["layers"]["log_fc"][rows.index.to_numpy(), :].mean(axis=0, dtype=float)
                values = np.where(gene_index >= 0, vec[gene_index], np.nan)
                np.testing.assert_allclose(values, rob[f"guide{ordinal}_{arm}_mean"], atol=1e-6, equal_nan=True)
                estimates.append(values)
                coverage.append(dict(position=ordinal, state=state, n_subunits=len(rows),
                                     subunits=",".join(sorted(rows.target_contrast_gene_name))))
            positions.append(estimates)
    pd.DataFrame(coverage).to_csv(os.path.join(OUT_DIR, "exp01_guide_position_coverage.tsv"), sep="\t", index=False)
    tests["subunit_averaged_guide_positions"] = np.array(positions)
    flags = pd.DataFrame({"gene": rob.gene})
    for key, tensor in tests.items():
        for tag, sign in (("p2n", 1), ("n2p", -1)):
            flags[f"{key}_{tag}"] = ((sign * tensor[:, 0] > 0) & (sign * tensor[:, 1] < 0)).all(axis=0)
    return flags


def export_guide_checks():
    """Enrich the original per-gene tables and tabulate retention of each original set."""
    def path(name):
        return os.path.join(OUT_DIR, name + ".tsv")
    rob = pd.read_csv(path("exp01_donor_and_guide_robustness"), sep="\t")
    flags = guide_and_weight_checks(rob)
    for name in ("exp01_donor_and_guide_robustness", "table_S1_reversing_loci_master"):
        tab = pd.read_csv(path(name), sep="\t", float_precision="round_trip")
        tab = tab.drop(columns=flags.columns.drop("gene"), errors="ignore").merge(flags, on="gene", validate="one_to_one")
        tab = tab.rename(columns={"both_guides_flip_p2n": "legacy_subunit_averaged_positions_p2n"})
        tab.to_csv(path(name), sep="\t", index=False)
    rows = []
    for col, label, sign in (("in_strict_25_hist7", "strict25", "p2n"), ("in_strict_active6", "strict72", "p2n"),
                             ("in_strict_active6_n2p", "strict42", "n2p")):
        selected = tab[tab[col]]
        for key in flags.columns:
            if key.endswith("_" + sign):
                passed = selected.loc[selected[key], "gene"]
                rows.append({"original_set": label, "method": key.rsplit("_", 1)[0], "direction": sign,
                             "retained": len(passed), "denominator": len(selected), "genes": ",".join(sorted(passed))})
    counts = pd.DataFrame(rows)
    counts.to_csv(path("exp01_guide_weight_retention"), sep="\t", index=False)
    return counts.drop(columns="genes").to_dict(orient="records")



def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    nw, cpus, busy = configure_compute(max_self=20, max_machine=58)
    print(f"[exp01] compute_guard: busy={busy:.2f}, workers={nw}", flush=True)

    qc_ledger = build_qc_ledger()

    X = np.load(os.path.join(CACHE, "gw_cpm.npy"))
    gn = np.load(os.path.join(CACHE, "gw_genes.npy"), allow_pickle=True).astype(str)
    gids = np.load(os.path.join(CACHE, "gw_gene_ids.npy"), allow_pickle=True).astype(str)
    meta = pd.read_csv(os.path.join(CACHE, "gw_meta.tsv"), sep="\t")
    grp = meta["grp"].to_numpy()
    cnd = meta["cond"].to_numpy()
    dnr = meta["donor"].to_numpy()
    run_arr = meta["run_id"].astype(str).to_numpy()

    # Check which donors have Rest and Stim48hr in same 10x run
    ntc_runs = meta[meta["grp"] == "NTC"].groupby(["donor", "cond"])["run_id"].unique().to_dict()
    same_run_donors_48 = sorted([
        d for d in sorted(np.unique(dnr))
        if set(ntc_runs.get((d, "Rest"), [])) & set(ntc_runs.get((d, "Stim48hr"), []))
    ])
    print(f"[exp01] Confound-free Rest vs Stim48hr same-run donors: {same_run_donors_48}", flush=True)

    # Determine expressed genes union across Rest vs 8hr and Rest vs 48hr
    ntc_rest_m = X[(grp == "NTC") & (cnd == "Rest")].mean(axis=0, dtype=np.float64)
    ntc_8_m = X[(grp == "NTC") & (cnd == "Stim8hr")].mean(axis=0, dtype=np.float64)
    ntc_48_m = X[(grp == "NTC") & (cnd == "Stim48hr")].mean(axis=0, dtype=np.float64)
    expr_union = (np.maximum(ntc_rest_m, ntc_8_m) >= MIN_CPM) | (np.maximum(ntc_rest_m, ntc_48_m) >= MIN_CPM)
    expr_idx = np.where(expr_union)[0]
    X_sub = X[:, expr_idx].astype(np.float32)
    gn_sub = gn[expr_idx]
    gids_sub = gids[expr_idx]
    nG = len(gn_sub)
    print(f"[exp01] Expressed gene union: {nG} genes", flush=True)

    panels = {"ACTIVE_6": ACTIVE_6, "HIST_7": HIST_7}
    obs_panel = {}
    panel_specs = {}
    donors = sorted(np.unique(dnr))

    for pname, subs in panels.items():
        obs_panel[pname] = {}
        dc_cond = {}
        for arm, c_hi in ARMS:
            obs_panel[pname][arm] = compute_panel_effects(X_sub, grp, cnd, dnr, subs, c_hi, pc=1.0)
            dc_cond[c_hi] = obs_panel[pname][arm]["dc_counts_hi"]
            dc_cond["Rest"] = obs_panel[pname][arm]["dc_counts_lo"]
        panel_specs[pname] = {"M": len(subs), "dc_counts": dc_cond}

    # Build shared payload for parallel sham workers
    ntc_dc = {}
    ntc_dc_sum = {}
    for cond in ("Rest", "Stim8hr", "Stim48hr"):
        for d in donors:
            idx_dc = np.where((grp == "NTC") & (cnd == cond) & (dnr == d))[0]
            mat_dc = X_sub[idx_dc]
            ntc_dc[(cond, d)] = mat_dc
            ntc_dc_sum[(cond, d)] = mat_dc.sum(axis=0, dtype=np.float64)

    payload = {"ntc_dc": ntc_dc, "ntc_dc_sum": ntc_dc_sum, "donors": donors, "nG": nG}
    # The published 10,000 draws used twenty seeded streams. CPU availability
    # controls concurrent execution only; changing it must preserve every draw.
    n_streams = 20
    per_stream, remainder = divmod(B_SHAM, n_streams)
    batches = []
    for index in range(n_streams):
        n_draws = per_stream + int(index < remainder)
        if n_draws:
            batches.append((index, n_draws, SEED_SHAM + index * 1009, panel_specs))

    print(f"[exp01] {B_SHAM} joint sham draws, {len(batches)} seed streams, {nw} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker, initargs=(payload,)) as ex:
        results_batches = list(ex.map(_sham_batch_worker, batches))
    print(f"[exp01] Sham null simulation finished in {time.time() - t0:.1f}s", flush=True)

    # Concatenate replicate matrices across batches
    sham = {}
    for pname in panels:
        sham[pname] = {}
        keys_flat = ["sgn_dm_Rest", "sgn_dm_Stim8hr", "sgn_dm_Stim48hr",
                     "sgn_pool_Rest", "sgn_pool_Stim8hr", "sgn_pool_Stim48hr",
                     "abs_pool_Rest", "abs_pool_Stim8hr", "abs_pool_Stim48hr"]
        for k in keys_flat:
            sham[pname][k] = np.concatenate([b[pname][k] for b in results_batches], axis=0)
        sham[pname]["npos_dm"] = {
            c: np.concatenate([b[pname]["npos_dm"][c] for b in results_batches], axis=0)
            for c in ("Rest", "Stim8hr", "Stim48hr")
        }
        sham[pname]["npos_pool"] = {
            c: np.concatenate([b[pname]["npos_pool"][c] for b in results_batches], axis=0)
            for c in ("Rest", "Stim8hr", "Stim48hr")
        }
        sham[pname]["minabs_dm"] = {
            c: np.concatenate([b[pname]["minabs_dm"][c] for b in results_batches], axis=0)
            for c in ("Rest", "Stim8hr", "Stim48hr")
        }
    del results_batches

    summary = {
        "n_sham_replicates": B_SHAM,
        "n_perm_replicates": B_PERM,
        "confound_free_48h_donors": same_run_donors_48,
        "panels": {},
    }

    # Evaluate each panel and arm against the joint full-genome empirical null
    for pname, subs in panels.items():
        M = len(subs)
        summary["panels"][pname] = {"subunits": subs, "M": M, "arms": {}}
        sh = sham[pname]

        for arm, c_hi in ARMS:
            ob = obs_panel[pname][arm]
            expressed = np.maximum(ob["ref_lo_pool"], ob["ref_hi_pool"]) >= MIN_CPM
            n_expr = int(expressed.sum())

            # Means & SDs from sham null
            lo_dm_mat = sh["sgn_dm_Rest"][:, expressed]
            hi_dm_mat = sh[f"sgn_dm_{c_hi}"][:, expressed]
            d_dm_mat = hi_dm_mat - lo_dm_mat

            lo_pool_mat = sh["sgn_pool_Rest"][:, expressed]
            hi_pool_mat = sh[f"sgn_pool_{c_hi}"][:, expressed]
            d_pool_mat = hi_pool_mat - lo_pool_mat

            abs_d_pool_mat = sh[f"abs_pool_{c_hi}"][:, expressed] - sh["abs_pool_Rest"][:, expressed]

            m_lo_dm, sd_lo_dm = lo_dm_mat.mean(axis=0), np.maximum(lo_dm_mat.std(axis=0, ddof=1), 1e-8)
            m_hi_dm, sd_hi_dm = hi_dm_mat.mean(axis=0), np.maximum(hi_dm_mat.std(axis=0, ddof=1), 1e-8)
            m_d_dm, sd_d_dm = d_dm_mat.mean(axis=0), np.maximum(d_dm_mat.std(axis=0, ddof=1), 1e-8)

            m_lo_pl, sd_lo_pl = lo_pool_mat.mean(axis=0), np.maximum(lo_pool_mat.std(axis=0, ddof=1), 1e-8)
            m_hi_pl, sd_hi_pl = hi_pool_mat.mean(axis=0), np.maximum(hi_pool_mat.std(axis=0, ddof=1), 1e-8)
            m_d_pl, sd_d_pl = d_pool_mat.mean(axis=0), np.maximum(d_pool_mat.std(axis=0, ddof=1), 1e-8)
            m_abs, sd_abs = abs_d_pool_mat.mean(axis=0), np.maximum(abs_d_pool_mat.std(axis=0, ddof=1), 1e-8)

            # Observed arrays on expressed genes
            E_lo_dm = ob["E_lo_dm"][:, expressed]
            E_hi_dm = ob["E_hi_dm"][:, expressed]
            E_lo_pl = ob["E_lo_pool"][:, expressed]
            E_hi_pl = ob["E_hi_pool"][:, expressed]

            sgn_lo_dm = E_lo_dm.mean(axis=0)
            sgn_hi_dm = E_hi_dm.mean(axis=0)
            delta_dm = sgn_hi_dm - sgn_lo_dm
            npos_lo_dm = (E_lo_dm > 0).sum(axis=0)
            npos_hi_dm = (E_hi_dm > 0).sum(axis=0)
            minabs_lo_dm = np.min(np.abs(E_lo_dm), axis=0)
            minabs_hi_dm = np.min(np.abs(E_hi_dm), axis=0)

            sgn_lo_pl = E_lo_pl.mean(axis=0)
            sgn_hi_pl = E_hi_pl.mean(axis=0)
            delta_pl = sgn_hi_pl - sgn_lo_pl
            npos_lo_pl = (E_lo_pl > 0).sum(axis=0)
            npos_hi_pl = (E_hi_pl > 0).sum(axis=0)
            att_pl = np.abs(E_hi_pl).mean(axis=0) - np.abs(E_lo_pl).mean(axis=0)

            z_lo_dm = (sgn_lo_dm - m_lo_dm) / sd_lo_dm
            z_hi_dm = (sgn_hi_dm - m_hi_dm) / sd_hi_dm
            z_d_dm = (delta_dm - m_d_dm) / sd_d_dm

            z_lo_pl = (sgn_lo_pl - m_lo_pl) / sd_lo_pl
            z_hi_pl = (sgn_hi_pl - m_hi_pl) / sd_hi_pl
            z_d_pl = (delta_pl - m_d_pl) / sd_d_pl
            z_abs_pl = (att_pl - m_abs) / sd_abs

            # Two-sided normal p and BH-FDR for historical Dual-BH screen intersection
            p_lo_dm = 2.0 * stats.norm.sf(np.abs(z_lo_dm))
            p_hi_dm = 2.0 * stats.norm.sf(np.abs(z_hi_dm))
            fdr_lo_dm = bh_fdr(p_lo_dm)
            fdr_hi_dm = bh_fdr(p_hi_dm)
            iut_fdr_dm = np.maximum(fdr_lo_dm, fdr_hi_dm)

            # Gaussian-calibrated directional Intersection-Union Test (IUT) for composite no-reversal null
            # H0_p2n: mu_rest <= 0 OR mu_stim >= 0  -> p_IUT = max(p_rest^+, p_stim^-)
            p_iut_p2n = np.maximum(stats.norm.sf(z_lo_dm), stats.norm.cdf(z_hi_dm))
            fdr_iut_p2n = bh_fdr(p_iut_p2n)
            # H0_n2p: mu_rest >= 0 OR mu_stim <= 0  -> p_IUT = max(p_rest^-, p_stim^+)
            p_iut_n2p = np.maximum(stats.norm.cdf(z_lo_dm), stats.norm.sf(z_hi_dm))
            fdr_iut_n2p = bh_fdr(p_iut_n2p)
            min_abs_panel_dm = np.minimum(np.abs(sgn_lo_dm), np.abs(sgn_hi_dm))
            min_abs_subunit_dm = np.minimum(minabs_lo_dm, minabs_hi_dm)

            # Sham z matrices (using LOO mean/sd would be identical within 1e-4 at B=10000; use standardized matrix)
            Z_lo_sham = (lo_dm_mat - m_lo_dm) / sd_lo_dm
            Z_hi_sham = (hi_dm_mat - m_hi_dm) / sd_hi_dm
            Z_d_sham = (d_dm_mat - m_d_dm) / sd_d_dm

            # Joint genome-wide replicate counts K_b for every criterion
            np_lo_dm_sh = sh["npos_dm"]["Rest"][:, expressed]
            np_hi_dm_sh = sh["npos_dm"][c_hi][:, expressed]
            np_lo_pl_sh = sh["npos_pool"]["Rest"][:, expressed]
            np_hi_pl_sh = sh["npos_pool"][c_hi][:, expressed]
            ma_lo_sh = sh["minabs_dm"]["Rest"][:, expressed]
            ma_hi_sh = sh["minabs_dm"][c_hi][:, expressed]

            def summarize_k(obs_mask, sham_mask_mat):
                k_obs = int(obs_mask.sum())
                kb = sham_mask_mat.sum(axis=1)
                e_k = float(kb.mean())
                sd_k = float(kb.std(ddof=1))
                q95 = float(np.quantile(kb, 0.95))
                q99 = float(np.quantile(kb, 0.99))
                max_k = int(kb.max())
                p_emp = float((1 + int((kb >= k_obs).sum())) / (B_SHAM + 1))
                fdp = float(e_k / k_obs) if k_obs > 0 else None
                return {
                    "K_obs": k_obs, "E_Kb": e_k, "SD_Kb": sd_k,
                    "q95_Kb": q95, "q99_Kb": q99, "max_Kb": max_k,
                    "P_emp": p_emp, "FDP_est": fdp,
                    "genes": sorted(gn_sub[expressed][obs_mask].tolist()) if k_obs <= 600 else None,
                }

            joint_tests = {}
            # Strict all-M flip under donor-matched & pooled, plus floor sensitivities
            for floor in (0.0, 0.10, 0.15, 0.20):
                fl_tag = f"floor_{floor:.2f}"
                if floor == 0.0:
                    obs_dn_dm = (npos_lo_dm == M) & (npos_hi_dm == 0)
                    sh_dn_dm = (np_lo_dm_sh == M) & (np_hi_dm_sh == 0)
                    obs_up_dm = (npos_lo_dm == 0) & (npos_hi_dm == M)
                    sh_up_dm = (np_lo_dm_sh == 0) & (np_hi_dm_sh == M)
                else:
                    obs_dn_dm = (npos_lo_dm == M) & (npos_hi_dm == 0) & (minabs_lo_dm >= floor) & (minabs_hi_dm >= floor)
                    sh_dn_dm = (np_lo_dm_sh == M) & (np_hi_dm_sh == 0) & (ma_lo_sh >= floor) & (ma_hi_sh >= floor)
                    obs_up_dm = (npos_lo_dm == 0) & (npos_hi_dm == M) & (minabs_lo_dm >= floor) & (minabs_hi_dm >= floor)
                    sh_up_dm = (np_lo_dm_sh == 0) & (np_hi_dm_sh == M) & (ma_lo_sh >= floor) & (ma_hi_sh >= floor)
                joint_tests[f"strict_pos_to_neg_dm_{fl_tag}"] = summarize_k(obs_dn_dm, sh_dn_dm)
                joint_tests[f"strict_neg_to_pos_dm_{fl_tag}"] = summarize_k(obs_up_dm, sh_up_dm)

            # Pooled strict (matches legacy 25-gene definition on HIST_7!)
            joint_tests["strict_pos_to_neg_pooled_floor_0.00"] = summarize_k(
                (npos_lo_pl == M) & (npos_hi_pl == 0),
                (np_lo_pl_sh == M) & (np_hi_pl_sh == 0),
            )
            joint_tests["strict_neg_to_pos_pooled_floor_0.00"] = summarize_k(
                (npos_lo_pl == 0) & (npos_hi_pl == M),
                (np_lo_pl_sh == 0) & (np_hi_pl_sh == M),
            )

            # Calibrated z thresholds (symmetric)
            for z0 in (2.0, 2.5, 3.0):
                zt = f"z_{z0:.1f}"
                joint_tests[f"calib_pos_to_neg_{zt}"] = summarize_k(
                    (z_lo_dm > z0) & (z_hi_dm < -z0),
                    (Z_lo_sham > z0) & (Z_hi_sham < -z0),
                )
                joint_tests[f"calib_neg_to_pos_{zt}"] = summarize_k(
                    (z_lo_dm < -z0) & (z_hi_dm > z0),
                    (Z_lo_sham < -z0) & (Z_hi_sham > z0),
                )
                joint_tests[f"calib_bidirectional_{zt}"] = summarize_k(
                    ((z_lo_dm > z0) & (z_hi_dm < -z0)) | ((z_lo_dm < -z0) & (z_hi_dm > z0)),
                    ((Z_lo_sham > z0) & (Z_hi_sham < -z0)) | ((Z_lo_sham < -z0) & (Z_hi_sham > z0)),
                )

            # Unidirectional state-amplified classes
            joint_tests["state_amplified_neg_deepening"] = summarize_k(
                (z_lo_dm < -2.0) & (z_hi_dm < -2.0) & (z_d_dm < -3.0),
                (Z_lo_sham < -2.0) & (Z_hi_sham < -2.0) & (Z_d_sham < -3.0),
            )
            joint_tests["state_amplified_pos_deepening"] = summarize_k(
                (z_lo_dm > 2.0) & (z_hi_dm > 2.0) & (z_d_dm > 3.0),
                (Z_lo_sham > 2.0) & (Z_hi_sham > 2.0) & (Z_d_sham > 3.0),
            )

            # BH-FDR < 0.05 IUT sets (observed)
            fdr_p2n = (iut_fdr_dm < 0.05) & (z_lo_dm > 0) & (z_hi_dm < 0)
            fdr_n2p = (iut_fdr_dm < 0.05) & (z_lo_dm < 0) & (z_hi_dm > 0)

            # Save full genomewide table
            ctrl_lo = ob["ref_lo_pool"][expressed]
            ctrl_hi = ob["ref_hi_pool"][expressed]
            ind_arr = np.log2((ctrl_hi + 1.0) / (ctrl_lo + 1.0))

            df_gw = pd.DataFrame({
                "gene": gn_sub[expressed],
                "ensembl_id": gids_sub[expressed],
                "ctrl_lo": ctrl_lo,
                "ctrl_hi": ctrl_hi,
                "induction": ind_arr,
                "sgnE_lo_dm": sgn_lo_dm,
                "sgnE_hi_dm": sgn_hi_dm,
                "delta_dm": delta_dm,
                "z_lo_dm": z_lo_dm,
                "z_hi_dm": z_hi_dm,
                "z_delta_dm": z_d_dm,
                "iut_fdr_dm": iut_fdr_dm,
                "p_iut_p2n": p_iut_p2n,
                "fdr_iut_p2n": fdr_iut_p2n,
                "p_iut_n2p": p_iut_n2p,
                "fdr_iut_n2p": fdr_iut_n2p,
                "min_abs_panel_dm": min_abs_panel_dm,
                "min_abs_subunit_dm": min_abs_subunit_dm,
                "npos_lo_dm": npos_lo_dm,
                "npos_hi_dm": npos_hi_dm,
                "minabs_lo_dm": minabs_lo_dm,
                "minabs_hi_dm": minabs_hi_dm,
                "sgnE_lo_pool": sgn_lo_pl,
                "sgnE_hi_pool": sgn_hi_pl,
                "delta_pool": delta_pl,
                "z_lo_pool": z_lo_pl,
                "z_hi_pool": z_hi_pl,
                "z_delta_pool": z_d_pl,
                "npos_lo_pool": npos_lo_pl,
                "npos_hi_pool": npos_hi_pl,
                "attenuation_pool": att_pl,
                "sham_mean_attenuation": m_abs,
                "sham_sd_attenuation": sd_abs,
                "z_attenuation_pool": z_abs_pl,
                "pct_z_delta_dm": pct_rank(z_d_dm),
                "fdr_pos_to_neg": fdr_p2n,
                "fdr_neg_to_pos": fdr_n2p,
            })
            df_gw.to_csv(os.path.join(OUT_DIR, f"exp01_genomewide_{pname}_{arm}.tsv"), sep="\t", index=False)

            # Focus loci readout
            loci_out = {}
            idx_g = {g: i for i, g in enumerate(df_gw["gene"])}
            for g in HYPO_LOCI:
                if g in idx_g:
                    loci_out[g] = df_gw.iloc[idx_g[g]].to_dict()

            # Induction-stratum calibration stability check
            bins = [-np.inf, 0, 1, 2, 3, 4, np.inf]
            labels = ["<=0", "0-1", "1-2", "2-3", "3-4", ">4"]
            cut = pd.cut(df_gw["induction"], bins=bins, labels=labels)
            A_mat = np.column_stack([np.ones(n_expr), df_gw["induction"].to_numpy()])
            resid_abs = att_pl - A_mat @ np.linalg.lstsq(A_mat, att_pl, rcond=None)[0]
            strata = []
            for lv in labels:
                m = (cut == lv).to_numpy()
                if m.sum() > 5:
                    strata.append({
                        "stratum": lv,
                        "n": int(m.sum()),
                        "sd_resid_abs": float(resid_abs[m].std()),
                        "sd_z_delta_dm": float(z_d_dm[m].std()),
                    })

            summary["panels"][pname]["arms"][arm] = {
                "n_expressed": n_expr,
                "joint_null_tests": joint_tests,
                "fdr_pos_to_neg_count": int(fdr_p2n.sum()),
                "fdr_neg_to_pos_count": int(fdr_n2p.sum()),
                "fdr_pos_to_neg_genes": sorted(df_gw.loc[fdr_p2n, "gene"].tolist()),
                "fdr_neg_to_pos_genes": sorted(df_gw.loc[fdr_n2p, "gene"].tolist()),
                "focus_loci": loci_out,
                "induction_strata": strata,
                "dm_vs_pool_delta_pearson": float(np.corrcoef(delta_dm, delta_pl)[0, 1]),
            }
            print(
                f"  [{pname} | {arm}] expr={n_expr} | "
                f"strict_p2n_dm={joint_tests['strict_pos_to_neg_dm_floor_0.00']['K_obs']} "
                f"(E[K]={joint_tests['strict_pos_to_neg_dm_floor_0.00']['E_Kb']:.2f}, "
                f"q99={joint_tests['strict_pos_to_neg_dm_floor_0.00']['q99_Kb']:.1f}, "
                f"max={joint_tests['strict_pos_to_neg_dm_floor_0.00']['max_Kb']}, "
                f"P={joint_tests['strict_pos_to_neg_dm_floor_0.00']['P_emp']:.4g}) | "
                f"calib_p2n_z2={joint_tests['calib_pos_to_neg_z_2.0']['K_obs']} "
                f"(E[K]={joint_tests['calib_pos_to_neg_z_2.0']['E_Kb']:.2f}, "
                f"P={joint_tests['calib_pos_to_neg_z_2.0']['P_emp']:.4g}) | "
                f"calib_n2p_z2={joint_tests['calib_neg_to_pos_z_2.0']['K_obs']} "
                f"(E[K]={joint_tests['calib_neg_to_pos_z_2.0']['E_Kb']:.2f}, "
                f"P={joint_tests['calib_neg_to_pos_z_2.0']['P_emp']:.4g})",
                flush=True,
            )

    # Free sham matrices before downstream audits
    del sham

    # Build master candidate gene union (strict 25 HIST_7 + strict ACTIVE_6 + FDR p2n + FDR n2p + HYPO_LOCI)
    gw_h7 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv"), sep="\t")
    gw_a6 = pd.read_csv(os.path.join(OUT_DIR, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    strict_25 = sorted(gw_h7.loc[(gw_h7["npos_lo_pool"] == 7) & (gw_h7["npos_hi_pool"] == 0), "gene"].tolist())
    strict_a6 = sorted(gw_a6.loc[(gw_a6["npos_lo_dm"] == 6) & (gw_a6["npos_hi_dm"] == 0), "gene"].tolist())
    strict_a6_n2p = sorted(gw_a6.loc[(gw_a6["npos_lo_dm"] == 0) & (gw_a6["npos_hi_dm"] == 6), "gene"].tolist())
    fdr_p2n_a6 = sorted(gw_a6.loc[gw_a6["fdr_pos_to_neg"], "gene"].tolist())
    fdr_n2p_a6 = sorted(gw_a6.loc[gw_a6["fdr_neg_to_pos"], "gene"].tolist())
    cand_genes = sorted(set(strict_25 + strict_a6 + strict_a6_n2p + fdr_p2n_a6 + fdr_n2p_a6 + HYPO_LOCI))
    print(f"[exp01] Master candidate union: {len(cand_genes)} genes (strict_25={len(strict_25)}, strict_a6_p2n={len(strict_a6)}, strict_a6_n2p={len(strict_a6_n2p)}, fdr_p2n={len(fdr_p2n_a6)}, fdr_n2p={len(fdr_n2p_a6)})", flush=True)

    # Donor-by-donor, LODO, Confound-free R2, and Guide-level (LOGO + by_guide.h5mu) breakdown
    cand_idx_in_gn = [int(np.where(gn == g)[0][0]) for g in cand_genes if g in set(gn)]
    cand_genes = [gn[i] for i in cand_idx_in_gn]
    X_cand = X[:, cand_idx_in_gn].astype(np.float64)

    # Load by_guide.h5mu for ACTIVE_6 + CDK8 across Rest / Stim48hr
    g1_map, g2_map = {}, {}
    with h5py.File(BY_GUIDE, "r") as f:
        for mk, mp in (("guide_1", g1_map), ("guide_2", g2_map)):
            obs_m = read_frame(f["mod"][mk]["obs"])
            var_m = read_frame(f["mod"][mk]["var"])
            vgenes = var_m["gene_name"].astype(str).to_numpy()
            vgi = {g: i for i, g in enumerate(vgenes)}
            cidx = [vgi.get(g, -1) for g in cand_genes]
            lfc_ds = f["mod"][mk]["layers"]["log_fc"]
            sub_m = obs_m[obs_m["target_contrast_gene_name"].isin(HIST_7 + ["USP22", "ATXN7L3"])]
            for pos, r in enumerate(sub_m.itertuples()):
                row_i = obs_m.index.get_loc(r.Index)
                if isinstance(row_i, slice):
                    row_i = row_i.start
                elif isinstance(row_i, np.ndarray):
                    row_i = int(np.where(row_i)[0][0])
                vec = lfc_ds[int(row_i), :]
                vals = np.array([float(vec[j]) if j >= 0 else np.nan for j in cidx])
                mp[(str(r.target_contrast_gene_name), str(r.culture_condition))] = vals

    rob_rows = []
    for gi_c, g in enumerate(cand_genes):
        row = {"gene": g}
        # Per donor ACTIVE_6 signed mean at Rest and Stim48hr
        d_rest_vals, d_48_vals = [], []
        for d in donors:
            r_effs, s_effs = [], []
            ref_r = float(X_cand[(grp == "NTC") & (cnd == "Rest") & (dnr == d), gi_c].mean())
            ref_s = float(X_cand[(grp == "NTC") & (cnd == "Stim48hr") & (dnr == d), gi_c].mean())
            for s in ACTIVE_6:
                ir = (grp == s) & (cnd == "Rest") & (dnr == d)
                is_ = (grp == s) & (cnd == "Stim48hr") & (dnr == d)
                if ir.any():
                    r_effs.append(np.log2((float(X_cand[ir, gi_c].mean()) + 1.0) / (ref_r + 1.0)))
                if is_.any():
                    s_effs.append(np.log2((float(X_cand[is_, gi_c].mean()) + 1.0) / (ref_s + 1.0)))
            rm, sm = float(np.mean(r_effs)), float(np.mean(s_effs))
            d_rest_vals.append(rm)
            d_48_vals.append(sm)
            row[f"rest_{d}"] = rm
            row[f"stim48_{d}"] = sm
        row["n_donors_pos_to_neg"] = int(sum(1 for a, b in zip(d_rest_vals, d_48_vals) if a > 0 and b < 0))
        row["n_donors_neg_to_pos"] = int(sum(1 for a, b in zip(d_rest_vals, d_48_vals) if a < 0 and b > 0))
        row["n_donors_delta_neg"] = int(sum(1 for a, b in zip(d_rest_vals, d_48_vals) if (b - a) < 0))

        # Confound-free same-run 2-donor subset
        r2_r = [d_rest_vals[donors.index(d)] for d in same_run_donors_48]
        r2_s = [d_48_vals[donors.index(d)] for d in same_run_donors_48]
        row["r2_rest_mean"] = float(np.mean(r2_r))
        row["r2_stim48_mean"] = float(np.mean(r2_s))

        # Leave-one-subunit-out (LOSO) across ACTIVE_6
        loso_r, loso_s = [], []
        ref_r_all = {d: float(X_cand[(grp == "NTC") & (cnd == "Rest") & (dnr == d), gi_c].mean()) for d in donors}
        ref_s_all = {d: float(X_cand[(grp == "NTC") & (cnd == "Stim48hr") & (dnr == d), gi_c].mean()) for d in donors}
        sub_r_dm, sub_s_dm = {}, {}
        for s in ACTIVE_6:
            sr = [np.log2((float(X_cand[(grp == s) & (cnd == "Rest") & (dnr == d), gi_c].mean()) + 1.0) / (ref_r_all[d] + 1.0))
                  for d in donors if ((grp == s) & (cnd == "Rest") & (dnr == d)).any()]
            ss = [np.log2((float(X_cand[(grp == s) & (cnd == "Stim48hr") & (dnr == d), gi_c].mean()) + 1.0) / (ref_s_all[d] + 1.0))
                  for d in donors if ((grp == s) & (cnd == "Stim48hr") & (dnr == d)).any()]
            sub_r_dm[s] = float(np.mean(sr))
            sub_s_dm[s] = float(np.mean(ss))
            row[f"sub_rest_{s}"] = sub_r_dm[s]
            row[f"sub_stim48_{s}"] = sub_s_dm[s]
        for drop_s in ACTIVE_6:
            loso_r.append(np.mean([v for k, v in sub_r_dm.items() if k != drop_s]))
            loso_s.append(np.mean([v for k, v in sub_s_dm.items() if k != drop_s]))
        row["loso_rest_min"] = float(np.min(loso_r))
        row["loso_stim48_max"] = float(np.max(loso_s))

        # Guide-1 & Guide-2 concordance (ACTIVE_6)
        g1_r = [g1_map[(s, "Rest")][gi_c] for s in ACTIVE_6 if (s, "Rest") in g1_map]
        g2_r = [g2_map[(s, "Rest")][gi_c] for s in ACTIVE_6 if (s, "Rest") in g2_map]
        g1_s = [g1_map[(s, "Stim48hr")][gi_c] for s in ACTIVE_6 if (s, "Stim48hr") in g1_map]
        g2_s = [g2_map[(s, "Stim48hr")][gi_c] for s in ACTIVE_6 if (s, "Stim48hr") in g2_map]
        row["guide1_rest_mean"] = float(np.nanmean(g1_r))
        row["guide2_rest_mean"] = float(np.nanmean(g2_r))
        row["guide1_stim48_mean"] = float(np.nanmean(g1_s))
        row["guide2_stim48_mean"] = float(np.nanmean(g2_s))
        row["both_guides_flip_p2n"] = bool(
            (np.nanmean(g1_r) > 0) and (np.nanmean(g2_r) > 0) and (np.nanmean(g1_s) < 0) and (np.nanmean(g2_s) < 0)
        )
        rob_rows.append(row)

    df_rob = pd.DataFrame(rob_rows)
    df_rob.to_csv(os.path.join(OUT_DIR, "exp01_donor_and_guide_robustness.tsv"), sep="\t", index=False)

    # Hartman et al. (2026) CRISPRi seed off-target audit
    hz = pd.read_csv(os.path.join(HARTMAN_DIR, "sgrna_zhu.csv"))
    tss_df = pd.read_csv(os.path.join(HARTMAN_DIR, "tss_map.csv"))
    hz_sub = hz[hz["target_gene_name"].isin(HIST_7 + ["USP22", "ATXN7L3"])].copy()
    rc_tbl = str.maketrans("ACGT", "TGCA")
    sub_tss = tss_df[tss_df["gene_name"].isin(cand_genes)].drop_duplicates("gene_name")
    prom_seqs = fetch_promoter_sequences_ucsc(sub_tss, pad=1000)

    seed_rows = []
    for g in cand_genes:
        seq = prom_seqs.get(g, "")
        hits_8 = []
        hits_10 = []
        if seq:
            for r in hz_sub.itertuples():
                gseq = str(r.seq_last19bp).upper()
                # Check PAM-proximal 3' seed (last 8bp and last 10bp) on both strands
                for kmer_len, bucket in ((8, hits_8), (10, hits_10)):
                    seed = gseq[-kmer_len:]
                    rc_seed = seed.translate(rc_tbl)[::-1]
                    if seed in seq or rc_seed in seq:
                        bucket.append(str(r.sgRNA))
        nt_flag = hz_sub["nearest_within2kb_nontarget_gene_name"].dropna().astype(str).tolist()
        seed_rows.append({
            "gene": g,
            "promoter_fetched": bool(seq),
            "n_guides_10mer_seed_hit": len(hits_10),
            "guides_10mer_seed_hit": ",".join(hits_10),
            "n_guides_8mer_seed_hit": len(hits_8),
            "guides_8mer_seed_hit": ",".join(hits_8),
            "in_zhu_nearby_2kb_nontarget": g in nt_flag,
        })
    df_seed = pd.DataFrame(seed_rows)
    df_seed.to_csv(os.path.join(OUT_DIR, "exp01_hartman_seed_audit.tsv"), sep="\t", index=False)

    # Build clean Table S1 merging genomewide stats (HIST_7 & ACTIVE_6), donor/guide robustness, and Hartman seed audit
    s1 = (
        gw_a6[gw_a6["gene"].isin(cand_genes)]
        .merge(
            gw_h7[gw_h7["gene"].isin(cand_genes)][
                ["gene", "sgnE_lo_pool", "sgnE_hi_pool", "delta_pool", "npos_lo_pool", "npos_hi_pool"]
            ].rename(columns={
                "sgnE_lo_pool": "hist7_sgnE_lo",
                "sgnE_hi_pool": "hist7_sgnE_hi",
                "delta_pool": "hist7_delta",
                "npos_lo_pool": "hist7_npos_lo",
                "npos_hi_pool": "hist7_npos_hi",
            }),
            on="gene",
            how="left",
        )
        .merge(df_rob, on="gene", how="left")
        .merge(df_seed, on="gene", how="left")
    )
    s1["in_strict_25_hist7"] = s1["gene"].isin(strict_25)
    s1["in_strict_active6"] = s1["gene"].isin(strict_a6)
    s1["in_strict_active6_n2p"] = s1["gene"].isin(strict_a6_n2p)
    s1.sort_values(["in_strict_25_hist7", "in_strict_active6", "in_strict_active6_n2p", "z_delta_dm"], ascending=[False, False, False, True]).to_csv(
        os.path.join(OUT_DIR, "table_S1_reversing_loci_master.tsv"), sep="\t", index=False
    )

    # Also summarize robustness counts into summary JSON
    s1_strict25 = s1[s1["in_strict_25_hist7"]]
    s1_active6_strict = s1[s1["in_strict_active6"]]
    summary["robustness_audit"] = {
        "strict_25_hist7_count": int(len(s1_strict25)),
        "strict_25_subunit_averaged_guide_positions": int(s1_strict25["both_guides_flip_p2n"].sum()),
        "strict_25_ge3_donors_flip": int((s1_strict25["n_donors_pos_to_neg"] >= 3).sum()),
        "strict_25_all4_donors_flip": int((s1_strict25["n_donors_pos_to_neg"] == 4).sum()),
        "strict_25_r2_same_run_flip": int(((s1_strict25["r2_rest_mean"] > 0) & (s1_strict25["r2_stim48_mean"] < 0)).sum()),
        "strict_25_zero_10mer_seed_hits": int((s1_strict25["n_guides_10mer_seed_hit"] == 0).sum()),
        "strict_active6_count": int(len(s1_active6_strict)),
        "strict_active6_subunit_averaged_guide_positions": int(s1_active6_strict["both_guides_flip_p2n"].sum()),
        "strict_active6_ge3_donors_flip": int((s1_active6_strict["n_donors_pos_to_neg"] >= 3).sum()),
        "strict_active6_r2_same_run_flip": int(((s1_active6_strict["r2_rest_mean"] > 0) & (s1_active6_strict["r2_stim48_mean"] < 0)).sum()),
        "strict_active6_zero_10mer_seed_hits": int((s1_active6_strict["n_guides_10mer_seed_hit"] == 0).sum()),
        "guide_library_flags_all_zero": bool((~hz_sub["flag"].astype(bool)).all()),
    }

    from empirical_directional import empirical_directional
    empirical_directional(CACHE, OUT_DIR, ACTIVE_6)
    summary["guide_and_weight_retention"] = export_guide_checks()
    with open(os.path.join(OUT_DIR, "exp01_census_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[exp01] Complete in {time.time() - t0:.1f}s -> exp01_census_summary.json & table_S1_reversing_loci_master.tsv", flush=True)


if __name__ == "__main__":
    main()
