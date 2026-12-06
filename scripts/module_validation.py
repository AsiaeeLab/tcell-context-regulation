"""Validate discovery-module means with biological donors and an independent gene selection."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def validate_modules(cache, output):
    cache, output = Path(cache), Path(output)
    import json
    with (output / "exp01_census_summary.json").open() as fh:
        declared = json.load(fh)["panels"]["ACTIVE_6"]["subunits"]
    disjoint_controls(cache, output, declared)
    modules = pd.read_csv(output / "exp02_module_permutation.tsv", sep="\t", float_precision="round_trip")
    gw = pd.read_csv(output / "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv", sep="\t")
    hist = pd.read_csv(output / "exp01_genomewide_HIST_7_Rest_vs_Stim48hr.tsv", sep="\t")
    fit = pd.read_csv(output / "exp03a_gse276096_edger_all.tsv", sep="\t")
    selected = fit.query("cell_type == 'Teff' and ko == 'MED12' and logFC_rest > 0 and logFC_stim < 0 and FDR_interaction_gw < .05")
    strict = hist.loc[(hist.npos_lo_pool == 7) & (hist.npos_hi_pool == 0), "gene"]
    genes = gw.gene[gw.gene.isin(set(selected.gene) | set(strict))]
    all_genes = pd.Index(np.load(cache / "gw_genes.npy", allow_pickle=True))
    x = np.load(cache / "gw_cpm.npy", mmap_mode="r")[:, all_genes.get_indexer(genes)]
    meta = pd.read_csv(cache / "gw_meta.tsv", sep="\t")
    donors = sorted(meta.donor.unique())
    signs = np.array(list(product([-1, 1], repeat=len(donors))))
    for i, row in modules.iterrows():
        subunits = row.subunits.split(",")
        effects = np.full((2, len(donors), len(subunits), len(genes)), np.nan)
        for state_i, state in enumerate(["Rest", "Stim48hr"]):
            for donor_i, donor in enumerate(donors):
                group = meta[(meta.donor == donor) & (meta.cond == state)]
                ref = x[group.index[group.grp == "NTC"]].mean(0, dtype=float)
                for j, sub in enumerate(subunits):
                    rows = group.index[group.grp == sub]
                    if len(rows):
                        effects[state_i, donor_i, j] = np.log2((x[rows].mean(0, dtype=float) + 1) / (ref + 1))
        shifts = np.nanmean((effects[1] - effects[0])[:, :, genes.isin(strict)], axis=(1, 2))
        for donor, delta in zip(donors, shifts):
            modules.loc[i, "strict25_delta_" + donor] = delta
        modules.loc[i, "p_strict25_donor_sign_flip"] = np.mean(abs(signs @ shifts) >= abs(shifts.sum()) - 1e-10)
        means = np.nanmean(effects[:, :, :, genes.isin(selected.gene)], axis=1).mean(axis=(1, 2))
        modules.loc[i, ["cas9_selected_rest", "cas9_selected_stim"]] = means
    modules["cas9_selected"] = len(selected)
    modules["cas9_selected_expressed_zhu"] = genes.isin(selected.gene).sum()
    modules.to_csv(output / "exp02_module_permutation.tsv", sep="\t", index=False)
    summary_file = output / "exp02_complex_summary.json"
    summary = json.loads(summary_file.read_text())
    summary["module_permutation"] = modules.to_dict(orient="records")
    disjoint = pd.read_csv(output / "exp02_disjoint_control_correlations.tsv", sep="\t")
    summary["disjoint_control_partitions"] = len(disjoint)
    summary["disjoint_control_median_r"] = float(disjoint.mean_cross_reference_r.median())
    summary_file.write_text(json.dumps(summary, indent=2))




def disjoint_controls(cache, output, active):
    """Thirty partitions of physical NT guides; each correlation uses disjoint references."""
    cache, output = Path(cache), Path(output)
    gw = pd.read_csv(output / "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv", sep="\t")
    meta = pd.read_csv(cache / "gw_meta.tsv", sep="\t")
    ids = pd.Index(np.load(cache / "gw_gene_ids.npy", allow_pickle=True))
    x = np.load(cache / "gw_cpm.npy", mmap_mode="r")[:, ids.get_indexer(gw.ensembl_id)]
    nt_ids = sorted(meta.loc[meta.grp == "NTC", "guide_id"].unique())
    donors = sorted(meta.donor.unique())
    strata = []
    for state in ["Rest", "Stim48hr"]:
        for donor in donors:
            g = meta[(meta.cond == state) & (meta.donor == donor)]
            controls = g[g.grp == "NTC"]
            target = np.stack([x[g.index[g.grp == s]].mean(0, dtype=float) for s in active])
            strata.append((target, x[controls.index], np.searchsorted(nt_ids, controls.guide_id)))
    rng = np.random.default_rng(12255)
    rows = []
    for rep in range(30):
        partition = rng.permutation(len(nt_ids)) % 2 == 0
        shifts = []
        for half in (False, True):
            effects = [np.log2((1 + target) / (1 + controls[partition[lookup] == half].mean(0, dtype=float)))
                       for target, controls, lookup in strata]
            shifts.append(np.mean(effects[len(donors):], axis=0) - np.mean(effects[:len(donors)], axis=0))
        n = len(active)
        cross = np.corrcoef(shifts[0], shifts[1])[:n, n:]
        rows.append({"partition": rep+1, "mean_cross_reference_r": cross[~np.eye(n, dtype=bool)].mean()})
    pd.DataFrame(rows).to_csv(output / "exp02_disjoint_control_correlations.tsv", sep="\t", index=False)

