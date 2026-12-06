"""Count donor-by-state disjoint NT sham tails without retaining the sham matrices."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control


def empirical_directional(cache, output, subunits):
    cache, output = Path(cache), Path(output)
    genome = pd.read_csv(output / "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv", sep="\t")
    human = genome.gene != "PuroR"
    meta = pd.read_csv(cache / "gw_meta.tsv", sep="\t")
    ids = pd.Index(np.load(cache / "gw_gene_ids.npy", allow_pickle=True))
    ix = ids.get_indexer(genome.ensembl_id)
    assert (ix >= 0).all()
    matrix = np.load(cache / "gw_cpm.npy", mmap_mode="r")
    donors = sorted(meta.donor.unique())
    table = genome[["gene", "p_iut_p2n", "p_iut_n2p"]].rename(
        columns={"p_iut_p2n": "p_gaussian_p2n", "p_iut_n2p": "p_gaussian_n2p"})
    screen = ((genome.z_lo_dm * genome.z_hi_dm < 0) & (genome.z_lo_dm.abs() > 2)
              & (genome.z_hi_dm.abs() > 2) & human).to_numpy()
    table["screened"] = screen
    stats = []
    for draws, mask in [(10000, np.ones(len(genome), dtype=bool)), (100000, screen)]:
        seed, batch = (83924, 1) if draws == 10000 else (43027, 100)
        rng = np.random.default_rng(seed)
        observed = genome.loc[mask, ["sgnE_lo_dm", "sgnE_hi_dm"]].to_numpy().T
        strata = []
        for state_i, state in enumerate(("Rest", "Stim48hr")):
            for donor in donors:
                group = meta[(meta.cond == state) & (meta.donor == donor)]
                size = group.grp.value_counts().reindex(subunits, fill_value=0).to_numpy()
                assert size.min() > 0
                nt = np.ascontiguousarray(matrix[group.index[group.grp == "NTC"]][:, ix[mask]])
                strata.append((state_i, nt, nt.sum(0, dtype=float), size, np.r_[0, size.cumsum()[:-1]]))
        upper = np.zeros_like(observed, dtype=int)
        lower = upper.copy()
        strict_draws = []
        for start in range(0, draws, batch):
            effects = np.zeros((batch, 2, len(subunits), mask.sum()))
            for state_i, nt, total, sizes, offsets in strata:
                n_used = sizes.sum()
                if batch == 1:
                    selected = rng.choice(len(nt), n_used, replace=False)[None, :]
                else:
                    # Rejection sampling gives independent uniform ordered samples without replacement.
                    selected = rng.integers(len(nt), size=(batch, n_used))
                    duplicate = (np.diff(np.sort(selected, axis=1), axis=1) == 0).any(1)
                    while duplicate.any():
                        selected[duplicate] = rng.integers(len(nt), size=(duplicate.sum(), n_used))
                        duplicate = (np.diff(np.sort(selected, axis=1), axis=1) == 0).any(1)
                samples = nt[selected]
                reference = (total - samples.sum(axis=1, dtype=float)) / (len(nt) - n_used)
                targets = np.add.reduceat(samples, offsets, axis=1, dtype=float) / sizes[None, :, None]
                effects[:, state_i] += np.log2((1 + targets) / (1 + reference[:, None]))
            panel = effects.mean(2) / len(donors)
            upper += (panel >= observed).sum(0)
            lower += (panel <= observed).sum(0)
            if batch == 1:
                rest, stim = effects[0]
                strict_draws.append([((rest > 0).all(0) & (stim < 0).all(0)).sum(),
                                     ((rest < 0).all(0) & (stim > 0).all(0)).sum()])
        if strict_draws:
            pd.DataFrame(strict_draws, columns=["p2n", "n2p"]).to_csv(output / "exp01_independent_sham_counts.tsv", sep="\t", index=False)
        for direction, k in (("p2n", 0), ("n2p", 1)):
            tails = np.maximum(upper[0], lower[1]) if k == 0 else np.maximum(lower[0], upper[1])
            pvals = np.ones(len(genome))
            pvals[mask] = (1 + tails) / (1 + draws)
            table[f"p_{draws}_{direction}"] = pvals
            qvals = np.ones_like(pvals)
            qvals[human] = false_discovery_control(pvals[human])
            table[f"q_{draws}_{direction}"] = qvals
            strict = ((genome.npos_lo_dm == (6 if k == 0 else 0)) &
                      (genome.npos_hi_dm == (0 if k == 0 else 6)))
            stats.append(dict(draws=draws, seed=seed, tested=int((mask & human).sum()), bh_denominator=int(human.sum()),
                              direction=direction, discoveries=int((qvals < .05).sum()),
                              strict_overlap=int((strict & (qvals < .05)).sum())))
    table[human].to_csv(output / "exp01_empirical_directional_genes.tsv", sep="\t", index=False)
    pd.DataFrame(stats).to_csv(output / "exp01_empirical_directional_summary.tsv", sep="\t", index=False)



def panel_search_controls(cache, output, active):
    """Conditional search among ten active subunits and intact physical-NT-guide shams."""
    from itertools import combinations, product
    cache, output = Path(cache), Path(output)
    genome = pd.read_csv(output / "exp01_discovery_9853_human_summary.csv", usecols=["ensembl_id"])
    ix = pd.Index(np.load(cache / "gw_gene_ids.npy", allow_pickle=True)).get_indexer(genome.ensembl_id)
    matrix = np.load(cache / "gw_cpm.npy", mmap_mode="r")
    meta = pd.read_csv(cache / "gw_meta.tsv", sep="\t")
    qc = pd.read_csv(output / "exp01_subunit_qc_ledger.tsv", sep="\t")
    subs = sorted(qc.loc[qc.passes_target_agnostic_active, "subunit"])
    panels = list(combinations(range(len(subs)), len(active)))
    states = ["Rest", "Stim48hr"]
    donors = sorted(meta.donor.unique())
    nt_ids = sorted(meta.loc[meta.grp == "NTC", "guide_id"].unique())
    guide_ids = [g for s in active for g in sorted(meta.loc[meta.grp == s, "guide_id"].unique())]
    strata = []
    observed = np.zeros((2, len(subs), len(ix)))
    for st, dn in product(states, donors):
        group = meta[(meta.cond == st) & (meta.donor == dn)]
        nt = group[group.grp == "NTC"]
        x = np.ascontiguousarray(matrix[nt.index][:, ix])
        ref = x.mean(0, dtype=float)
        sizes = []
        for j, sub in enumerate(subs):
            rows = group.index[group.grp == sub]
            sizes.append(len(rows))
            observed[states.index(st), j] += np.log2((1 + matrix[rows][:, ix].mean(0, dtype=float)) / (1 + ref))
        lookup = pd.Index(nt.guide_id).get_indexer(nt_ids)
        strata.append((states.index(st), x, x.sum(0, dtype=float), np.array(sizes),
                       np.r_[0, np.cumsum(sizes)[:-1]], lookup, np.isin(guide_ids, group.guide_id)))
    def panel_counts(e):
        # Superset sums count genes passing every member of each six-of-ten panel.
        weights = 2 ** np.arange(len(subs))
        panel_masks = np.array([weights[list(p)].sum() for p in panels])
        result = []
        for sign in (1, -1):
            hits = (e[0] * sign > 0) & (e[1] * sign < 0)
            bins = np.bincount(weights @ hits, minlength=2 ** len(subs))
            for j in range(len(subs)):
                view = bins.reshape(-1, 2, 2 ** j)
                view[:, 0] += view[:, 1]
            result.append(bins[panel_masks])
        return np.array(result).T
    obs = panel_counts(observed)
    pd.DataFrame({"panel": [",".join(subs[i] for i in p) for p in panels],
                  "p2n": obs[:, 0], "n2p": obs[:, 1]}).to_csv(output / "exp01_all_210_panels.tsv", sep="\t", index=False)
    available = np.array([row[-1] for row in strata])
    lookups = np.array([row[-2] for row in strata])
    pools = [np.flatnonzero((lookups[available[:, j]] >= 0).all(0)) for j in range(len(guide_ids))]
    rows = []
    for mode, draws, seed in (("best_of_210", 2000, 34112), ("physical_guide_identity", 3000, 6712)):
        rng = np.random.default_rng(seed)
        for rep in range(draws):
            n_sub = len(subs) if mode == "best_of_210" else len(active)
            effects = np.zeros((2, n_sub, len(ix)))
            if mode == "physical_guide_identity":
                chosen = []
                for pool in pools:
                    g = rng.choice(pool)
                    while g in chosen:
                        g = rng.choice(pool)
                    chosen.append(g)
            for st, x, total, sizes, starts, lookup, avail in strata:
                if mode == "best_of_210":
                    ids = rng.choice(len(x), sizes.sum(), replace=False)
                    target = np.add.reduceat(x[ids], starts, axis=0, dtype=float) / sizes[:, None]
                else:
                    assigned = lookup[chosen]
                    ids = assigned[assigned >= 0]
                    mask = avail.reshape(n_sub, 2)
                    selected = x[np.maximum(assigned, 0)].reshape(n_sub, 2, -1)
                    target = (selected * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
                ref = (total - x[ids].sum(0, dtype=float)) / (len(x) - len(ids))
                effects[st] += np.log2((1 + target) / (1 + ref))
            if mode == "best_of_210":
                pos, neg = panel_counts(effects).max(0)
            else:
                rest, stim = effects
                pos = ((rest > 0).all(0) & (stim < 0).all(0)).sum()
                neg = ((rest < 0).all(0) & (stim > 0).all(0)).sum()
            rows.append((mode, seed, rep + 1, pos, neg))
    pd.DataFrame(rows, columns=["sham", "seed", "draw", "p2n", "n2p"]).to_csv(
        output / "exp01_panel_search_guide_shams.tsv", sep="\t", index=False)

