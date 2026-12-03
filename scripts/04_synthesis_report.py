#!/usr/bin/env python3
"""Aggregate verified metrics across Pillars 1-6 into SYNTHESIS_REPORT.md
and synthesis_all.json inside RESULTS_DIR.
"""
import json
import os
import sys
from pathlib import Path
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA, DATA_CACHE, FIGURES, RESULTS, TABLES, ensure_dirs, resolve_first
ensure_dirs()
import pandas as pd

OUT_DIR = str(RESULTS)


def load_json(name: str) -> dict:
    p = os.path.join(OUT_DIR, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def load_tsv(name: str) -> pd.DataFrame:
    p = os.path.join(OUT_DIR, name)
    return pd.read_csv(p, sep="\t") if os.path.exists(p) else pd.DataFrame()


def main() -> None:
    e1 = load_json("exp01_census_summary.json")
    e2 = load_json("exp02_complex_summary.json")
    e3 = load_json("exp03_summary.json")
    e4 = load_json("exp04_summary.json")
    e5 = load_json("exp05_summary.json")
    e6 = load_json("exp06_summary.json")

    lines = ["# v3 Multi-Dataset Synthesis Report", ""]

    # Pillar 1
    if e1:
        lines.append("## Pillar 1: Calibrated Sign-Reversal Census & Joint Genome-Wide Null")
        for pname in ("ACTIVE_6", "HIST_7"):
            pdat = e1.get("panels", {}).get(pname, {})
            lines.append(f"### Panel {pname} ({', '.join(pdat.get('subunits', []))})")
            for arm, adat in pdat.get("arms", {}).items():
                jt = adat.get("joint_null_tests", {})
                s_p2n = jt.get("strict_pos_to_neg_dm_floor_0.00", {})
                s_n2p = jt.get("strict_neg_to_pos_dm_floor_0.00", {})
                s_pool = jt.get("strict_pos_to_neg_pooled_floor_0.00", {})
                c_p2n = jt.get("calib_pos_to_neg_z_2.0", {})
                c_n2p = jt.get("calib_neg_to_pos_z_2.0", {})
                amp = jt.get("state_amplified_neg_deepening", {})
                lines.append(
                    f"- **{arm}** (`n_expr={adat.get('n_expressed')}`): "
                    f"strict +->- (DM) `K_obs={s_p2n.get('K_obs')}`, `E[K]={s_p2n.get('E_Kb', 0):.2f}`, "
                    f"`q99={s_p2n.get('q99_Kb', 0):.1f}`, `max={s_p2n.get('max_Kb')}`, `P_emp={s_p2n.get('P_emp', 1):.4g}`; "
                    f"strict +->- (pooled) `K_obs={s_pool.get('K_obs')}`, `E[K]={s_pool.get('E_Kb', 0):.2f}`, `P_emp={s_pool.get('P_emp', 1):.4g}`; "
                    f"strict -->+ (DM) `K_obs={s_n2p.get('K_obs')}`, `E[K]={s_n2p.get('E_Kb', 0):.2f}`, `P_emp={s_n2p.get('P_emp', 1):.4g}`; "
                    f"calib |z|>2 +->- `K_obs={c_p2n.get('K_obs')}` (`E[K]={c_p2n.get('E_Kb', 0):.2f}`, `P={c_p2n.get('P_emp', 1):.4g}`); "
                    f"calib |z|>2 -->+ `K_obs={c_n2p.get('K_obs')}` (`E[K]={c_n2p.get('E_Kb', 0):.2f}`, `P={c_n2p.get('P_emp', 1):.4g}`); "
                    f"FDR<0.05 +->-={adat.get('fdr_pos_to_neg_count')}, -->+={adat.get('fdr_neg_to_pos_count')}; "
                    f"state-amplified - -> -- `K_obs={amp.get('K_obs')}` (`P={amp.get('P_emp', 1):.4g}`)."
                )
        lines.append(f"- **Robustness Audit**: `{json.dumps(e1.get('robustness_audit', {}))}`")
        lines.append("")

    # Pillar 2
    if e2:
        lines.append("## Pillar 2: Complex Architectural Specificity")
        lines.append(f"- Mean delta correlation within Active-6 axis (genome-wide): `{e2.get('mean_within_axis_corr_gw', 0):.3f}`")
        lines.append(f"- Active-6 vs SAGA DUB: `{e2.get('mean_axis_vs_dub_corr_gw', 0):.3f}`; vs Mediator Tail: `{e2.get('mean_axis_vs_tail_corr_gw', 0):.3f}`; vs TFIID/BAF/PAF1C: `{e2.get('mean_axis_vs_tfiid_baf_paf_corr_gw', 0):.3f}`")
        lines.append("")

    # Pillar 3
    if e3:
        lines.append("## Pillar 3: GSE276096 KO & GSE278572 Perturb-CITE-seq Replication")
        g276 = e3.get("gse276096", {})
        lines.append(
            f"- **GSE276096 Teff MED12 KO**: strict-25 tested={g276.get('teff_med12_strict25_tested')}, "
            f"sign-flip (+->-)={g276.get('teff_med12_strict25_flip_p2n')}, "
            f"neg interaction (P<0.05)={g276.get('teff_med12_strict25_int_neg_p05')}, "
            f"FDR_p2n tested={g276.get('teff_med12_fdr_p2n_tested')}, flip={g276.get('teff_med12_fdr_p2n_flip')}"
        )
        df_sub = load_tsv("exp03_gse276096_submodule_summary.tsv")
        if len(df_sub):
            lines.append("- **GSE276096 Mediator Submodule Summary (`strict_25` & `fdr_p2n`)**:")
            for r in df_sub.itertuples():
                lines.append(
                    f"  - `{r.cell_type} {r.ko}`: rest_25={r.mean_rest_25:+.3f}, stim_25={r.mean_stim_25:+.3f}, "
                    f"int_25={r.mean_int_25:+.3f} (p={r.p_matched_int_25:.4g}), flip_25={r.frac_flip_25:.3f} (p={r.p_matched_flip_25:.4g}); "
                    f"fdr_p2n int={r.mean_int_fdr_p2n:+.3f} (p={r.p_matched_int_fdr_p2n:.4g})"
                )
        df_sr = load_tsv("exp03_gse278572_saga_med_set_replication.tsv")
        if len(df_sr):
            lines.append("- **GSE278572 SAGA/Mediator Perturb-CITE-seq Set Replication**:")
            for r in df_sr[df_sr["gene_set"].isin(["strict_25", "fdr_p2n"])].itertuples():
                lines.append(
                    f"  - `{r.cell_type} {r.coactivator} [{r.gene_set}]`: rest={r.mean_rest_lfc:+.3f}, "
                    f"stim={r.mean_stim_lfc:+.3f}, delta={r.mean_delta:+.3f} (p={r.p_matched_delta_lt:.4g}), "
                    f"flip={r.frac_flip_p2n:.3f} (p={r.p_matched_flip_gt:.4g})"
                )
        lines.append("")

    # Pillar 4
    if e4:
        lines.append("## Pillar 4: Trajectory Compression vs Locus-Specific Switching")
        lines.append(f"- `{json.dumps(e4)}`")
        lines.append("")

    # Pillar 5
    if e5:
        lines.append("## Pillar 5: Chromatin, Kinetics & TF Relay")
        lines.append(f"- `kinetics_gse138767`: `{json.dumps(e5.get('kinetics_gse138767', {}))}`")
        lines.append(f"- `h3k4_counts`: `{json.dumps(e5.get('chromatin', {}).get('h3k4_counts', {}))}`")
        lines.append(f"- `saga_in_med12_ipms`: `{json.dumps(e5.get('chromatin', {}).get('saga_in_med12_ipms', {}))}`")
        df_ch = load_tsv("exp05_chromatin_peaks_by_class.tsv")
        if len(df_ch):
            for r in df_ch.itertuples():
                lines.append(
                    f"  - `{r.gene_class}` (n={r.n_genes}): MED12_ChIP Rest={r.frac_MED12_ChIP_Rest:.3f}, "
                    f"Stim={r.frac_MED12_ChIP_Stim:.3f}, StimGained={r.frac_MED12_ChIP_StimGained:.3f} (OR={r.OR_MED12_StimGained:.2f}, p={r.p_MED12_StimGained:.4g}); "
                    f"H3K27ac MED12_Rest={r.mean_H3K27ac_MED12_Rest_lfc:+.3f} (p={r.p_H3K27ac_MED12_Rest_vs_bg:.4g}), "
                    f"MED12_Stim={r.mean_H3K27ac_MED12_Stim_lfc:+.3f} (p={r.p_H3K27ac_MED12_Stim_vs_bg:.4g}), "
                    f"TAF5L_Stim={r.mean_H3K27ac_TAF5L_Stim_lfc:+.3f} (p={r.p_H3K27ac_TAF5L_Stim_vs_bg:.4g})"
                )
        lines.append("")

    # Pillar 6
    if e6:
        lines.append("## Pillar 6: Immune Circuits & Autoimmune Genetics")
        lines.append(f"- Autoimmune loci in `strict_25`: {e6.get('autoimmune_loci_in_strict25', [])}")
        lines.append(f"- Autoimmune loci in `fdr_p2n`: {e6.get('autoimmune_loci_in_fdr_p2n', [])}")
        lines.append("")

    with open(os.path.join(OUT_DIR, "SYNTHESIS_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT_DIR, "synthesis_all.json"), "w", encoding="utf-8") as fh:
        json.dump({"exp01": e1, "exp02": e2, "exp03": e3, "exp04": e4, "exp05": e5, "exp06": e6}, fh, indent=2)
    print("Wrote SYNTHESIS_REPORT.md and synthesis_all.json")


if __name__ == "__main__":
    main()
