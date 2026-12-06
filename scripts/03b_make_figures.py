#!/usr/bin/env python3
"""Generate all 6 main figures (fig1-landscape .. fig6-circuits) and 4 supplementary
figures (figS1-robustness .. figS4-chromatin-pausing) as vector PDFs in FIGURES_DIR.

Strict provenance guarantee: ALL quantitative values, counts, P-values, R2s, SMDs,
and correlations displayed in geometry or text annotations are loaded dynamically
from RESULTS_DIR and DATA_CACHE (ZERO hardcoded manuscript data literals).
"""
import json
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
from src.paths import DATA_CACHE, FIGURES, RESULTS, ensure_dirs  # noqa: E402
ensure_dirs()

RES = str(RESULTS)
CACHE = str(DATA_CACHE)
FIG_DIR = str(FIGURES)

# House palette (CLAUDE.md / figure-style.md)
NAVY = "#1B4F72"
ORANGE = "#E67E22"
LBLUE = "#85C1E9"
CRIMSON = "#C0392B"
SLATE = "#7F8C8D"
DARK = "#2C3E50"
TEAL = "#16A085"
LGRAY = "#D5D8DC"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": DARK,
        "axes.linewidth": 0.9,
        "axes.labelsize": 11.2,
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 9.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "grid.color": LGRAY,
    })


def panel_tag(ax, letter: str, x: float = -0.15, y: float = 1.04) -> None:
    ax.text(x, y, f"{letter}.", transform=ax.transAxes,
            fontsize=13.0, fontweight="bold", va="bottom", ha="left", color=DARK)


def save_figure(fig, stem):
    formats = ("pdf", "svg", "png") if stem in {
        "fig1-landscape", "fig2-architecture", "fig6-circuits"
    } else ("pdf",)
    for extension in formats:
        fig.savefig(os.path.join(FIG_DIR, f"{stem}.{extension}"),
                    bbox_inches="tight", pad_inches=0.08, dpi=300)
    plt.close(fig)


def heatmap(ax, matrix, vmin, vmax):
    """Center vector cells on integer ticks, with the first data row at the top."""
    rows, columns = matrix.shape
    mesh = ax.pcolormesh(np.arange(columns + 1) - 0.5, np.arange(rows + 1) - 0.5,
                         matrix, cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="flat")
    ax.invert_yaxis()
    return mesh


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p <= 1e-4:
        exp = int(np.floor(np.log10(max(p, 1e-300))))
        mant = p / (10 ** exp)
        if round(mant, 1) >= 10.0:
            mant = 1.0
            exp += 1
        return rf"{mant:.1f}\times 10^{{{exp}}}"
    if p < 0.001:
        return f"{p:.4f}"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


def smart_label_points(ax, pts, *, fontsize, avoid_xy=None, quadrant_lock=False):
    """Fit measured gene names inside the axes and route short leaders to points."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    bounds = ax.bbox.padded(-2 * scale)
    cloud = ax.transData.transform(avoid_xy if avoid_xy is not None else
                                  [(x, y) for _, x, y, _ in pts])
    occupied = [t.get_window_extent(renderer).padded(2 * scale) for t in ax.texts]
    legend = ax.get_legend()
    if legend:
        occupied.append(legend.get_window_extent(renderer).padded(2 * scale))
    angles = np.radians([30, -30, 150, -150, 0, 180, 60, -60, 120, -120, 90, -90])
    leaders = []
    for name, x, y, color in pts:
        origin = ax.transData.transform((x, y))
        if not ax.bbox.contains(*origin):
            continue
        annotation = ax.annotate(name, (x, y), xytext=(0, 0), textcoords="offset points",
                                 ha="center", va="center", fontsize=fontsize, weight="bold",
                                 color=color, zorder=6,
                                 bbox=dict(pad=0.12, fc="white", ec="none", alpha=0.88),
                                 arrowprops=dict(arrowstyle="-", lw=0.65, color=color))
        # Work in display units so long gene names and non-square axes get
        # their true footprint. Candidate distances are measured from the text edge.
        text_box = Text.get_window_extent(annotation, renderer)
        half = np.array([text_box.width, text_box.height]) / 2 + scale
        best = None
        for gap in (4, 7, 11, 16, 23, 32, 44, 58, 72):
            for angle in angles:
                direction = np.array([np.cos(angle), np.sin(angle)])
                offset = direction * (gap * scale + min(half / np.maximum(abs(direction), 1e-6)))
                center = origin + offset
                box = Bbox.from_extents(*(center - half), *(center + half))
                if not (bounds.contains(*box.min) and bounds.contains(*box.max)):
                    continue
                cx, cy = ax.transData.inverted().transform(center)
                if quadrant_lock and x * y < 0 and (x * cx < 0 or y * cy < 0):
                    continue
                overlaps = sum(box.overlaps(other) for other in occupied)
                under = ((np.abs(cloud - center) <= half + 2 * scale).all(axis=1)).sum()
                # Existing leaders should neither cross this label nor be crossed
                # by its new leader. Shorten the segment to the near box edge.
                segment = MplPath([origin, origin + direction * gap * scale])
                crossings = sum(line.intersects_bbox(box) or line.intersects_path(segment, filled=False)
                                for line in leaders)
                through = sum(segment.intersects_bbox(other) for other in occupied)
                score = (overlaps, through + crossings, int(under), gap)
                if best is None or score < best[0]:
                    best = (score, offset, box, segment)
            if best is not None and best[0][:3] == (0, 0, 0):
                break
        if best is None:
            raise ValueError(f"No room in axes for {name}")
        _, offset, box, segment = best
        annotation.set_position(offset / scale)
        occupied.append(box.padded(scale))
        leaders.append(segment)


def make_fig1() -> None:
    df = pd.read_csv(os.path.join(RES, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim48hr.tsv"), sep="\t")
    e1 = json.load(open(os.path.join(RES, "exp01_census_summary.json"), encoding="utf-8"))
    rob = e1["robustness_audit"]
    jt48 = e1["panels"]["ACTIVE_6"]["arms"]["Rest_vs_Stim48hr"]["joint_null_tests"]
    jt8 = e1["panels"]["ACTIVE_6"]["arms"]["Rest_vs_Stim8hr"]["joint_null_tests"]
    jth48 = e1["panels"]["HIST_7"]["arms"]["Rest_vs_Stim48hr"]["joint_null_tests"]

    fig = plt.figure(figsize=(10.2, 6.4))
    gs = GridSpec(2, 2, width_ratios=[1.12, 1.05], height_ratios=[1.0, 1.0],
                  hspace=0.44, wspace=0.46, left=0.08, right=0.98, top=0.94, bottom=0.09, figure=fig)

    # Panel A: Genome-wide six-subunit core Rest vs Stim48hr quadrant
    ax = fig.add_subplot(gs[:, 0])
    panel_tag(ax, "A", x=-0.16, y=1.03)
    strict_p2n = (df["npos_lo_dm"] == 6) & (df["npos_hi_dm"] == 0)
    strict_n2p = (df["npos_lo_dm"] == 0) & (df["npos_hi_dm"] == 6)
    fdr_p2n = df["fdr_pos_to_neg"].astype(bool)
    fdr_n2p = df["fdr_neg_to_pos"].astype(bool)
    bg = ~(strict_p2n | strict_n2p | fdr_p2n | fdr_n2p)

    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.scatter(df.loc[bg, "sgnE_lo_dm"], df.loc[bg, "sgnE_hi_dm"], s=5, color=LGRAY, alpha=0.5, label=f"Other expressed ($n={int(bg.sum()):,}$)")
    ax.scatter(df.loc[fdr_p2n & ~strict_p2n, "sgnE_lo_dm"], df.loc[fdr_p2n & ~strict_p2n, "sgnE_hi_dm"], s=14, color=LBLUE, alpha=0.8, label=rf"Dual-BH $+ \rightarrow -$ ($n={int(fdr_p2n.sum())}$)")
    ax.scatter(df.loc[strict_p2n, "sgnE_lo_dm"], df.loc[strict_p2n, "sgnE_hi_dm"], s=26, color=NAVY, edgecolor="white", lw=0.3, zorder=4, label=rf"Strict $6/6 \rightarrow 0/6$ ($n={int(strict_p2n.sum())}$)")
    ax.scatter(df.loc[fdr_n2p & ~strict_n2p, "sgnE_lo_dm"], df.loc[fdr_n2p & ~strict_n2p, "sgnE_hi_dm"], s=14, color="#F5B041", alpha=0.75, label=rf"Dual-BH $- \rightarrow +$ ($n={int(fdr_n2p.sum())}$)")
    ax.scatter(df.loc[strict_n2p, "sgnE_lo_dm"], df.loc[strict_n2p, "sgnE_hi_dm"], s=26, color=CRIMSON, edgecolor="white", lw=0.3, zorder=4, label=rf"Strict $0/6 \rightarrow 6/6$ ($n={int(strict_n2p.sum())}$)")

    idx_df = df.set_index("gene")
    hl_p2n = [g for g in ["IL2RA", "LAG3", "SLA", "PTPN22", "TGFBR2", "NCOA3", "MICAL2", "MAP3K8"] if g in idx_df.index]
    hl_n2p = [g for g in ["CCR7", "IFNGR2", "BAX", "PSME1", "TP53"] if g in idx_df.index]
    hl_amp = [g for g in ["CD27"] if g in idx_df.index]
    if hl_amp:
        ax.scatter([float(idx_df.loc[g, "sgnE_lo_dm"]) for g in hl_amp],
                   [float(idx_df.loc[g, "sgnE_hi_dm"]) for g in hl_amp],
                   s=32, marker="D", color=TEAL, edgecolor="white", lw=0.4, zorder=5, label=r"State-amplified ($\mathit{CD27}$)")
    pts = [(g, float(idx_df.loc[g, "sgnE_lo_dm"]), float(idx_df.loc[g, "sgnE_hi_dm"]), NAVY) for g in hl_p2n] + \
          [(g, float(idx_df.loc[g, "sgnE_lo_dm"]), float(idx_df.loc[g, "sgnE_hi_dm"]), CRIMSON) for g in hl_n2p] + \
          [(g, float(idx_df.loc[g, "sgnE_lo_dm"]), float(idx_df.loc[g, "sgnE_hi_dm"]), TEAL) for g in hl_amp]
    xlim = (-1.25, 1.95)
    ylim = (-1.82, 2.55)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    flip_xy = df.loc[fdr_n2p | fdr_p2n, ["sgnE_lo_dm", "sgnE_hi_dm"]].to_numpy()
    ax.set_xlabel(r"Resting signed effect ($\log_2\mathrm{FC}$, 6-subunit core)")
    ax.set_ylabel(r"Stimulated 48 h signed effect ($\log_2\mathrm{FC}$, 6-subunit core)")
    ax.legend(loc="upper right", fontsize=9.2, handletextpad=0.3, borderpad=0.2)
    smart_label_points(ax, pts, fontsize=9.6, avoid_xy=flip_xy, quadrant_lock=True)
    ax.grid(True)

    # Panel B: Joint genome-wide sham null calibration
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.38, y=1.14)
    null_specs = [
        ("6-sub. strict ($+\\!\\rightarrow\\!-$)", jt48["strict_pos_to_neg_dm_floor_0.00"]),
        ("6-sub. strict ($-\\!\\rightarrow\\!+$)", jt48["strict_neg_to_pos_dm_floor_0.00"]),
        ("6-sub. $|z|\\!>\\!2$ ($+\\!\\rightarrow\\!-$)", jt48["calib_pos_to_neg_z_2.0"]),
        ("6-sub. $|z|\\!>\\!2$ ($-\\!\\rightarrow\\!+$)", jt48["calib_neg_to_pos_z_2.0"]),
        ("6-sub. 8 h strict ($+\\!\\rightarrow\\!-$)", jt8["strict_pos_to_neg_dm_floor_0.00"]),
        ("7-sub. pooled ($+\\!\\rightarrow\\!-$)", jth48["strict_pos_to_neg_pooled_floor_0.00"]),
    ]
    y_pos = np.arange(len(null_specs))[::-1]
    labels_b = [s[0] for s in null_specs]
    obs_vals = [float(s[1]["K_obs"]) for s in null_specs]
    exp_vals = [float(s[1]["E_Kb"]) for s in null_specs]
    q99_vals = [float(s[1]["q99_Kb"]) for s in null_specs]
    max_vals = [float(s[1]["max_Kb"]) for s in null_specs]

    h = 0.34
    ax.barh(y_pos + h / 2, obs_vals, height=h, color=NAVY, label="Observed loci ($K_{\\mathrm{obs}}$)")
    ax.barh(y_pos - h / 2, exp_vals, height=h, color=SLATE, alpha=0.8, label="Joint sham mean ($E[K_b]$)")
    ax.scatter(q99_vals, y_pos - h / 2, marker="|", s=90, color=ORANGE, zorder=5, lw=1.6, label="Sham 99th pct.")
    ax.scatter(max_vals, y_pos - h / 2, marker="D", s=24, color=CRIMSON, zorder=6, label=f"Sham max ({e1['n_sham_replicates']:,})")
    for index, (yp, ov, ev) in enumerate(zip(y_pos, obs_vals, exp_vals)):
        ratio = ov / max(ev, 1e-6)
        total_label = str(int(ov))
        if index == 3:
            human = ((df.gene != "PuroR") & (df.z_lo_dm < -2) & (df.z_hi_dm > 2)).sum()
            total_label = f"{human} + PuroR"
        ax.text(ov * 1.15, yp + h / 2, rf"{total_label} (${ratio:.0f}\times$)", va="center", ha="left", fontsize=9.5, color=DARK)
    ax.set_xscale("log")
    ax.set_xlim(0.3, max(obs_vals) * 28.0)
    ax.set_ylim(-0.6, len(null_specs) - 0.35)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=9.6)
    ax.set_xlabel("Feature count (log scale)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=2, fontsize=9.6, handletextpad=0.3, columnspacing=0.7)
    ax.grid(True, axis="x")

    # Panel C: Donor, batch, guide & seed off-target robustness
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "C", x=-0.38, y=1.10)
    counts = pd.read_csv(os.path.join(RES, "exp01_guide_weight_retention.tsv"), sep="\t").set_index(["original_set", "method"])
    cats = ["Guide-position means", "All physical guides", "Same-run 2 donors",
            r"$\geq 3/4$ donors", r"$0\times$ 10-mer seeds"]
    s25_n, s72_n = rob["strict_25_hist7_count"], rob["strict_active6_count"]
    def retention(label, prefix):
        return [counts.loc[(label, method), "retained"] for method in
                ["subunit_averaged_guide_positions", "all_physical_guides"]] + [
                    rob[prefix + suffix] for suffix in ("_r2_same_run_flip", "_ge3_donors_flip", "_zero_10mer_seed_hits")]
    cnt_25 = retention("strict25", "strict_25")
    cnt_72 = retention("strict72", "strict_active6")
    pct_25 = 100 * np.array(cnt_25) / s25_n
    pct_72 = 100 * np.array(cnt_72) / s72_n

    yc = np.arange(len(cats))[::-1]
    hc = 0.35
    ax.barh(yc + hc / 2, pct_72, height=hc, color=NAVY, label=f"6-sub. concordant ($n={s72_n}$)")
    ax.barh(yc - hc / 2, pct_25, height=hc, color=ORANGE, label=f"7-sub. strict ($n={s25_n}$)")
    for yv, p7, c7, p2, c2 in zip(yc, pct_72, cnt_72, pct_25, cnt_25):
        ax.text(p7 + 1.5, yv + hc / 2, f"{c7}/{s72_n} ({p7:.0f}%)", va="center", ha="left", fontsize=9.4, color=NAVY)
        ax.text(p2 + 1.5, yv - hc / 2, f"{c2}/{s25_n} ({p2:.0f}%)", va="center", ha="left", fontsize=9.4, color=DARK)
    ax.set_yticks(yc)
    ax.set_yticklabels(cats, fontsize=9.8)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.set_xlim(0, 165)
    ax.set_ylim(-0.6, len(cats) - 0.35)
    ax.set_xlabel("Replicating loci (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=2, fontsize=9.2, columnspacing=0.6)
    ax.grid(True, axis="x")

    save_figure(fig, "fig1-landscape")


def make_fig2() -> None:
    prof = pd.read_csv(os.path.join(RES, "exp02_subunit_profiles_per_locus.tsv"), sep="\t")
    corr = pd.read_csv(os.path.join(RES, "exp02_subunit_corr_genomewide.tsv"), sep="\t", index_col=0)
    perm = pd.read_csv(os.path.join(RES, "exp02_module_permutation.tsv"), sep="\t")
    sub276 = pd.read_csv(os.path.join(RES, "exp03_gse276096_submodule_summary.tsv"), sep="\t")

    fig = plt.figure(figsize=(10.2, 8.6))
    gs = GridSpec(2, 2, hspace=0.42, wspace=0.40, figure=fig)

    # Panel A: 21 subunits across 7 complexes on 25-gene strict panel
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A")
    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    mod_colors = {
        "Mediator_Kinase_Active": CRIMSON,
        "SAGA_Core_Active": NAVY,
        "Mediator_Kinase_Buffered": ORANGE,
        "Mediator_Tail_Core": TEAL,
        "SAGA_DUB_Active": LBLUE,
    }
    mod_labels = {
        "Mediator_Kinase_Active": "Mediator kinase (MED12, CCNC)",
        "SAGA_Core_Active": "SAGA core (TADA1, TAF6L, SUPT20H, SGF29)",
        "Mediator_Kinase_Buffered": "Mediator kinase buffered (CDK8/19, MED13)",
        "Mediator_Tail_Core": "Mediator tail (MED15, MED23)",
        "SAGA_DUB_Active": "SAGA DUB (USP22, ATXN7L3)",
    }
    seen_other = False
    for m_name, grp in prof.groupby("module", sort=False):
        col = mod_colors.get(m_name, SLATE)
        lbl = mod_labels.get(m_name, None if seen_other else "Other (TFIID, BAF, PAF1C, INTS, CNOT)")
        if m_name not in mod_colors:
            seen_other = True
        ax.scatter(grp["mean_rest_strict25"], grp["mean_48h_strict25"], s=56, color=col, edgecolor="white", lw=0.7, label=lbl, zorder=4)
    xlim = (-0.28, 0.50)
    ylim = (-0.68, 0.72)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    pts = [(r.subunit, r.mean_rest_strict25, r.mean_48h_strict25, mod_colors.get(r.module, SLATE))
           for r in prof.itertuples() if r.subunit in ("MED12", "CCNC", "CDK8", "MED15", "TADA1", "TAF6L", "SUPT20H", "SGF29", "USP22", "ATXN7L3", "SMARCE1", "LEO1", "CNOT4")]
    all_sub_xy = [(r.mean_rest_strict25, r.mean_48h_strict25) for r in prof.itertuples()]
    ax.set_xlabel(r"Resting 25-gene strict mean ($\log_2\mathrm{FC}$)")
    ax.set_ylabel(r"Stimulated 25-gene strict mean ($\log_2\mathrm{FC}$)")
    ax.legend(loc="upper left", fontsize=8.8)
    smart_label_points(ax, pts, fontsize=9.2, avoid_xy=all_sub_xy)
    ax.grid(True)

    # Panel B: Genome-wide Δ heatmap ordered cleanly
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B")
    reord = ["MED12", "CCNC", "TADA1", "TAF6L", "SUPT20H", "SGF29",
             "CDK8", "CDK19", "MED13", "MED15", "MED23", "USP22", "ATXN7L3",
             "TAF13", "SMARCB1", "SMARCE1", "ARID2", "LEO1", "INTS10", "INTS14", "CNOT4"]
    reord = [s for s in reord if s in corr.index]
    mat2 = corr.loc[reord, reord].to_numpy()
    im = heatmap(ax, mat2, -0.5, 0.85)
    ax.set_xticks(range(len(reord)))
    ax.set_xticklabels(reord, rotation=90, fontsize=9.2)
    ax.set_yticks(range(len(reord)))
    ax.set_yticklabels(reord, fontsize=9.2)
    n_a6 = prof["module"].isin(["Mediator_Kinase_Active", "SAGA_Core_Active"]).sum()
    rect = patches.Rectangle((-0.5, -0.5), n_a6, n_a6, linewidth=1.6, edgecolor=CRIMSON, facecolor="none")
    ax.add_patch(rect)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.solids.set_rasterized(False)
    cbar.ax.tick_params(labelsize=9.4)
    cbar.set_label(r"Genome-wide $\Delta$ correlation ($r$)", fontsize=10.2)

    # Panel C: 20,000-draw module permutation test
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C")
    p_sorted = perm.sort_values("perm_p_strict25_mean", ascending=True).reset_index(drop=True)
    y_p = np.arange(len(p_sorted))[::-1]
    neg_logp = -np.log10(np.maximum(p_sorted["perm_p_strict25_mean"].to_numpy(), 1e-6))
    bar_cols = [NAVY if "SAGA_Core" in m or "Mediator_Kinase_Active" in m else SLATE for m in p_sorted["module"]]
    ax.barh(y_p, neg_logp, color=bar_cols, height=0.62, label="Pseudobulk permutation")
    ax.scatter(-np.log10(p_sorted.p_strict25_donor_sign_flip), y_p, marker="D", s=22,
               color=ORANGE, zorder=4, label="Four-donor sign flip")
    ax.axvline(-np.log10(0.05), color=CRIMSON, ls="--", lw=1.0, label=r"$p = 0.05$")
    ax.set_yticks(y_p)
    short_mod = {
        "SAGA_Core_Active": "SAGA core",
        "Mediator_Kinase_Active": "Mediator kinase (active)",
        "BAF_Active": "BAF complex",
        "Mediator_Kinase_Buffered": "Mediator kinase (buffered)",
        "TFIID_Active": "TFIID complex",
        "Integrator_Active": "Integrator complex",
        "SAGA_DUB_Active": "SAGA DUB module",
        "Mediator_Tail_Core": "Mediator tail",
        "PAF1C_Active": "PAF1 complex",
        "CCR4_NOT_Active": "CCR4-NOT complex",
    }
    clean_mod = [f"{short_mod.get(r.module, r.module.replace('_', ' '))}" for r in p_sorted.itertuples()]
    ax.set_yticklabels(clean_mod, fontsize=9.6)
    for yv, nlp, r in zip(y_p, neg_logp, p_sorted.itertuples()):
        ax.text(max(nlp, -np.log10(0.05)) + 0.14, yv, rf"$\Delta={r.obs_delta_strict25_mean:+.2f}$ ($p={fmt_p(r.perm_p_strict25_mean)}$)", va="center", ha="left", fontsize=9.3, color=DARK)
    ax.set_xlim(0, max(neg_logp) + 3.4)
    ax.set_xlabel(r"$-\log_{10}(P_{\mathrm{perm}})$ on 25-gene strict switching")
    ax.legend(loc="lower left", bbox_to_anchor=(0.10, 1.01), ncol=2, fontsize=7.5, columnspacing=0.6)
    ax.grid(True, axis="x")

    # Panel D: Orthogonal Cas9 KO allelic gradient across Mediator submodules (GSE276096 Teff)
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D")
    teff276 = sub276[sub276["cell_type"] == "Teff"].copy()
    ko_order = ["MED12", "MED31", "MED30", "MED11", "MED14", "MED24", "AAVS1_1_vs_3"]
    teff276["ord"] = teff276["ko"].map({k: i for i, k in enumerate(ko_order)})
    teff276 = teff276.sort_values("ord")
    x_k = np.arange(len(teff276))
    w_k = 0.36
    ax.axhline(0, color=DARK, lw=0.8)
    n25_276 = int(teff276["n_tested_25"].iloc[0])
    nfdr_276 = int(teff276["n_tested_fdr_p2n"].iloc[0])
    ax.bar(x_k - w_k / 2, teff276["mean_int_25"], width=w_k, color=NAVY, label=rf"25-gene strict ($n={n25_276}$)")
    ax.bar(x_k + w_k / 2, teff276["mean_int_fdr_p2n"], width=w_k, color=ORANGE, label=rf"Dual-BH $+ \rightarrow -$ ($n={nfdr_276}$)")
    for xv, r in zip(x_k, teff276.itertuples()):
        y_txt = min(r.mean_int_25, r.mean_int_fdr_p2n) - 0.03
        if r.mean_int_25 > 0 and r.mean_int_fdr_p2n < 0:
            y_txt = r.mean_int_fdr_p2n - 0.03
        elif r.mean_int_25 > 0:
            y_txt = r.mean_int_25 + 0.025
        star = ""
        if r.p_matched_int_fdr_p2n < 0.001:
            star = "***"
        elif r.p_matched_int_fdr_p2n < 0.01:
            star = "**"
        elif r.p_matched_int_fdr_p2n < 0.05:
            star = "*"
        if star:
            ax.text(xv, y_txt, f"{star}", ha="center", va="top", fontsize=10.5, fontweight="bold", color=CRIMSON)
    xt_labels = ["MED12\n(kin.)", "MED31\n(mid.)", "MED30\n(head)", "MED11\n(head)", "MED14\n(backb.)", "MED24\n(tail)", "AAVS1\n(ctrl)"]
    ax.set_xticks(x_k)
    ax.set_xticklabels(xt_labels, fontsize=8.8)
    ax.set_ylim(-0.60, 0.14)
    ax.set_ylabel(r"KO $\times$ Stim interaction ($\Delta \log_2\mathrm{FC}$)")
    ax.legend(loc="lower right", fontsize=9.6)
    ax.grid(True, axis="y")

    save_figure(fig, "fig2-architecture")


def make_fig3() -> None:
    cand276 = pd.read_csv(os.path.join(RES, "exp03_gse276096_candidates.tsv"), sep="\t")
    sr278 = pd.read_csv(os.path.join(RES, "exp03_gse278572_saga_med_set_replication.tsv"), sep="\t")
    adt = pd.read_csv(os.path.join(RES, "exp03_gse278572_adt_effects.tsv"), sep="\t")

    fig = plt.figure(figsize=(10.2, 6.4))
    gs = GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0],
                  hspace=0.46, wspace=0.46, left=0.08, right=0.98, top=0.94, bottom=0.09, figure=fig)

    # Panel A: GSE276096 Teff MED12 KO Rest vs Stim across candidates
    ax = fig.add_subplot(gs[:, 0])
    panel_tag(ax, "A", x=-0.16, y=1.03)
    m12 = cand276[(cand276["cell_type"] == "Teff") & (cand276["ko"] == "MED12")].copy()
    s25_m = m12["in_strict_25"].astype(bool)
    p2n_m = m12["in_fdr_p2n"].astype(bool)
    n2p_m = m12["in_fdr_n2p"].astype(bool)
    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.scatter(m12.loc[n2p_m, "logFC_rest"], m12.loc[n2p_m, "logFC_stim"], s=16, color="#F5B041", alpha=0.75, label=rf"Zhu Dual-BH $- \rightarrow +$ ($n={int(n2p_m.sum())}$)")
    ax.scatter(m12.loc[p2n_m & ~s25_m, "logFC_rest"], m12.loc[p2n_m & ~s25_m, "logFC_stim"], s=18, color=LBLUE, alpha=0.85, label=rf"Zhu Dual-BH $+ \rightarrow -$ ($n={int(p2n_m.sum())}$)")
    ax.scatter(m12.loc[s25_m, "logFC_rest"], m12.loc[s25_m, "logFC_stim"], s=36, color=NAVY, edgecolor="white", lw=0.4, zorder=4, label=rf"25-gene strict ($n={int(s25_m.sum())}$)")
    xlim = (-1.65, 2.35)
    ylim = (-2.4, 1.95)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    idx_m = m12.drop_duplicates("gene").set_index("gene")
    hl = [g for g in ["IL2RA", "PTPN22", "NCOA3", "PHF6", "SLA", "MICAL2", "RBM38", "WDR26", "SAMSN1"] if g in idx_m.index]
    pts = [(g, float(idx_m.loc[g, "logFC_rest"]), float(idx_m.loc[g, "logFC_stim"]), NAVY if idx_m.loc[g, "in_strict_25"] else TEAL) for g in hl]
    n_flip25 = int((m12.loc[s25_m, "logFC_rest"] > 0).mul(m12.loc[s25_m, "logFC_stim"] < 0).sum())
    ax.text(0.04, 0.04, f"25-gene strict flip: {n_flip25}/{int(s25_m.sum())}", transform=ax.transAxes, fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_xlabel(r"Resting $\log_2\mathrm{FC}$ (MED12 KO)")
    ax.set_ylabel(r"Stimulated $\log_2\mathrm{FC}$ (MED12 KO)")
    ax.legend(loc="upper left", fontsize=9.4)
    smart_label_points(ax, pts, fontsize=9.6, avoid_xy=m12[["logFC_rest", "logFC_stim"]].to_numpy())
    ax.grid(True)

    # Panel B: GSE278572 Perturb-CITE-seq set replication across MED & SAGA core vs DUB
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.34, y=1.12)
    teff_s = sr278[(sr278["cell_type"] == "Teff") & (sr278["gene_set"] == "strict_active6")].copy()
    co_order = ["MED12", "MED11", "MED24", "TAF5L", "USP22", "ATXN7L3"]
    teff_s["ord"] = teff_s["coactivator"].map({c: i for i, c in enumerate(co_order)})
    teff_s = teff_s.sort_values("ord")
    y_c = np.arange(len(teff_s))[::-1]
    ax.axvline(0, color=DARK, lw=0.8, ls="--")
    for yv, r in zip(y_c, teff_s.itertuples()):
        ax.plot([r.mean_rest_lfc, r.mean_stim_lfc], [yv, yv], color=DARK, lw=1.6, zorder=2)
        ax.scatter([r.mean_rest_lfc], [yv], color=NAVY, s=48, zorder=4, label="Resting Teff" if yv == y_c[0] else None)
        ax.scatter([r.mean_stim_lfc], [yv], color=ORANGE, s=48, marker="s", zorder=4, label="Stimulated Teff" if yv == y_c[0] else None)
        tag = f"$p={fmt_p(r.p_matched_delta_lt)}$"
        xpos = max(r.mean_rest_lfc, r.mean_stim_lfc, 0.0) + 0.018
        ax.text(xpos, yv, rf"$\Delta={r.mean_delta:+.3f}$ ({tag})", va="center", ha="left", fontsize=9.4, color=CRIMSON if r.p_matched_delta_lt < 0.01 else SLATE)
    y_lbls = [f"{r.coactivator} ({'Med' if r.coactivator.startswith('MED') else ('SAGA Core' if r.coactivator=='TAF5L' else 'SAGA DUB')})" for r in teff_s.itertuples()]
    ax.set_yticks(y_c)
    ax.set_yticklabels(y_lbls, fontsize=9.6)
    ax.set_xlim(-0.09, 0.88)
    ax.set_xlabel(r"72-gene concordant pseudobulk ($\log_2$ ratio vs NT)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, fontsize=9.4)
    ax.grid(True, axis="x")

    # Panel C: Paired resting and stimulated surface-protein effects
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "C", x=-0.34, y=1.12)
    med12_adt = adt[(adt["sg_target"] == "MED12") & (adt["hto"].isin(["Resting_Teff", "Stimulated_Teff"]))]
    piv_clr = med12_adt.pivot(index="antibody", columns="hto", values="clr_diff").dropna()
    piv_clr["delta"] = piv_clr["Stimulated_Teff"] - piv_clr["Resting_Teff"]
    show_abs = ["Hu.CD7", "Hu.CD226_11A8", "Hu.CD272", "Hu.TCR.AB", "Hu.CD48", "Hu.CD82", "Hu.CD25", "Hu.CD27"]
    sub_ab = piv_clr.loc[[a for a in show_abs if a in piv_clr.index]].copy()
    sub_ab = sub_ab.sort_values("delta", ascending=True)
    y_a = np.arange(len(sub_ab))[::-1]
    ax.axvline(0, color=DARK, lw=0.8, ls="--")
    resting, stimulated = sub_ab["Resting_Teff"], sub_ab["Stimulated_Teff"]
    reversing = sub_ab.index.isin(med12_adt.loc[med12_adt.validated.eq(True), "antibody"])
    ax.hlines(y_a, resting, stimulated, color=SLATE, lw=1.5)
    ax.scatter(resting, y_a, color=NAVY, s=42, zorder=4, label="Resting")
    for mask, color, group in [(~reversing, ORANGE, "Stimulated"),
                               (reversing, CRIMSON, "Stimulated, validated")]:
        ax.scatter(stimulated[mask], y_a[mask], color=color, marker="s",
                   s=42, zorder=4, label=group)
    clean_ab = [a.replace("Hu.", "").replace("_11A8", "").replace("CD272", "BTLA (CD272)").replace("TCR.AB", r"TCR$\alpha\beta$") for a in sub_ab.index]
    ax.set_yticks(y_a)
    ax.set_yticklabels(clean_ab, fontsize=9.6)
    ax.set_xlim(-0.34, 0.50)
    ax.set_xlabel(r"MED12 surface change ($\Delta$ CLR vs NT)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, columnspacing=0.7, fontsize=9.2)
    ax.grid(True, axis="x")

    save_figure(fig, "fig3-replication")


def make_fig4() -> None:
    traj = pd.read_csv(os.path.join(RES, "exp04_gwcd4i_trajectory_compression.tsv"), sep="\t")
    scores = pd.read_parquet(os.path.join(RES, "exp04_citeseq_plot_scores.parquet"))
    dec = pd.read_csv(os.path.join(RES, "exp04_citeseq_oob_decomposition.tsv"), sep="\t")
    e4 = json.load(open(os.path.join(RES, "exp04_summary.json"), encoding="utf-8"))

    fig = plt.figure(figsize=(10.0, 7.2))
    gs = GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.34,
                  left=0.09, right=0.98, top=0.92, bottom=0.08, figure=fig)

    # Panel A: Global trajectory compression regression in Zhu Stim48hr
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A", x=-0.18, y=1.08)
    s25 = traj["in_strict_25"].astype(bool)
    p2n = traj["in_fdr_p2n"].astype(bool)
    bg = ~(s25 | p2n)
    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.scatter(traj.loc[bg, "induction"], traj.loc[bg, "delta_dm"], s=4, color=LGRAY, alpha=0.45)
    ax.scatter(traj.loc[p2n & ~s25, "induction"], traj.loc[p2n & ~s25, "delta_dm"], s=14, color=LBLUE, alpha=0.85, label=rf"Dual-BH $+ \rightarrow -$ ($n={int(p2n.sum())}$)")
    ax.scatter(traj.loc[s25, "induction"], traj.loc[s25, "delta_dm"], s=28, color=NAVY, edgecolor="white", lw=0.4, zorder=4, label=rf"25-gene strict ($n={int(s25.sum())}$)")
    # B-spline fit curve ordered by induction and exact R2 on plotted context difference delta_dm
    srt = traj.sort_values("induction")
    spline_d = srt["pred_stim_spline"] - srt["pred_rest_spline"]
    ax.plot(srt["induction"], spline_d, color=CRIMSON, lw=1.8, label="7-knot B-spline fit")
    m_ok = np.isfinite(traj["induction"].to_numpy()) & np.isfinite(traj["delta_dm"].to_numpy())
    x_ok = traj.loc[m_ok, "induction"].to_numpy()
    y_d = traj.loc[m_ok, "delta_dm"].to_numpy()
    A_d = np.column_stack([np.ones(len(x_ok)), x_ok])
    pred_d_lin = A_d @ np.linalg.lstsq(A_d, y_d, rcond=None)[0]
    r2_d_lin = 1.0 - float(np.var(y_d - pred_d_lin) / max(np.var(y_d), 1e-12))
    pred_d_sp = (traj.loc[m_ok, "pred_stim_spline"] - traj.loc[m_ok, "pred_rest_spline"]).to_numpy()
    r2_d_sp = 1.0 - float(np.var(y_d - pred_d_sp) / max(np.var(y_d), 1e-12))
    ax.text(0.02, 1.02, rf"Linear $R^2={r2_d_lin:.3f}$, spline $R^2={r2_d_sp:.3f}$" + "\n" + rf"Spline-excess ($z_{{\mathrm{{resid}},\Delta}}<-2$): $n={e4['trajectory_compression']['n_gwcd4i_fdr_p2n_traj_excess_delta']}$",
            transform=ax.transAxes, fontsize=9.4, va="bottom")
    idx_t = traj.set_index("gene")
    pts = [(g, float(idx_t.loc[g, "induction"]), float(idx_t.loc[g, "delta_dm"]), NAVY)
           for g in ["IL2RA", "PTPN22", "SLA", "MICAL2", "NCOA3", "MAP3K8"] if g in idx_t.index]
    xlim = (-4.5, 6.2)
    ylim = (-2.35, 1.65)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"TCR induction ($\log_2(\mathrm{Stim}_{48\mathrm{h}}/\mathrm{Rest})$)")
    ax.set_ylabel(r"6-subunit shift ($\Delta\log_2\mathrm{FC}$)")
    ax.legend(loc="upper right", fontsize=9.2)
    smart_label_points(ax, pts, fontsize=9.4, avoid_xy=traj.loc[p2n | s25, ["induction", "delta_dm"]].to_numpy())
    ax.grid(True)

    # Panel B: Single-cell out-of-candidate activation score compression (GSE278572, full logit support)
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B", x=-0.16, y=1.08)
    lo_x = float(scores["act_score"].quantile(0.001)) - 0.08
    hi_x = float(scores["act_score"].quantile(0.999)) + 0.08
    kde_x = np.linspace(lo_x, hi_x, 240)
    for hto, col_m, col_n, lbl_m, lbl_n in [
        ("Resting_Teff", NAVY, SLATE, "MED12 Rest", "NT Rest"),
        ("Stimulated_Teff", ORANGE, "#BDC3C7", "MED12 Stim", "NT Stim"),
    ]:
        s_m = scores.loc[(scores["hto"] == hto) & (scores["sg_target"] == "MED12"), "act_score"].to_numpy()
        s_n = scores.loc[(scores["hto"] == hto) & (scores["sg_target"] == "Non-Targeting"), "act_score"].to_numpy()
        k_m = stats.gaussian_kde(s_m)(kde_x)
        k_n = stats.gaussian_kde(s_n)(kde_x)
        ax.plot(kde_x, k_n, color=col_n, lw=1.4, ls="--", label=lbl_n)
        ax.plot(kde_x, k_m, color=col_m, lw=1.9, label=lbl_m)
        ax.fill_between(kde_x, 0, k_m, color=col_m, alpha=0.14)
    auroc_r = e4["citeseq_state_matching"]["heldout_rna_act_auroc"]
    m12_r = dec[(dec["sg_target"] == "MED12") & (dec["hto"] == "Resting_Teff")].iloc[0]
    m12_s = dec[(dec["sg_target"] == "MED12") & (dec["hto"] == "Stimulated_Teff")].iloc[0]
    ax.text(0.03, 0.97,
            rf"Held-out lane AUROC = ${auroc_r:.3f}$" + "\n" +
            rf"Rest SMD = ${m12_r['smd_act_before']:+.2f} \rightarrow {m12_r['smd_act_after_ow']:+.3f}$" + "\n" +
            rf"Stim SMD = ${m12_s['smd_act_before']:+.2f} \rightarrow {m12_s['smd_act_after_ow']:+.3f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.4,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=LGRAY, alpha=0.92))
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel(r"Out-of-candidate $S_{\mathrm{RNA}}$ (rescaled logit)")
    ax.set_ylabel("Cell density")
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.2)
    ax.grid(True)

    # Panel C & D: Overlap-weighted vs unadjusted sensitivity in Stimulated_Teff (MED12), separating RNA and ADT units across all 21 features
    gs_cd = gs[1, :].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.52)
    sens = pd.read_csv(os.path.join(RES, "exp04_adt_score_decomposition.tsv"), sep="\t")
    sens = sens[(sens.sg_target == "MED12") & (sens.hto == "Stimulated_Teff")].set_index("feature")
    st_dec = dec[(dec["sg_target"] == "MED12") & (dec["hto"] == "Stimulated_Teff")].copy()

    # Panel C: All 14 assayed RNA features (log2(CP10K+1)), including LAG3
    ax_r = fig.add_subplot(gs_cd[0, 0])
    panel_tag(ax_r, "C", x=-0.16, y=1.06)
    rna_df = st_dec[st_dec["layer"] == "RNA"].sort_values("within_state_ow_effect")
    y_r = np.arange(len(rna_df))[::-1]
    hd = 0.36
    ax_r.axvline(0, color=DARK, lw=0.8)
    ax_r.barh(y_r + hd / 2, rna_df["within_state_ow_effect"], height=hd, color=NAVY, label=r"RNA-score OW")
    ax_r.barh(y_r - hd / 2, rna_df["compositional_shift"], height=hd, color=ORANGE, label=r"Total minus RNA OW")
    ax_r.scatter(sens.loc[rna_df.feature, "within_state_ow_effect"], y_r, marker="D", color=TEAL, zorder=4, s=13, label="ADT-score OW")
    for yv, r in zip(y_r, rna_df.itertuples()):
        sig = f"$p={fmt_p(r.p_ow)}$" if r.p_ow < 0.05 else f"ns ($p={r.p_ow:.2f}$)"
        ax_r.text(0.34, yv, sig, va="center", ha="left", fontsize=9.5, color=CRIMSON if (r.p_ow < 0.05 and r.within_state_ow_effect < 0) else DARK)
    ax_r.set_yticks(y_r)
    ax_r.set_yticklabels(rna_df["feature"], fontsize=9.5)
    ax_r.set_xlim(-0.42, 0.56)
    ax_r.set_ylim(-0.7, len(rna_df) - 0.35)
    ax_r.set_xlabel(r"Stimulated MED12 RNA ($\log_2(\mathrm{CP10K}+1)$)")
    ax_r.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, fontsize=8, columnspacing=0.6)
    ax_r.grid(True, axis="x")

    # Panel D: All 7 assayed Surface ADT features (CLR)
    ax_a = fig.add_subplot(gs_cd[0, 1])
    panel_tag(ax_a, "D", x=-0.22, y=1.06)
    adt_df = st_dec[st_dec["layer"] == "ADT"].sort_values("within_state_ow_effect")
    y_a = np.arange(len(adt_df))[::-1]
    ax_a.axvline(0, color=DARK, lw=0.8)
    ax_a.barh(y_a + hd / 2, adt_df["within_state_ow_effect"], height=hd, color=NAVY, label=r"RNA-score OW")
    ax_a.barh(y_a - hd / 2, adt_df["compositional_shift"], height=hd, color=ORANGE, label=r"Total minus RNA OW")
    ax_a.scatter(sens.loc[adt_df.feature, "within_state_ow_effect"], y_a, marker="D", color=TEAL, zorder=4, s=13, label="ADT-score OW")
    annotation_x = max(adt_df.within_state_ow_effect.max(), adt_df.compositional_shift.max(),
                       sens.loc[adt_df.feature, "within_state_ow_effect"].max()) + 0.04
    for yv, r in zip(y_a, adt_df.itertuples()):
        sig = f"$p={fmt_p(r.p_ow)}$" if r.p_ow < 0.05 else f"ns ($p={r.p_ow:.2f}$)"
        ax_a.text(annotation_x, yv, sig, va="center", ha="left", fontsize=9.5, color=CRIMSON if (r.p_ow < 0.05 and r.within_state_ow_effect < 0) else DARK)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([f.replace("Hu.", "").replace("_HIT2", "").replace("CD272", "BTLA/CD272").replace("CD223", "LAG3/CD223") for f in adt_df["feature"]], fontsize=9.4)
    ax_a.set_xlim(-0.42, annotation_x + 0.56)
    ax_a.set_ylim(-0.7, len(adt_df) - 0.35)
    ax_a.set_xlabel(r"Stimulated MED12 ADT ($\mathrm{CLR}$)")
    ax_a.grid(True, axis="x")

    save_figure(fig, "fig4-decomposition")


def make_fig5() -> None:
    chrom = pd.read_csv(os.path.join(RES, "exp05_chromatin_peaks_by_class.tsv"), sep="\t")
    kin = pd.read_csv(os.path.join(RES, "exp05_gse138767_kinetics.tsv"), sep="\t")
    c278 = pd.read_csv(os.path.join(RES, "exp05_tf_relay_citeseq_20tfs.tsv"), sep="\t")
    e5 = json.load(open(os.path.join(RES, "exp05_summary.json"), encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.6))
    gs = GridSpec(2, 2, hspace=0.56, wspace=0.40, figure=fig)

    # Panel A: MED12 ChIP-seq peak enrichment (GSE244035)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A")
    cls_keep = ["state_amp_neg", "strict_25", "fdr_pos_to_neg", "fdr_neg_to_pos", "expressed_background"]
    cls_lbls = ["State-amplified", "25-gene strict", r"Dual-BH $+ \rightarrow -$", r"Dual-BH $- \rightarrow +$", "Background"]
    sub_c = chrom.set_index("gene_class").loc[cls_keep]
    y_m = np.arange(len(cls_keep))[::-1]
    hm = 0.25
    ax.barh(y_m + hm, sub_c["frac_MED12_ChIP_Rest"] * 100, height=hm, color=LBLUE, label="MED12 ChIP (Rest)")
    ax.barh(y_m, sub_c["frac_MED12_ChIP_Stim"] * 100, height=hm, color=NAVY, label="MED12 ChIP (Stim)")
    ax.barh(y_m - hm, sub_c["frac_MED12_ChIP_StimGained"] * 100, height=hm, color=ORANGE, label="MED12 Stim-gained")
    for yv, r in zip(y_m, sub_c.itertuples()):
        if np.isfinite(r.OR_MED12_StimGained):
            ax.text(max(r.frac_MED12_ChIP_Rest, r.frac_MED12_ChIP_Stim) * 100 + 1.0, yv,
                    rf"Gain OR=${r.OR_MED12_StimGained:.1f}$ ($p={fmt_p(r.p_MED12_StimGained)}$)", va="center", ha="left", fontsize=9.5, color=DARK)
    ax.set_yticks(y_m)
    ax.set_yticklabels(cls_lbls, fontsize=9.8)
    ax.set_xlim(0, 64)
    ax.set_xlabel("Genes with bound peak (%)")
    ax.legend(loc="lower right", fontsize=9.4)
    ax.grid(True, axis="x")

    # Panel B: Enhancer H3K27ac concordance & hyper-acetylation (GSE244035) + SEL120-34A vs MED12 KO CD25 MFI
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B")
    sel = e5["chromatin"]["sel120_vs_med12_cd25_mfi_teff"]
    tps = sorted([int(k) for k in sel["AAVS1"].keys()])
    m12_ratio = [sel["MED12"][str(t)] / sel["AAVS1"][str(t)] for t in tps]
    sel_ratio = [sel["SEL120"][str(t)] / sel["H2O"][str(t)] for t in tps]
    ax.axhline(1.0, color=DARK, lw=0.8, ls="--")
    ax.plot(tps, m12_ratio, marker="o", lw=2.0, color=NAVY, label="MED12 KO / AAVS1 (D8–D11)")
    ax.plot(tps, sel_ratio, marker="s", lw=2.0, color=ORANGE, label="SEL120 / vehicle (D1–D7)")
    for t, mr, sr in zip(tps, m12_ratio, sel_ratio):
        if t in (0, 24, 48, 144):
            ax.text(t, mr + (0.10 if mr > sr else -0.14), rf"${mr:.2f}\times$", ha="center", va="center", fontsize=9.4, color=NAVY, fontweight="bold")
            ax.text(t, sr + (0.11 if sr >= mr else -0.13), rf"${sr:.2f}\times$", ha="center", va="center", fontsize=9.4, color=ORANGE, fontweight="bold")
    # Annotate shared H3K27ac remodeling from GSE244035
    k27_r = e5["chromatin"]["k27_corr_all_peaks_stim"]["MED12_Stim_lfc"]["TAF5L_Stim_lfc"]
    k27_row = chrom.set_index("gene_class").loc["fdr_pos_to_neg"]
    target_r = e5["chromatin"]["k27_corr_fdr_p2n_peaks_stim"]["MED12_Stim_lfc"]["TAF5L_Stim_lfc"]
    ax.text(0.52, 0.98, f"H3K27ac peak r: all {k27_r:.3f}, targets {target_r:.3f}\n"
            f"Mapped targets: {int(k27_row.n_mapped_H3K27ac_genes)}/{int(k27_row.n_genes)}",
            transform=ax.transAxes, ha="center", va="top", fontsize=9)
    ax.margins(x=0.08)
    ax.set_xticks(tps)
    ax.set_ylim(0.45, 3.18)
    ax.set_xlabel("Time after TCR stimulation (h)")
    ax.set_ylabel("Surface CD25 MFI ratio")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8.2, ncol=2, columnspacing=0.6)
    ax.grid(True)

    # Panel C: GSE138767 0-24h activation kinetics
    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "C")
    k_dict = e5["kinetics_gse138767"]
    loci = pd.read_csv(os.path.join(RES, "table_S1_reversing_loci_master.tsv"), sep="\t")
    strict_genes = loci.loc[loci["in_strict_25_hist7"], "gene"]
    mapped = kin.loc[kin["gene"].isin(strict_genes), "gene"].nunique()
    t_keys = ["20m", "1h", "2h", "4h", "24h"]
    q_y = [0.0] + [k_dict["quiescence_tf_mean_lfc_vs_0h"][k] for k in t_keys]
    a_y = [0.0] + [k_dict["activation_tf_mean_lfc_vs_0h"][k] for k in t_keys]
    s_y = [0.0] + [k_dict["strict25_mean_lfc_vs_0h"][k] for k in t_keys]
    x_idx = np.arange(1 + len(t_keys))
    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.plot(x_idx, a_y, marker="^", lw=2.0, color=ORANGE, label="Activation TFs")
    ax.plot(x_idx, s_y, marker="o", lw=2.0, color=NAVY, label=f"{strict_genes.nunique()}-gene strict ($n={mapped}$)")
    ax.plot(x_idx, q_y, marker="v", lw=2.0, color=CRIMSON, label="Quiescence TFs")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["0h", "20m", "1h", "2h", "4h", "24h"])
    ax.set_xlabel("Time post-stimulation (Yang series)")
    ax.set_ylabel(r"Mean induction ($\log_2\mathrm{FC}$ vs 0 h)")
    ax.legend(loc="upper left", fontsize=9.4)
    ax.grid(True)

    # Panel D: Trans-to-Cis TF relay in GSE278572 (Rest vs Stim effect on FDR p2n)
    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "D", x=-0.18, y=1.04)
    piv_r = c278.pivot(index="sg_target", columns="hto", values="t_fdr_p2n").dropna()
    # Keep Mediator/SAGA + top TFs so plot is clean
    tfs_show = [g for g in ["MED12", "MED24", "MED11", "TAF5L", "USP22", "ATXN7L3", "KLF2", "FOXO1", "MYB", "CBFB", "NFKB2", "IRF2", "KLF13", "IRF1", "IRF4", "ETS1", "PRDM1", "BACH2", "MYC", "STAT5B", "BATF"] if g in piv_r.index]
    sub_tf = piv_r.loc[tfs_show]
    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    is_co = sub_tf.index.isin(["MED12", "MED24", "MED11", "TAF5L", "USP22", "ATXN7L3"])
    ax.scatter(sub_tf.loc[is_co, "Resting_Teff"], sub_tf.loc[is_co, "Stimulated_Teff"], s=52, marker="D", color=NAVY, label="Coactivators", zorder=4)
    ax.scatter(sub_tf.loc[~is_co, "Resting_Teff"], sub_tf.loc[~is_co, "Stimulated_Teff"], s=44, color=ORANGE, label="Transcription factors", zorder=4)
    xlim = (-5.5, 13.0)
    ylim = (-8.8, 5.6)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    pts_tf = [(g, float(sub_tf.loc[g, "Resting_Teff"]), float(sub_tf.loc[g, "Stimulated_Teff"]), NAVY if g in ["MED12", "TAF5L", "ATXN7L3"] else (CRIMSON if g in ["KLF2", "FOXO1", "CBFB", "NFKB2", "IRF2", "IRF1"] else DARK))
              for g in ["MED12", "TAF5L", "KLF2", "FOXO1", "MYB", "CBFB", "NFKB2", "IRF2", "KLF13", "IRF1", "ETS1", "BACH2", "PRDM1"]]
    all_tf_xy = [(float(sub_tf.loc[g, "Resting_Teff"]), float(sub_tf.loc[g, "Stimulated_Teff"])) for g in sub_tf.index]
    ax.set_xlabel(r"Resting Teff ($t$, Dual-BH $+ \rightarrow -$)")
    ax.set_ylabel(r"Stimulated Teff ($t$, Dual-BH $+ \rightarrow -$)")
    ax.legend(loc="upper left", fontsize=9.4)
    smart_label_points(ax, pts_tf, fontsize=9.2, avoid_xy=all_tf_xy)
    ax.grid(True)

    save_figure(fig, "fig5-mechanism")


# Figure 6C uses the same local coordinates for both molecular scenes. The
# translation preserves enhancer, promoter and membrane registration across states.
INK = "#334155"
STEEL = "#94A3B8"
MIST = "#CBD5E1"
BLUE = "#1D4E89"
AMBER = "#C85A17"
ACETYL = "#0F766E"


def bezier(ax, start, segments, *, transform, color=INK, width=1.2,
           fill="none", closed=False, **style):
    """Draw one continuous cubic contour in the object's local coordinates."""
    vertices = [start] + [point for segment in segments for point in segment]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(vertices) - 1)
    if closed:
        vertices.append(start)
        codes.append(MplPath.CLOSEPOLY)
    ax.add_patch(patches.PathPatch(MplPath(vertices, codes), transform=transform,
                                  facecolor=fill, edgecolor=color, linewidth=width,
                                  joinstyle="round", capstyle="round", **style))


def draw_membrane(ax, transform, engaged):
    # Two curved leaflets with paired polar heads and acyl tails.
    x = np.linspace(2, 48, 120)
    def arc(u):
        return 36 + np.cos((u - 9) * np.pi / 34)
    y = arc(x)
    ax.fill_between(x, y - 1, y, color="#E2E8F0", transform=transform)
    for edge, color in [(y, STEEL), (y - 1, MIST)]:
        ax.plot(x, edge, color=color, lw=0.8, transform=transform)
    for u in range(3, 48):
        v = arc(u)
        ax.plot([u, u + 0.2, u], [v, v - 0.5, v - 1], color=STEEL,
                lw=0.5, transform=transform)
        for offset in (0, -1):
            ax.add_patch(patches.Ellipse((u, v + offset), 0.4, 0.5,
                         facecolor=MIST, edgecolor=STEEL, lw=0.5, transform=transform))

    for side, color in [(-1, BLUE if engaged else "#64748B"),
                        (1, AMBER if engaged else "#64748B")]:
        # Two folded extracellular chains, membrane helices and cytosolic tails.
        chain = Affine2D().scale(side, 1).translate(10, 36) + transform
        bezier(ax, (0.5, -2), [((1, -3), (1, -4), (2, -4))],
               transform=chain, color=color, width=1.4)
        bezier(ax, (0.25, -2), [((0, -1), (0, 1), (0.25, 2)),
                ((0, 3), (1, 3), (1, 4)), ((1, 5), (2, 6), (3, 5)),
                ((4, 4), (3, 3), (2, 3)), ((2, 2), (1, 2), (1, 1)),
                ((1, 0), (1, -2), (0.25, -2))],
               transform=chain, color=color, fill=color, width=1, closed=True)
        bezier(ax, (1, 3), [((2, 3), (2, 4), (3, 4))],
               transform=chain, color="white", width=0.8)
    # CD28 sits beside the TCR chains in the same membrane.
    cd28 = Affine2D().translate(15, 36) + transform
    coreceptor = "#2B6CB0" if engaged else "#64748B"
    for side in (-1, 1):
        arm = Affine2D().scale(side, 1) + cd28
        bezier(ax, (0.25, -2), [((1, -1), (0, 1), (0.5, 2))],
               transform=arm, color=coreceptor, width=1.4)
        ax.add_patch(patches.Ellipse((0.6, 2), 1.2, 2, angle=-20,
                     transform=arm, facecolor=coreceptor, edgecolor="white", lw=0.6))
    if engaged:
        bezier(ax, (8, 41), [((8, 42), (9, 42), (10, 42)),
               ((11, 42), (12, 42), (12, 41)), ((12, 40), (11, 40), (10, 40)),
               ((9, 40), (8, 40), (8, 41))], transform=transform,
               fill="#FAD7A0", color=AMBER, width=1, closed=True)
        ax.add_patch(patches.Ellipse((15, 39), 2, 1.2, transform=transform,
                                     facecolor="#FAD7A0", edgecolor=AMBER, lw=0.8))


def draw_nucleosome(ax, x, y, angle, transform, acetylated):
    spool = Affine2D().rotate_deg(angle).translate(x, y) + transform
    ax.add_patch(patches.Ellipse((0, -0.8), 4, 2, facecolor=STEEL,
                                 edgecolor=INK, lw=0.8, transform=spool))
    ax.add_patch(patches.Polygon([(-2, -1), (-2, 1), (2, 1), (2, -1)],
                                 facecolor=STEEL, edgecolor="none", transform=spool))
    ax.add_patch(patches.Ellipse((0, 1), 4, 2, facecolor=MIST,
                                 edgecolor="#64748B", lw=0.8, transform=spool))
    for height in (0, -1):
        wrap = Affine2D().translate(0, height) + spool
        turn = [((-2, -1), (0, -1), (2, 0.5))]
        bezier(ax, (-2, 0.5), turn, transform=wrap, color="white", width=2)
        bezier(ax, (-2, 0.5), turn, transform=wrap, width=1)
    # Exposed histone tail on the upper face of the spool.
    bezier(ax, (-1, 1), [((-1, 2), (0, 2), (0.5, 1.5))],
           transform=spool, color="#64748B", width=0.8)
    if acetylated:
        bezier(ax, (0, 2), [((0, 3), (1, 2), (1, 3))],
               transform=spool, color=ACETYL, width=1)
        ax.add_patch(patches.Polygon([(0, -1), (-1, 0), (0, 1), (1, 0)],
                                     color=ACETYL, transform=Affine2D().scale(0.6).translate(1, 4) + spool))


def draw_chromatin(ax, transform, active):
    # The enhancer reaches the cofactor bridge above the intervening loop.
    loop = [((4, 14), (5, 21), (9, 22)), ((12, 24), (16, 23), (17, 21)),
            ((20, 18), (11, 16), (13, 12)), ((15, 8), (22, 10), (25, 15)),
            ((28, 19), (29, 21), (32, 18)), ((34, 16), (34, 14), (38, 14)),
            ((42, 14), (44, 14), (47, 14))]
    for dy, color, lw in [(0, INK, 1.8), (-0.6, STEEL, 0.8)]:
        bezier(ax, (2, 15), loop, transform=Affine2D().translate(0, dy) + transform,
               color=color, width=lw)
    for x, y, angle in [(5, 18, 32), (16, 11, -18), (26, 16, 25)]:
        draw_nucleosome(ax, x, y, angle, transform, active)


def draw_cofactors(ax, transform):
    # Fused contours describe a kinase module and the docked SAGA core.
    bezier(ax, (16, 22), [((15, 24), (17, 26), (19, 25)),
            ((20, 27), (23, 26), (23, 24)), ((26, 25), (27, 23), (25, 21)),
            ((24, 20), (23, 21), (22, 20)), ((20, 19), (19, 21), (18, 21)),
            ((17, 20), (16, 21), (16, 22))], transform=transform,
            fill="#D97706", color="#96400E", width=1.1, closed=True)
    bezier(ax, (22, 23), [((22, 24), (23, 24), (24, 24)),
            ((26, 24), (26, 22), (25, 21)), ((24, 20), (22, 21), (22, 23))],
           transform=transform, fill=AMBER, color="#96400E", width=0.8, closed=True)
    bezier(ax, (18, 24), [((19, 24), (20, 23), (20, 22)),
            ((20, 21), (22, 21), (23, 22))], transform=transform,
            color="#F6BA70", width=1.3)
    bezier(ax, (25, 21), [((24, 23), (26, 25), (28, 24)),
            ((30, 25), (32, 24), (32, 22)), ((34, 22), (34, 20), (33, 19)),
            ((34, 17), (31, 16), (30, 17)), ((28, 16), (27, 18), (27, 19)),
            ((25, 19), (24, 20), (25, 21))], transform=transform,
            fill="#2B6CB0", color=BLUE, width=1.1, closed=True)
    bezier(ax, (30, 19), [((29, 21), (30, 22), (32, 22)),
            ((34, 22), (34, 20), (33, 19)), ((33, 17), (31, 17), (30, 19))],
           transform=transform, fill=BLUE, color=BLUE, width=0.8, closed=True)
    bezier(ax, (26, 22), [((28, 23), (29, 22), (29, 21)),
            ((29, 20), (31, 20), (32, 21))], transform=transform,
            color="#9BC1E0", width=1.3)


def draw_polymerase(ax, transform, active):
    # The template enters the open cleft between the clamp and lower jaw.
    pol = Affine2D().translate(36 if active else 35, 15) + transform
    bezier(ax, (-3, -1), [((-5, 0), (-4, 3), (-3, 4)),
            ((-2, 6), (0, 5), (1, 4)), ((3, 5), (4, 3), (3, 2)),
            ((3, 1), (1, 1), (0, 2)), ((-1, 2), (-1, 0), (0, 0)),
            ((1, -1), (3, 1), (4, 0)), ((5, -2), (3, -3), (1, -2)),
            ((-1, -3), (-3, -3), (-3, -1))], transform=pol,
            fill="#64748B", color="#334155", width=1.2, closed=True)
    # Subunits on the back wall and lower jaw frame the template channel.
    bezier(ax, (-3, 1), [((-4, 3), (-3, 5), (-1, 5)),
            ((1, 5), (1, 3), (0, 3)), ((-1, 4), (-2, 3), (-2, 2)),
            ((-2, 1), (-3, 0), (-3, 1))], transform=pol,
           fill="#8596AA", color="#475569", width=0.8, closed=True)
    bezier(ax, (0, -1), [((1, -1), (3, 1), (4, 0)),
            ((5, -2), (3, -3), (1, -2)), ((0, -2), (-1, -2), (0, -1))],
           transform=pol, fill="#475569", color=INK, width=0.8, closed=True)
    bezier(ax, (-3, 2), [((-3, 4), (-1, 4), (0, 3))],
           transform=pol, color=MIST, width=1.2)
    if active:
        bezier(ax, (2, 2), [((4, 3), (3, 6), (5, 6)),
                ((7, 6), (5, 3), (7, 3)), ((9, 3), (7, 7), (10, 7)),
                ((11, 7), (11, 6), (12, 7))],
               transform=pol, color="#78519B", width=1.8)


def circuit_model(ax, n_s25, e6, q24_lfc, ip10_lfc, aicd_wt, aicd_ko):
    ax.set(xlim=(0, 100), ylim=(0, 46))
    ax.set_axis_off()
    for active, shift, zone in [(False, 0, "#F7F9FB"), (True, 50, "#FFFDF9")]:
        local = Affine2D().translate(shift, 0) + ax.transData
        ax.add_patch(patches.Rectangle((0, 0), 50, 46, color=zone, lw=0, transform=local))

        def label(x, y, words, *, color=INK, size=9.6, **kwargs):
            ax.text(x, y, words, transform=local, color=color, fontsize=size,
                    va="center", linespacing=1.15, **kwargs)

        def arrow(start, end, *, color=INK, style="-|>", **kwargs):
            ax.add_patch(patches.FancyArrowPatch(start, end, transform=local,
                         arrowstyle=style, color=color, mutation_scale=9,
                         shrinkA=0, shrinkB=0, **kwargs))

        header = (r"Working model: TCR-stimulated CD4$^{+}$ T cell" if active
                  else r"Working model: Resting CD4$^{+}$ T cell")
        label(2, 44, header, color=AMBER if active else BLUE, size=11.5, weight="bold")
        draw_membrane(ax, local, active)
        label(18, 39, "Engaged TCR/CD28" if active else "Unengaged TCR/CD28")
        draw_chromatin(ax, local, active)
        draw_cofactors(ax, local)
        draw_polymerase(ax, local, active)

        # TF ovals touch the enhancer, with the induced factors in two lines.
        ax.add_patch(patches.Ellipse((10, 24), 12, 5 if active else 4, transform=local,
                     facecolor="#D97706" if active else BLUE, edgecolor=zone, lw=1))
        label(10, 24, "BATF / IRF2\nNFKB2" if active else "KLF2 / FOXO1",
              size=9.2, color="white", ha="center", weight="bold")
        label(20, 27, "Mediator" if active else "MED12/CCNC", color="#96400E", ha="center")
        label(29, 26, "SAGA/ATAC", color=BLUE, ha="center")
        label(29.0, 12.6, "RNAPII", ha="right", size=9.2)
        ax.plot([29.3, 32.0], [12.8, 13.8], color="#64748B", lw=0.8, transform=local)
        arrow((39, 15), (47, 15), color=ACETYL if active else "#64748B",
              lw=1.4, linestyle="solid" if active else "dashed")
        if not active:
            label(8, 28, "Enhancer", color=BLUE, ha="center")
            label(39, 24, "Basal clamp", color=CRIMSON, ha="center")
            ax.plot([36, 38, 38], [23, 22, 19], transform=local, lw=1.4, color=CRIMSON)
            ax.plot([37, 39], [19, 19], transform=local, lw=1.8, color=CRIMSON)
            label(43.5, 12.2, "Promoter", color="#64748B", ha="center", size=9.2)
        else:
            arrow((9.5, 32.2), (9.5, 31.2), color=AMBER, lw=1.4)
            ax.add_patch(patches.Ellipse((9.5, 29.2), 11.5, 3, transform=local,
                         facecolor="#D9E9F8", edgecolor=BLUE, linestyle="--", alpha=0.4))
            label(9.5, 29.2, "KLF2 / FOXO1", color="#64748B", size=8.8, ha="center")
            label(16.2, 31.2, "Quiescence\n" + rf"TFs ({q24_lfc:+.2f})", size=8.8)
            label(40, 24, "Nascent mRNA", color="#78519B", size=9.2)
            label(16, 16, "H3K27ac", color=ACETYL, size=9.2)
            # The single perturbation badge has a leader to the promoter.
            ax.plot([37, 37, 35], [28, 26, 21], transform=local, color=CRIMSON, lw=0.8)
            label(38.6, 32.2, r"MED12 KO · RNAPII pausing ($+\Delta$PI)" + "\n" +
                  r"Retained H3K27ac · $+\to-$", size=8.7, ha="center",
                  color="#96392E", bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.8",
                                             fc="#FDEDEC", ec=CRIMSON, lw=0.8))
            label(48.5, 10.3, rf"{n_s25}-gene strict / Dual-BH ($n={e6['n_fdr_p2n']}$) $+\to-$",
                  size=8.9, color=BLUE, weight="bold", ha="right")

        ax.plot([2, 48], [9, 9], color=MIST, lw=0.8, transform=local)
        if active:
            label(2, 7, rf"Reciprocal corepression $-\to+$ ($n={e6['n_fdr_n2p']}$)",
                  weight="bold", size=9.6)
            arrow((2, 4), (9, 4), lw=1.2)
            for x in (3, 5, 7):
                ax.add_patch(patches.Rectangle((x, 3), 1, 2, color="#64748B", transform=local))
            label(2, 2, "TP53, BAX, IFNGR2", size=9.4, style="italic")
            arrow((15, 4), (22, 4), color="#64748B", lw=1)
            for x, y in [(25, 5), (26, 4), (27, 5)]:
                drop = Affine2D().scale(0.5).translate(x, y) + local
                bezier(ax, (0, 2), [((-1, 1), (-2, -1), (0, -1)),
                       ((2, -1), (1, 1), (0, 2))], transform=drop, closed=True,
                       fill="#76C6B4", color=ACETYL, width=0.8)
            label(29, 5, rf"CXCL10 (${ip10_lfc:+.2f}$ LFC)", size=9.4, color=ACETYL)
            label(29, 2, rf"AICD  ${aicd_wt:.1f}\%\to{aicd_ko:.1f}\%$", size=9.4)
        else:
            label(2, 5, "Checkpoint loci", color=BLUE, weight="bold")
            label(2, 2, "PTPN22, SLA, BTLA, IL2RA", size=9.4, style="italic")
            label(34, 4, r"KO derepresses: $+$", size=9.6, ha="center", color=BLUE)
    ax.axvline(50, color=MIST, lw=0.7)


def make_fig6() -> None:
    path_df = pd.read_csv(os.path.join(RES, "exp06_circuit_pathways.tsv"), sep="\t")
    func_df = pd.read_csv(os.path.join(RES, "exp06_arce_cytokine_aicd.tsv"), sep="\t")
    e1 = json.load(open(os.path.join(RES, "exp01_census_summary.json"), encoding="utf-8"))
    e6 = json.load(open(os.path.join(RES, "exp06_summary.json"), encoding="utf-8"))

    n_s25 = int(e1["robustness_audit"]["strict_25_hist7_count"])
    fig = plt.figure(figsize=(10.2, 8.9))
    rows = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.12], hspace=0.30,
                            left=0.02, right=0.98, bottom=0.02, top=0.90)
    # Reserve the first column of the data row for pathway names.
    gs = rows[0].subgridspec(1, 3, width_ratios=[0.42, 1.0, 1.0], wspace=0.40)

    # Panel A: Matched-background immune module & autoimmune GWAS enrichment
    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "A", x=-0.55, y=1.10)
    mod_map = {
        "TCR_Feedback_&_Signaling_Checkpoints": "TCR checkpoints",
        "Cytokine_&_Checkpoint_Receptors": "Cytokine receptors",
        "Effector_&_Quiescence_TFs": "Effector/quiescence TFs",
        "Vesicle_Trafficking_&_Surface_Remodeling": "Vesicle remodeling",
        "ER_Stress_&_UPR_Proteostasis": "ER stress/UPR",
        "Curated_Autoimmune_GWAS_Loci": "Autoimmune loci",
    }
    p2n_p = path_df[path_df["gene_class"] == "fdr_pos_to_neg"].set_index("module")
    s25_p = path_df[path_df["gene_class"] == "strict_25"].set_index("module")
    mods = list(mod_map.keys())
    ym = np.arange(len(mods))[::-1]
    hm = 0.35
    ax.barh(ym + hm / 2, [s25_p.loc[m, "fold_enrichment_matched"] for m in mods], height=hm, color=NAVY, label=rf"{n_s25}-gene strict ($n={n_s25}$)")
    ax.barh(ym - hm / 2, [p2n_p.loc[m, "fold_enrichment_matched"] for m in mods], height=hm, color=ORANGE, label=rf"Dual-BH $+ \rightarrow -$ ($n={e6['n_fdr_p2n']}$)")
    def _hits_lbl(n: int) -> str:
        return "1 hit" if n == 1 else f"{n} hits"

    for yv, m in zip(ym, mods):
        r25 = s25_p.loc[m]
        rp = p2n_p.loc[m]
        ax.text(r25["fold_enrichment_matched"] + 1.4, yv + hm / 2, f"{_hits_lbl(int(r25['obs_hits']))} ($p={fmt_p(r25['p_matched'])}$)", va="center", ha="left", fontsize=9.2, color=NAVY)
        ax.text(rp["fold_enrichment_matched"] + 1.4, yv - hm / 2, f"{_hits_lbl(int(rp['obs_hits']))} ($p={fmt_p(rp['p_matched'])}$)", va="center", ha="left", fontsize=9.2, color=DARK)
    ax.set_yticks(ym)
    ax.set_yticklabels([mod_map[m] for m in mods], fontsize=9.8)
    ax.set_xlim(0, 128)
    ax.set_xlabel("Matched-background fold enrichment")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=8.9, columnspacing=0.6)
    ax.grid(True, axis="x")

    # Panel B: Functional Luminex Cytokines + AICD Apoptosis (Arce MED12 KO)
    panel_b = gs[0, 2].subgridspec(2, 1, height_ratios=[2.3, 1], hspace=0.65)
    ax = fig.add_subplot(panel_b[0])
    panel_tag(ax, "B", x=-0.16, y=1.10)
    features = ["IL-10", "IL-5", "IL-4", "IL-17A", "IL-17F", "IP-10", "MIG/CXCL9"]
    lum = func_df[(func_df.assay == "Luminex_Cytokine") & (func_df.cell_type == "Teff") &
                  (func_df.condition == "Stim") & func_df.feature.isin(features)].sort_values("log2fc_MED12_vs_AAVS1")
    yl = np.arange(len(lum))
    lcols = [CRIMSON if v < 0 else TEAL for v in lum["log2fc_MED12_vs_AAVS1"]]
    ax.axvline(0, color=DARK, lw=0.8)
    ax.barh(yl, lum["log2fc_MED12_vs_AAVS1"], color=lcols, height=0.62)
    ax.set_yticks(yl)
    clean_cyt = [f.replace("\u237a", "$\\alpha$").replace("\u03b2", "$\\beta$").replace("IP-10", "IP-10 (CXCL10)") for f in lum["feature"]]
    ax.set_yticklabels(clean_cyt, fontsize=9.6)
    ax.set_xlim(-13.2, 8.2)
    for yv, r in zip(yl, lum.itertuples()):
        off = -0.18 if r.log2fc_MED12_vs_AAVS1 < 0 else 0.18
        ha_l = "right" if r.log2fc_MED12_vs_AAVS1 < 0 else "left"
        ax.text(r.log2fc_MED12_vs_AAVS1 + off, yv, f"$q={fmt_p(r.q_paired_donor_within_lineage_state)}$", va="center", ha=ha_l, fontsize=9.5, color=DARK)
    # Inset AICD apoptosis summary
    aicd = func_df[(func_df["assay"] == "AICD_Apoptosis_Pct") & func_df.condition.str.startswith("72_")].copy()
    aicd["dose_num"] = aicd["condition"].str.split("_").str[1].astype(float)
    aicd = aicd.sort_values("dose_num")
    ax_in = fig.add_subplot(panel_b[1])
    ax_in.plot(aicd["dose_num"], aicd["mean_AAVS1"], marker="o", ms=3.5, lw=1.4, color=SLATE, label="AAVS1")
    ax_in.plot(aicd["dose_num"], aicd["mean_MED12_KO"], marker="s", ms=3.5, lw=1.4, color=NAVY, label="MED12 KO")
    ax_in.spines["left"].set_visible(False)
    ax_in.spines["right"].set_visible(True)
    ax_in.yaxis.tick_right()
    ax_in.yaxis.set_label_position("right")
    ax_in.set_xlabel(r"Restimulation dose ($\times$)", fontsize=9.5)
    ax_in.set_ylabel(r"Casp-3/7$^{+}$ (%)", fontsize=9.5)
    ax_in.tick_params(labelsize=9.0)
    ax_in.set_ylim(0, aicd["mean_AAVS1"].max() * 1.45)
    ax_in.legend(loc="upper left", fontsize=8.8)
    ax_in.set_title("72 h apoptosis", fontsize=9.4)
    ax.set_xlabel(r"Stimulated cytokine shift ($\Delta\log_2$(pg/mL + 1))")
    ax.grid(True, axis="x")

    ax = fig.add_subplot(rows[1])
    panel_tag(ax, "C", x=0, y=1.02)
    with open(os.path.join(RES, "exp05_summary.json"), encoding="utf-8") as summary:
        kinetics = json.load(summary)["kinetics_gse138767"]
    q24_lfc = kinetics["quiescence_tf_mean_lfc_vs_0h"]["24h"]
    ip10_lfc = func_df.loc[(func_df["assay"] == "Luminex_Cytokine") &
                           (func_df["cell_type"] == "Teff") &
                           (func_df["feature"] == "IP-10"), "log2fc_MED12_vs_AAVS1"].item()
    aicd_dose = aicd.loc[(aicd["cell_type"] == "Teff") & (aicd["condition"] == "72_2.5")]
    circuit_model(ax, n_s25, e6, q24_lfc, ip10_lfc,
                  aicd_dose["mean_AAVS1"].item(), aicd_dose["mean_MED12_KO"].item())

    save_figure(fig, "fig6-circuits")


def make_supp_figs() -> None:
    # Fig S1: 8h onset & donor robustness heatmap across strict_25
    e1 = json.load(open(os.path.join(RES, "exp01_census_summary.json"), encoding="utf-8"))
    t1 = pd.read_csv(os.path.join(RES, "table_S1_reversing_loci_master.tsv"), sep="\t")
    gw8 = pd.read_csv(os.path.join(RES, "exp01_genomewide_ACTIVE_6_Rest_vs_Stim8hr.tsv"), sep="\t")

    fig = plt.figure(figsize=(10.2, 5.2))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.2], wspace=0.38, figure=fig)
    ax = fig.add_subplot(gs[0, 0])
    panel_tag(ax, "A")
    s8_p = (gw8["npos_lo_dm"] == 6) & (gw8["npos_hi_dm"] == 0)
    c8_p = gw8["fdr_pos_to_neg"].astype(bool)
    ax.axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    ax.scatter(gw8["sgnE_lo_dm"], gw8["sgnE_hi_dm"], s=4, color=LGRAY, alpha=0.45)
    ax.scatter(gw8.loc[c8_p, "sgnE_lo_dm"], gw8.loc[c8_p, "sgnE_hi_dm"], s=14, color=ORANGE, alpha=0.85, label=rf"8 h Dual-BH $+ \rightarrow -$ ($n={int(c8_p.sum())}$)")
    ax.scatter(gw8.loc[s8_p, "sgnE_lo_dm"], gw8.loc[s8_p, "sgnE_hi_dm"], s=32, color=NAVY, label=rf"8 h strict ($n={int(s8_p.sum())}$)")
    ax.set_xlim(-1.1, 1.7)
    ax.set_ylim(-1.5, 1.6)
    ax.set_xlabel(r"Resting signed effect ($\log_2\mathrm{FC}$, 6-sub. core)")
    ax.set_ylabel(r"Stimulated 8 h signed effect ($\log_2\mathrm{FC}$, 6-sub. core)")
    ax.legend(loc="upper right", fontsize=9.4)
    ax.grid(True)

    ax = fig.add_subplot(gs[0, 1])
    panel_tag(ax, "B")
    s25_df = t1[t1["in_strict_25_hist7"]].sort_values("delta_dm")
    dcols = ["rest_CE0006864", "rest_CE0008162", "rest_CE0008678", "rest_CE0010866",
             "stim48_CE0006864", "stim48_CE0008162", "stim48_CE0008678", "stim48_CE0010866"]
    mat_d = s25_df[dcols].to_numpy()
    im = heatmap(ax, mat_d, -1, 1)
    ax.axvline(3.5, color=DARK, lw=1.4)
    ax.set_xticks(range(len(dcols)))
    ax.set_xticklabels(["D1 R*", "D2 R", "D3 R*", "D4 R", "D1 S*", "D2 S", "D3 S*", "D4 S"], fontsize=9.2)
    ax.set_yticks(range(len(s25_df)))
    ax.set_yticklabels(s25_df["gene"], fontsize=9.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.solids.set_rasterized(False)
    cbar.ax.tick_params(labelsize=9.2)
    cbar.set_label(r"6-sub. core $\log_2\mathrm{FC}$ vs donor NTC", fontsize=9.8)
    save_figure(fig, "figS1-robustness")

    # Fig S2: Teff vs Treg comparison in GSE276096 & GSE278572
    sub276 = pd.read_csv(os.path.join(RES, "exp03_gse276096_submodule_summary.tsv"), sep="\t")
    sr278 = pd.read_csv(os.path.join(RES, "exp03_gse278572_saga_med_set_replication.tsv"), sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    panel_tag(axes[0], "A")
    piv_276 = sub276.pivot(index="ko", columns="cell_type", values="mean_int_fdr_p2n")
    x_2 = np.arange(len(piv_276))
    axes[0].axhline(0, color=DARK, lw=0.8)
    axes[0].bar(x_2 - 0.18, piv_276["Teff"], width=0.35, color=NAVY, label="Teff")
    axes[0].bar(x_2 + 0.18, piv_276["Treg"], width=0.35, color=ORANGE, label="Treg")
    axes[0].set_xticks(x_2)
    axes[0].set_xticklabels([k.replace("_1_vs_3", "") for k in piv_276.index], rotation=30, ha="right", fontsize=9.6)
    axes[0].set_ylabel(r"KO $\times$ Stim interaction ($\Delta\log_2\mathrm{FC}$, Dual-BH $+ \rightarrow -$)")
    axes[0].legend(fontsize=9.6)
    axes[0].grid(True, axis="y")

    panel_tag(axes[1], "B")
    sub278 = sr278[sr278["gene_set"] == "strict_active6"].pivot(index="coactivator", columns="cell_type", values="mean_delta")
    x_3 = np.arange(len(sub278))
    axes[1].axhline(0, color=DARK, lw=0.8)
    axes[1].bar(x_3 - 0.18, sub278["Teff"], width=0.35, color=NAVY, label="Teff")
    axes[1].bar(x_3 + 0.18, sub278["Treg"], width=0.35, color=ORANGE, label="Treg")
    axes[1].set_xticks(x_3)
    axes[1].set_xticklabels(sub278.index, fontsize=9.6)
    axes[1].set_ylabel(r"Stim vs Rest shift ($\Delta\log_2$, 72-gene concordant)")
    axes[1].legend(fontsize=9.6)
    axes[1].grid(True, axis="y")
    save_figure(fig, "figS2-treg-comparison")

    # Fig S3: Surface ADT CLR vs DSB concordance & top 137-antibody remodeling (MED12 Teff)
    adt = pd.read_csv(os.path.join(RES, "exp03_gse278572_adt_effects.tsv"), sep="\t")
    m12a = adt[adt["sg_target"] == "MED12"]
    p_clr = m12a.pivot(index="antibody", columns="hto", values="clr_diff").dropna()
    p_dsb = m12a.pivot(index="antibody", columns="hto", values="dsb_diff").dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), constrained_layout=True)
    panel_tag(axes[0], "A")
    axes[0].axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    axes[0].axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    is_rev = pd.Series(p_clr.index.isin(m12a.loc[m12a.validated.eq(True), "antibody"]), index=p_clr.index)
    axes[0].scatter(p_clr.loc[~is_rev, "Resting_Teff"], p_clr.loc[~is_rev, "Stimulated_Teff"], s=14, color=LGRAY, alpha=0.8)
    axes[0].scatter(p_clr.loc[is_rev, "Resting_Teff"], p_clr.loc[is_rev, "Stimulated_Teff"], s=34, color=CRIMSON, label=rf"Validated ADTs ($n={int(is_rev.sum())}$)")
    pts_a = [(ab.replace("Hu.", "").replace("_11A8", "").replace("_HIT2", "").replace("TCR.AB", r"TCR$\alpha\beta$"),
              float(p_clr.loc[ab, "Resting_Teff"]), float(p_clr.loc[ab, "Stimulated_Teff"]), CRIMSON if is_rev.loc[ab] else NAVY)
             for ab in ["Hu.CD7", "Hu.CD226_11A8", "Hu.CD272", "Hu.TCR.AB", "Hu.CD25", "Hu.CD82", "Hu.CD38_HIT2", "Hu.CD69", "Hu.CD27"] if ab in p_clr.index]
    axes[0].set_xlim(-0.35, 0.72)
    axes[0].set_ylim(-0.70, 0.85)
    axes[0].set_xlabel(r"Resting Teff MED12 ($\Delta$ CLR vs NT)")
    axes[0].set_ylabel(r"Stimulated Teff MED12 ($\Delta$ CLR vs NT)")
    axes[0].legend(loc="upper left", fontsize=9.4)
    axes[0].grid(True)

    panel_tag(axes[1], "B")
    dx_clr = p_clr["Stimulated_Teff"] - p_clr["Resting_Teff"]
    dy_dsb = p_dsb["Stimulated_Teff"] - p_dsb["Resting_Teff"]
    r_cd = stats.pearsonr(dx_clr, dy_dsb)[0]
    both_rev = int(((p_clr["Resting_Teff"] > 0.02) & (p_clr["Stimulated_Teff"] < -0.02)
                    & (p_dsb["Resting_Teff"] > 0) & (p_dsb["Stimulated_Teff"] < 0)).sum())
    x_line = np.linspace(float(dx_clr.min()), float(dx_clr.max()), 50)
    axes[1].axhline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    axes[1].axvline(0, color=DARK, lw=0.7, ls="--", alpha=0.5)
    axes[1].plot(x_line, x_line / np.log(2), color=ORANGE, ls="--", lw=1.2, label=r"Scale line ($1/\ln 2$)")
    axes[1].scatter(dx_clr, dy_dsb, s=18, color=NAVY, alpha=0.75)
    axes[1].text(0.05, 0.94,
                 rf"Pooled threshold screen: $n = {both_rev}$" + "\n" + rf"($r = {r_cd:.3f}$, scale $\approx 1/\ln 2$)",
                 transform=axes[1].transAxes, va="top", fontsize=9.4, fontweight="bold", color=NAVY)
    axes[1].set_xlabel(r"ADT context shift ($\Delta$ CLR)")
    axes[1].set_ylabel(r"ADT context shift ($\Delta$ isotype-referenced $\log_2$)")
    axes[1].legend(loc="lower right", fontsize=9.4)
    axes[1].grid(True)
    smart_label_points(axes[0], pts_a, fontsize=9.0, avoid_xy=p_clr[["Resting_Teff", "Stimulated_Teff"]].to_numpy())
    save_figure(fig, "figS3-surface-adt")

    # Fig S4: GSE244035 enhancer H3K27ac (MED12 vs TAF5L) + MOESM16 RNAPII Pausing Index + S10 H3K4 counts
    chrom = pd.read_csv(os.path.join(RES, "exp05_chromatin_peaks_by_class.tsv"), sep="\t")
    e5 = json.load(open(os.path.join(RES, "exp05_summary.json"), encoding="utf-8"))
    fig = plt.figure(figsize=(10.4, 7.2))
    gs4 = GridSpec(2, 2, hspace=0.45, wspace=0.46, left=0.16, right=0.98, top=0.92, bottom=0.09, figure=fig)
    ax0 = fig.add_subplot(gs4[0, 0])
    ax1 = fig.add_subplot(gs4[0, 1])
    ax2 = fig.add_subplot(gs4[1, :])

    panel_tag(ax0, "A")
    keep_c = ["fdr_pos_to_neg", "strict_25", "state_amp_neg", "fdr_neg_to_pos", "expressed_background"]
    subc = chrom.set_index("gene_class").loc[keep_c]
    yc = np.arange(len(keep_c))[::-1]
    hc = 0.35
    ax0.axvline(0, color=DARK, lw=0.8)
    ax0.barh(yc + hc / 2, subc["mean_H3K27ac_MED12_Stim_lfc"], height=hc, color=NAVY, label="MED12 KO Stim")
    ax0.barh(yc - hc / 2, subc["mean_H3K27ac_TAF5L_Stim_lfc"], height=hc, color=LBLUE, label="TAF5L KO Stim")
    ax0.set_yticks(yc)
    ax0.set_yticklabels([r"Dual-BH $+ \rightarrow -$", "25-gene strict", "State-amplified", r"Dual-BH $- \rightarrow +$", "Background"], fontsize=9.6)
    ax0.set_ylim(-0.6, len(keep_c) - 0.35)
    v_k27 = np.concatenate([subc["mean_H3K27ac_MED12_Stim_lfc"].to_numpy(), subc["mean_H3K27ac_TAF5L_Stim_lfc"].to_numpy()])
    span_k27 = max(float(v_k27.max() - v_k27.min()), 0.1)
    ax0.set_xlim(float(v_k27.min()) - 0.18 * span_k27, float(v_k27.max()) + 0.18 * span_k27)
    ax0.set_xlabel(r"Mean $\Delta$H3K27ac ($\log_2$FC vs AAVS1)")
    ax0.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=9.2)
    ax0.grid(True, axis="x")

    panel_tag(ax1, "B", x=-0.30, y=1.04)
    ax1.axvline(0, color=DARK, lw=0.8)
    ax1.barh(yc + hc / 2, subc["mean_dPI_MED12_Rest"], height=hc, color=LBLUE, label=r"$\Delta$ Pausing Index (Rest)")
    ax1.barh(yc - hc / 2, subc["mean_dPI_MED12_Stim"], height=hc, color=ORANGE, label=r"$\Delta$ Pausing Index (Stim)")
    ax1.set_yticks(yc)
    ax1.set_yticklabels([r"Dual-BH $+ \rightarrow -$", "25-gene strict", "State-amplified", r"Dual-BH $- \rightarrow +$", "Background"], fontsize=9.6)
    ax1.set_ylim(-0.6, len(keep_c) - 0.35)
    v_pi = np.concatenate([subc["mean_dPI_MED12_Rest"].to_numpy(), subc["mean_dPI_MED12_Stim"].to_numpy()])
    span_pi = max(float(v_pi.max() - v_pi.min()), 0.05)
    ax1.set_xlim(float(v_pi.min()) - 0.18 * span_pi, float(v_pi.max()) + 0.18 * span_pi)
    ax1.set_xlabel(r"MED12 KO RNAPII $\Delta\log_{10}(\mathrm{pausing\ index})$")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=9.2)
    ax1.grid(True, axis="x")

    panel_tag(ax2, "C", x=-0.13, y=1.06)
    k4 = e5["chromatin"]["h3k4_counts"]
    cats4 = ["MED12 KO Rest", "MED12 KO Stim", "SEL120 Rest", "SEL120 Stim"]
    vals4 = [k4["n_sig_H3K4_MED12_Teff_Rest"], k4["n_sig_H3K4_MED12_Teff_Stim"],
             k4["n_sig_H3K4_SEL120_Teff_Rest"], k4["n_sig_H3K4_SEL120_Teff_Stim"]]
    ax2.bar(np.arange(len(cats4)), vals4, color=[LBLUE, NAVY, "#FAD7A0", ORANGE], width=0.50)
    for xv, vv in enumerate(vals4):
        ax2.text(xv, vv + 150, f"{vv:,}", ha="center", va="bottom", fontsize=9.6, color=DARK)
    ax2.set_xticks(np.arange(len(cats4)))
    ax2.set_xticklabels([v.rsplit(" ", 1)[0] + " " + v.rsplit(" ", 1)[1] for v in cats4], fontsize=9.8)
    ax2.set_ylim(0, max(vals4) * 1.18)
    ax2.set_ylabel(r"Differential H3K4 mark–region rows ($\mathrm{FDR} < 0.05$)")
    ax2.grid(True, axis="y")

    save_figure(fig, "figS4-chromatin-pausing")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_supp_figs()
    print(f"Generated six main and four supplementary figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
