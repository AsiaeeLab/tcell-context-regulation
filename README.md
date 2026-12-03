# Mediator kinase-module and SAGA core subunits reverse transcriptional control across human T cell states

**Author:** Amir Asiaee<sup>\*</sup>  
Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN, USA  
<sup>\*</sup>Correspondence: `amir.asiaeetaheri@vumc.org`

---

## Biological & Analytical Overview

Deleting the Mediator kinase-module subunit *MED12* elevates CD25 (*IL2RA*) expression in resting primary human CD4<sup>+</sup> T cells yet reduces it after T cell receptor (TCR) stimulation. This repository provides the complete reproducible analysis code, compact derived summary tables, and self-contained R Markdown walkthroughs integrating genome-scale CRISPRi Perturb-seq, arrayed Cas9 knockouts, multimodal Perturb-CITE-seq across 133,149 singlets, chromatin CUT&RUN/ChIP-seq/RNAPII pausing, activation kinetics, and functional cytokine/apoptosis assays to map how coactivator perturbations invert regulatory polarity between quiescence and activation.

Key findings reproduced by this codebase:

1. **Joint sham-calibrated reversal census:** Across 9,853 expressed human genes (plus *PuroR*, 9,854 total features) in Zhu CRISPRi Perturb-seq (`GSE314342`), benchmarking against 10,000 joint full-genome non-targeting sham draws isolates a target-agnostic six-subunit reversing core (*MED12*, *CCNC*, *TADA1*, *TAF6L*, *SUPT20H*, *SGF29*) driving unanimous bidirectional sign reversal across 72 positive-to-negative (`+ -> -`; *IL2RA*, *PTPN22*, *SLA*, *TGFBR2*, *MAP3K8*, *MICAL2*, *NCOA3*) and 42 negative-to-positive (`- -> +`; *CCR7*, *IFNGR2*, *TP53*, *BAX*) genes, expanding to 151 `+ -> -` (including *LAG3*) and 114 `- -> +` loci under Dual-BH screening (FDR < 0.05) and 60 / 24 loci under exact composite-null directional intersection–union testing. Meanwhile, *CD27* remains negative across both states (62 state-amplified loci) and paracrine *IL2* responds after stimulation.
2. **Module specificity & structural gradient:** Within-donor condition permutations (*B* = 20,000) localize sign reversal to structural Mediator kinase and SAGA core/HAT modules rather than paralog-buffered *CDK8*/*CDK19*/*MED13*, SAGA deubiquitinase (*USP22*/*ATXN7L3*), Mediator Tail, or six other chromatin/transcription complexes, mirrored by a monotonic Cas9 knockout gradient (*MED12* > *MED31* > *MED30* > *MED11* > *MED14* ≫ *MED24* ≈ AAVS1).
3. **Orthogonal knockout & single-cell surface replication:** Arrayed Cas9 knockouts (`GSE276096`: 13/25 Strict-25 flips, 61/147 Dual-BH flips) and multimodal Perturb-CITE-seq (`GSE278572`: *MED12* and orthogonal SAGA core *TAF5L*) replicate transcriptional switching across effector and Treg lineages and extend bidirectional reversal to five dual-metric surface receptors (CD7, CD226, BTLA/CD272, TCRαβ, CD48) alongside lagged CD25 surface protein persistence under partial knockdown.
4. **Activation-score overlap weighting:** Strictly nested out-of-fold single-cell activation scoring (*S*<sub>RNA</sub>; held-out AUROC = 0.996, Jaccard = 0.835) with propensity overlap weighting balances global activation shifts (|SMD| ≤ 0.010), showing that activation lag accounts for 78.0% of the stimulated *IL2RA* mRNA drop (attenuating the direct effect to β<sub>OW</sub> = -0.027, *P* = 0.346) while leaving within-state effects intact at *MICAL2* (-0.367), *NCOA3* (-0.094), *SLA* (-0.088), *PTPN22* (-0.045), and surface BTLA (-0.082).
5. **Chromatin scaffolding, TF relay, & immune circuits:** *MED12* IP-MS, ChIP-seq, concordant *MED12*/*TAF5L* H3K27ac enhancer remodeling (*r* = 0.702), RNAPII promoter pausing across 8,175 genes, catalytic CDK8/19 inhibitor divergence (SEL120-34A), and a resting *KLF2*/*FOXO1*-to-stimulated *IRF2*/*CBFB*/*BATF* transcription-factor transition (across 5,127 Zhu regulators and 28 Perturb-CITE-seq perturbations) connect coactivator switching to MSigDB Hallmark IL-2/STAT5 (5.57×) and autoimmune risk loci (40.1× curated panel, 10/16 genes; 2.97× GWAS Catalog 2023), Th2/Th17 cytokine loss vs. CXCL9/CXCL10 induction, and fourfold apoptosis resistance (4.2× AICD reduction, *P* = 0.018).

---

## Public Dataset Accessions

All analyses rely on openly released primary human CD4<sup>+</sup> T cell datasets.

| Cohort / Resource | Repository & Accession / Source | Modality & Scope | Reference |
|---|---|---|---|
| **Zhu Genome-Scale CRISPRi Perturb-seq** | NCBI GEO `GSE314342` & S3 `marson2025_data` | 12,256 target/control pseudobulks (from 278,684 upstream pseudobulks; 4 donors; Rest, 8 h, 48 h) + 5,127-regulator DE matrix | Zhu et al., *Cell* 2026 |
| **Arce Arrayed Cas9 KO RNA-seq** | NCBI GEO `GSE276096` | Bulk RNA-seq across Teff & *FOXP3*<sup>+</sup> Treg (3 donors, 6 Mediator KOs + 2 AAVS1 controls, Rest & 48 h) | Arce et al., *Nature* 2025 |
| **Arce Multimodal Perturb-CITE-seq** | NCBI GEO `GSE278572` | 133,149 QC singlets (2 donors, 8 lanes, 65 guides, 130 non-isotype + 7 isotype ADTs, 4 HTO states) | Arce et al., *Nature* 2025 |
| **Arce H3K27ac CUT&RUN Atlas** | NCBI GEO `GSE244035` | 22,730 H3K27ac CUT&RUN peak-matrix regions (*MED12*, *TAF5L*, *USP22*, *BATF*, AAVS1) | Arce et al., *Nature* 2025 |
| **Arce Epigenomic & Functional Tables** | *Nature* 2025 Supp. (`10.1038/s41586-024-08314-y`: `MOESM3`, `MOESM8`, `MOESM16`) | *MED12* IP-MS, *MED12*/*CXXC1* ChIP-seq, H3K4me1/2/3 CUT&RUN, RNAPII pausing, SEL120-34A CD25 flow, Luminex, AICD | Arce et al., *Nature* 2025 |
| **Yang Activation Time-Course** | NCBI GEO `GSE138767` | Primary CD4<sup>+</sup> nuclear RNA-seq stimulation kinetics (0, 20 min, 1 h, 2 h, 4 h, 24 h) | Yang et al., *Nat. Commun.* 2020 |
| **Hartman Promoter Seed Library** | GitHub `AustinHartman/perturb_seed` | GENCODE 3' 10-mer sgRNA seed matching (±1 kb TSS + ±2 kb neighbor flags) | Hartman et al., 2026 |
| **Prior Primary CD4+ Screens (Context)** | NCBI GEO `GSE190604` (Schmidt), `GSE171737` (Freimer) | Cited primary human T cell CRISPR screens grounding baseline activation regulators | Schmidt et al., *Science* 2022; Freimer et al., *Nat. Genet.* 2022 |

---

## Repository Structure

```text
tcell-context-regulation/
├── README.md
├── LICENSE
├── .gitignore
├── environment.yml
├── requirements.txt
├── Makefile
├── run_all.sh
├── data/
│   └── derived/                                         # Compact derived manuscript tables verified by pytest
│       ├── Table_S1_Reversing_Loci_Master.tsv
│       ├── Table_S2_MultiCohort_Replication.tsv
│       ├── Table_S3_State_Decomposition.tsv
│       ├── Table_S4_Chromatin_TF_Relay.tsv
│       ├── Table_S5_Donor_Assay_Provenance.tsv
│       ├── exp01_discovery_9853_human_summary.csv
│       ├── exp01_donor_assay_lane_guide_provenance.tsv
│       ├── exp01b_audit_r1_summary.json
│       ├── exp03_lineage_and_module_tests.tsv
│       ├── exp06_curated_16_panel_provenance.tsv
│       └── exp06_external_geneset_enrichment.tsv
├── src/
│   ├── __init__.py
│   ├── paths.py                                         # Env-configurable DATA_DIR / DATA_CACHE / RESULTS_DIR / TABLES_DIR / FIGURES_DIR
│   ├── anndata_io.py                                    # Lightweight HDF5 obs/var decoder
│   ├── compute_guard.py                                 # Single-threaded BLAS & bounded CPU worker allocation
│   └── r/
│       └── exp03a_edger_gse276096.R                     # Donor-blocked edgeR quasi-likelihood GLM for GSE276096
├── scripts/
│   ├── 00_download_data.py                              # GEO / S3 / Nature / GitHub downloader & checksum verifier
│   ├── 01_preprocess.py                                 # Builds compact binary caches for Zhu Perturb-seq & GSE278572
│   ├── 02_analyze.py                                    # Master runner for Pillars 1–6 (02a, 02a2, 02b–02f, 04)
│   ├── 02a_calibrated_census.py                         # Target-agnostic subunit audit, 10k joint shams, donor/guide/seed checks
│   ├── 02a2_provenance_and_split_donor.py               # 9,853 human-gene audit, Table S5 provenance, & 6 balanced 2v2 donor splits
│   ├── 02b_complex_architecture.py                      # 21 subunits across 7 complexes & B = 20,000 module permutations
│   ├── 02c_replication.py                               # GSE276096 Cas9 KO & GSE278572 Perturb-CITE-seq RNA/ADT replication
│   ├── 02d_trajectory_ow.py                             # Spline trajectory compression & nested OOF S_RNA overlap weighting
│   ├── 02e_chromatin_tf_relay.py                        # ChIP-seq, H3K27ac, RNAPII pausing, SEL120-34A, & TF transition scan
│   ├── 02f_circuits_gwas.py                             # Pathway enrichment, autoimmune risk loci, Luminex, & AICD apoptosis
│   ├── 03_make_figures_tables.py                        # Master figure & table builder (calls 03a + 03b)
│   ├── 03a_build_supp_tables.py                         # Assembles Supplementary Tables S1–S4
│   ├── 03b_make_figures.py                              # Generates vector PDFs for Main Figs 1–6 & Supp Figs S1–S4
│   └── 04_synthesis_report.py                           # Aggregates JSON/TSV metrics into SYNTHESIS_REPORT.md
├── notebooks/
│   ├── 00_index.Rmd & 00_index.html                                           # Master study index & crosswalk
│   ├── 01_data_loading_and_qc.Rmd & .html                                     # Raw schemas, anchor loci, & target-agnostic QC
│   ├── 02_interaction_census_and_module_specificity.Rmd & .html               # Joint sham census, split-donor & module permutations
│   ├── 03_replication_and_activation_state_decomposition.Rmd & .html          # Cas9 KO, CITE-seq ADT/RNA, & OOF overlap weighting
│   └── 04_chromatin_tf_relay_and_effector_circuits.Rmd & .html                # Chromatin, TF relay, GWAS/Luminex/AICD & assert gate
└── tests/
    └── test_audit_r1.py                                 # Pytest invariants verifying Tables S1–S5 and discovery/enrichment totals
```

---

## Installation

Create the Conda/Mamba environment (Python 3.10 + R + `edgeR`/`limma` + `rmarkdown` + `pytest`):

```bash
conda env create -f environment.yml
conda activate tcell-context-regulation
```

Or install Python dependencies directly via `pip`:

```bash
pip install -r requirements.txt
```

---

## Quick Verification & Walkthrough

The repository bundles compact derived manuscript tables under `data/derived/` together with pre-knitted standalone HTML reports in `notebooks/`. On a fresh clone, you can verify all table invariants immediately without downloading raw single-cell matrices:

```bash
pytest -v tests/test_audit_r1.py
```

Open [notebooks/00_index.html](notebooks/00_index.html) in a browser for the complete interactive four-stage walkthrough (`01` → `02` → `03` → `04`).

---

## Full End-to-End Reproduction

All scripts read `DATA_DIR` (default `./data`), `DATA_CACHE` (default `$DATA_DIR/cache`), `RESULTS_DIR` (default `./results`), `TABLES_DIR` (default `./tables`), `FIGURES_DIR` (default `./figures`), and `DERIVED_DIR` (default `$RESULTS_DIR/derived`).

```bash
export DATA_DIR=./data
export DATA_CACHE=./data/cache
export RESULTS_DIR=./results
export TABLES_DIR=./tables
export FIGURES_DIR=./figures
export DERIVED_DIR=./results/derived
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Download and verify all public GEO / S3 / Nature / GitHub datasets
python3 scripts/00_download_data.py --data-dir "$DATA_DIR"
python3 scripts/00_download_data.py --data-dir "$DATA_DIR" --verify-only

# 2. Build compact binary caches for Zhu Perturb-seq and Perturb-CITE-seq
python3 scripts/01_preprocess.py

# 3. Run all six analytical pillars
python3 scripts/02_analyze.py

# 4. Generate Supplementary Tables S1–S4 and Main/Supplemental Figures
python3 scripts/03_make_figures_tables.py

# 5. Knit the chained R Markdown walkthrough suite (01 -> 04 -> 00) and run pytest
make eda test
```

Equivalently, run `make download && make all test` or `bash run_all.sh`.
