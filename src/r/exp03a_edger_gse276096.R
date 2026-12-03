#!/usr/bin/env Rscript
# Pillar 3A: Donor-blocked edgeR quasi-likelihood analysis of GSE276096
# (96 libraries: 3 donors x Teff/Treg x Resting/Stimulated x 6 Mediator KOs + 2 AAVS1 controls)

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
})

args <- commandArgs(trailingOnly = TRUE)
counts_path <- args[1]
gene_map_path <- args[2]
cand_json_path <- args[3]
out_dir <- args[4]

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

raw <- read.csv(gzfile(counts_path), check.names = FALSE, stringsAsFactors = FALSE)
gene_map <- read.delim(gene_map_path, stringsAsFactors = FALSE)

# Strip Ensembl version suffix (e.g. ENSG00000134460.17 -> ENSG00000134460)
ens_nover <- sub("\\.[0-9]+$", "", raw$Geneid)
sym <- gene_map$symbol[match(ens_nover, gene_map$ensembl_id)]

sample_cols <- grep("^Donor[0-9]+_", colnames(raw), value = TRUE)
mat <- as.matrix(raw[, sample_cols])
storage.mode(mat) <- "numeric"

# Aggregate duplicate Ensembl rows mapping to the same HGNC symbol by summing counts
keep_sym <- !is.na(sym) & nzchar(sym)
mat_sym <- rowsum(mat[keep_sym, , drop = FALSE], group = sym[keep_sym], reorder = FALSE)

# Parse sample metadata: Donor{1..3}_{Teff,Treg}_{Resting,Stimulated}_{KO}
parse_meta <- function(cols) {
  parts <- strsplit(cols, "_", fixed = TRUE)
  donor <- sapply(parts, `[`, 1)
  cell_type <- sapply(parts, `[`, 2)
  state <- sapply(parts, `[`, 3)
  ko_raw <- sapply(parts, function(x) paste(x[4:length(x)], collapse = "_"))
  ko <- ifelse(grepl("^AAVS1", ko_raw), "AAVS1", ko_raw)
  data.frame(sample = cols, donor = donor, cell_type = cell_type, state = state, ko_raw = ko_raw, ko = ko, stringsAsFactors = FALSE)
}

meta <- parse_meta(sample_cols)
write.table(meta, file = file.path(out_dir, "exp03a_gse276096_sample_meta.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

kos <- c("MED12", "MED14", "MED11", "MED31", "MED24", "MED30")
cell_types <- c("Teff", "Treg")

all_res <- list()
donor_res <- list()

for (ct in cell_types) {
  idx <- meta$cell_type == ct
  m_ct <- meta[idx, ]
  y <- DGEList(counts = mat_sym[, idx, drop = FALSE])
  grp <- factor(paste(m_ct$state, m_ct$ko, sep = "_"))
  donor <- factor(m_ct$donor)
  keep <- filterByExpr(y, group = grp, min.count = 10)
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")

  design <- model.matrix(~ 0 + grp + donor)
  colnames(design) <- sub("^grp", "", colnames(design))
  y <- estimateDisp(y, design, robust = TRUE)
  fit <- glmQLFit(y, design, robust = TRUE)

  # Save TMM log2CPM matrix for donor-level paired contrast readouts
  lcpm <- cpm(y, log = TRUE, prior.count = 1.0)
  write.table(
    data.frame(gene = rownames(lcpm), lcpm, check.names = FALSE),
    file = file.path(out_dir, sprintf("exp03a_gse276096_log2cpm_%s.tsv", ct)),
    sep = "\t", quote = FALSE, row.names = FALSE
  )

  for (ko in kos) {
    c_rest <- makeContrasts(contrasts = sprintf("Resting_%s - Resting_AAVS1", ko), levels = design)
    c_stim <- makeContrasts(contrasts = sprintf("Stimulated_%s - Stimulated_AAVS1", ko), levels = design)
    c_int <- makeContrasts(
      contrasts = sprintf("(Stimulated_%s - Stimulated_AAVS1) - (Resting_%s - Resting_AAVS1)", ko, ko),
      levels = design
    )

    ql_r <- glmQLFTest(fit, contrast = c_rest)$table
    ql_s <- glmQLFTest(fit, contrast = c_stim)$table
    ql_i <- glmQLFTest(fit, contrast = c_int)$table

    df_out <- data.frame(
      gene = rownames(ql_r),
      cell_type = ct,
      ko = ko,
      logFC_rest = ql_r$logFC,
      PValue_rest = ql_r$PValue,
      FDR_rest_gw = p.adjust(ql_r$PValue, method = "BH"),
      logFC_stim = ql_s$logFC,
      PValue_stim = ql_s$PValue,
      FDR_stim_gw = p.adjust(ql_s$PValue, method = "BH"),
      logFC_interaction = ql_i$logFC,
      F_interaction = ql_i$F,
      PValue_interaction = ql_i$PValue,
      FDR_interaction_gw = p.adjust(ql_i$PValue, method = "BH"),
      stringsAsFactors = FALSE
    )
    all_res[[paste(ct, ko, sep = "_")]] <- df_out

    # Per-donor paired log2CPM differences
    for (dn in levels(donor)) {
      s_ko_r <- m_ct$sample[m_ct$donor == dn & m_ct$state == "Resting" & m_ct$ko == ko]
      s_aa_r <- m_ct$sample[m_ct$donor == dn & m_ct$state == "Resting" & m_ct$ko == "AAVS1"]
      s_ko_s <- m_ct$sample[m_ct$donor == dn & m_ct$state == "Stimulated" & m_ct$ko == ko]
      s_aa_s <- m_ct$sample[m_ct$donor == dn & m_ct$state == "Stimulated" & m_ct$ko == "AAVS1"]
      if (length(s_ko_r) == 1 && length(s_aa_r) >= 1 && length(s_ko_s) == 1 && length(s_aa_s) >= 1) {
        d_rest <- lcpm[, s_ko_r] - rowMeans(lcpm[, s_aa_r, drop = FALSE])
        d_stim <- lcpm[, s_ko_s] - rowMeans(lcpm[, s_aa_s, drop = FALSE])
        donor_res[[paste(ct, ko, dn, sep = "_")]] <- data.frame(
          gene = rownames(lcpm), cell_type = ct, ko = ko, donor = dn,
          d_rest = d_rest, d_stim = d_stim, d_int = d_stim - d_rest,
          stringsAsFactors = FALSE
        )
      }
    }
  }

  # Internal negative control: AAVS1_1 vs AAVS1_3
  grp_raw <- factor(paste(m_ct$state, m_ct$ko_raw, sep = "_"))
  design_raw <- model.matrix(~ 0 + grp_raw + donor)
  colnames(design_raw) <- sub("^grp_raw", "", colnames(design_raw))
  y_raw <- DGEList(counts = mat_sym[, idx, drop = FALSE])
  keep_raw <- filterByExpr(y_raw, group = grp_raw, min.count = 10)
  y_raw <- y_raw[keep_raw, , keep.lib.sizes = FALSE]
  y_raw <- calcNormFactors(y_raw, method = "TMM")
  y_raw <- estimateDisp(y_raw, design_raw, robust = TRUE)
  fit_raw <- glmQLFit(y_raw, design_raw, robust = TRUE)
  c_aa_r <- makeContrasts(contrasts = "Resting_AAVS1_1 - Resting_AAVS1_3", levels = design_raw)
  c_aa_s <- makeContrasts(contrasts = "Stimulated_AAVS1_1 - Stimulated_AAVS1_3", levels = design_raw)
  c_aa_i <- makeContrasts(contrasts = "(Stimulated_AAVS1_1 - Stimulated_AAVS1_3) - (Resting_AAVS1_1 - Resting_AAVS1_3)", levels = design_raw)
  qr <- glmQLFTest(fit_raw, contrast = c_aa_r)$table
  qs <- glmQLFTest(fit_raw, contrast = c_aa_s)$table
  qi <- glmQLFTest(fit_raw, contrast = c_aa_i)$table
  all_res[[paste(ct, "AAVS1_1_vs_3", sep = "_")]] <- data.frame(
    gene = rownames(qr), cell_type = ct, ko = "AAVS1_1_vs_3",
    logFC_rest = qr$logFC, PValue_rest = qr$PValue, FDR_rest_gw = p.adjust(qr$PValue, "BH"),
    logFC_stim = qs$logFC, PValue_stim = qs$PValue, FDR_stim_gw = p.adjust(qs$PValue, "BH"),
    logFC_interaction = qi$logFC, F_interaction = qi$F, PValue_interaction = qi$PValue, FDR_interaction_gw = p.adjust(qi$PValue, "BH"),
    stringsAsFactors = FALSE
  )
}

res_df <- do.call(rbind, all_res)
write.table(res_df, file = file.path(out_dir, "exp03a_gse276096_edger_all.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

# Immediate sanity check on positive control IL2RA in Teff MED12 KO
il2ra_teff <- res_df[res_df$cell_type == "Teff" & res_df$ko == "MED12" & res_df$gene == "IL2RA", ]
cat(sprintf("[SANITY] GSE276096 Teff MED12 KO IL2RA: logFC_rest=%+.4f (P=%.4g), logFC_stim=%+.4f (P=%.4g), interaction=%+.4f (P=%.4g)\n",
            il2ra_teff$logFC_rest, il2ra_teff$PValue_rest, il2ra_teff$logFC_stim, il2ra_teff$PValue_stim,
            il2ra_teff$logFC_interaction, il2ra_teff$PValue_interaction))
if (!(il2ra_teff$logFC_rest > 0 && il2ra_teff$logFC_stim < 0)) {
  stop("RE-PLAN TRIGGER: GSE276096 Teff MED12 KO IL2RA did not show + Rest / - Stim sign reversal!")
}

donor_df <- do.call(rbind, donor_res)
write.table(donor_df, file = file.path(out_dir, "exp03a_gse276096_donor_contrasts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("[exp03a] R edgeR analysis complete.\n")
