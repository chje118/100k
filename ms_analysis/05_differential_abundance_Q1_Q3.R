##### Description ####################

# In this script:
# PRIMARY (Q1, fixed 1 Dec, confirmed 7 Dec 2026): which proteins differ between the disease
#   and healthy-like arms within a requisition in the 98 lymphomas, overall and per diagnosis.
#   Overall effect = mean of the FL, DLBCL and cHL effects. The reactive arm difference is
#   reported separately as the control (reactive nodes keep the non-healthy label, so their
#   "disease" arm is not disease).
# FIRST SECONDARY (Q3): does the arm difference differ between lymphoma and reactive nodes
#   (mean of FL, DLBCL, cHL minus reactive), and between FL, DLBCL and cHL (arm x diagnosis)?
#   Contrasts in the SAME limma fit.
# SENSITIVITY (plan doc): (a) Q1 with >= 2 usable tiles per arm, (b) depth difference
#   between the arms as a covariate.
# Report positive-control markers first, then the hit list.
#
# Model: limma on the per-requisition arm differences (script 04), diagnosis as the only factor
#   diff ~ 0 + diagnosis
# Each coefficient is the mean arm difference of one diagnosis = a paired test. Plate, age and
# sex are the same for both arms of a requisition and cancel in the difference. All
# requisitions get equal weight, whether an arm mean is based on 3 or 5 tiles (no weights;
# decided 8 Dec). Missing differences are left out per protein (no imputation).
# BH-FDR 5% per contrast, over the proteins tested for that contrast. No fold-change cutoff.

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

req      <- read_rds_out("04_requisitions")
arm_diff <- read_rds_out("04_arm_differences")
filters  <- read_rds_out("04_protein_filters")
gene_map <- read_rds_out("01_gene_map")

##### Model and contrasts ####################

make_design <- function(req_set) {
  # One column per diagnosis (no intercept), so each coefficient is that diagnosis' mean
  # arm difference. Column names = diagnosis names (FL, DLBCL, cHL, Reactive).
  d <- model.matrix(~ 0 + diagnosis, data = req_set)
  colnames(d) <- levels(droplevels(req_set$diagnosis))
  d
}

contrast_list <- c(
  # Q1: primary
  Overall_lymphoma = "(FL + DLBCL + cHL)/3",
  FL               = "FL",
  DLBCL            = "DLBCL",
  cHL              = "cHL",
  # Q1: control, reported separately
  Reactive         = "Reactive",
  # Q3: first secondary
  Lymphoma_vs_Reactive = "(FL + DLBCL + cHL)/3 - Reactive",
  FL_vs_DLBCL      = "FL - DLBCL",
  FL_vs_cHL        = "FL - cHL",
  DLBCL_vs_cHL     = "DLBCL - cHL"
)
# Which protein set each contrast is tested on (script 04):
uses_reactive <- c("Reactive", "Lymphoma_vs_Reactive")

run_Q1 <- function(req_set, filt, extra_covariate = NULL) {
  # Fits the model on the proteins that pass the lymphoma filter and returns one tidy table
  # per contrast. extra_covariate: name of a column in req_set added to the design
  # (used for the depth sensitivity analysis).
  y <- arm_diff[filt$protein_group[filt$tested_lymphoma], req_set$slide, drop = FALSE]
  design <- make_design(req_set)
  if (!is.null(extra_covariate)) {
    # Centred and in units of 1,000 protein groups, so the diagnosis coefficients stay the
    # mean arm difference at the average depth difference.
    design <- cbind(design, depth = (req_set[[extra_covariate]] - mean(req_set[[extra_covariate]])) / 1000)
  }
  cm <- makeContrasts(contrasts = unname(contrast_list), levels = design)
  colnames(cm) <- names(contrast_list)
  fit <- fit_limma(y, design, cm)

  tables <- lapply(names(contrast_list), function(k) {
    prot <- if (k %in% uses_reactive) filt$protein_group[filt$tested_reactive] else rownames(y)
    tidy_toptable(fit, coef = k, proteins = prot, gene_map = gene_map)
  })
  names(tables) <- names(contrast_list)

  # Arm x diagnosis among the lymphomas: one F-test over FL - DLBCL and FL - cHL (two
  # independent contrasts span all three pairwise differences).
  f_tab <- topTable(fit, coef = c("FL_vs_DLBCL", "FL_vs_cHL"), number = Inf, sort.by = "F") %>%
    rownames_to_column("protein_group") %>%
    select(protein_group, F, P.Value, adj.P.Val) %>%
    mutate(significant = adj.P.Val < fdr_level) %>%
    left_join(gene_map, by = "protein_group")

  list(fit = fit, tables = tables, arm_x_diagnosis_F = f_tab, n_req = table(req_set$diagnosis))
}

##### Primary analysis (Q1) + Q3 ####################

req_Q1 <- req %>% filter(in_Q1) %>% mutate(diagnosis = droplevels(diagnosis))
cat("Requisitions in the primary analysis:\n"); print(table(req_Q1$diagnosis))
cat("Lymphomas (expected 98 minus those with < 3 usable tiles in an arm):",
    sum(req_Q1$diagnosis %in% lymphomas), "\n")

res <- run_Q1(req_Q1, filters$Q1)

summary_counts <- map_dfr(res$tables, function(t)
  tibble(proteins_tested = nrow(t),
         significant = sum(t$significant),
         up_in_disease = sum(t$significant & t$logFC > 0),
         down_in_disease = sum(t$significant & t$logFC < 0)), .id = "contrast") %>%
  bind_rows(tibble(contrast = "Arm x diagnosis (F, FL/DLBCL/cHL)",
                   proteins_tested = nrow(res$arm_x_diagnosis_F),
                   significant = sum(res$arm_x_diagnosis_F$significant)))
print(summary_counts)

##### Positive controls first ####################

# Before reading the hit list: do the expected markers move the expected way? If they do not,
# look for a problem in the pipeline first (analysis guide A8).
pc <- map_dfr(c("FL", "DLBCL", "cHL", "Reactive"), function(k)
  res$tables[[k]] %>% filter(gene %in% positive_controls$gene)) %>%
  select(gene, contrast, logFC, CI.L, CI.R, adj.P.Val) %>%
  left_join(positive_controls, by = "gene") %>%
  arrange(match(gene, positive_controls$gene), contrast)
cat("\nPositive-control markers (arm difference per diagnosis):\n"); print(as_tibble(pc), n = Inf)
missing_pc <- setdiff(positive_controls$gene, pc$gene)
if (length(missing_pc)) cat("Markers not tested (not quantified or < 70% rule):", paste(missing_pc, collapse = ", "), "\n")

# One point per requisition (not only bars; analysis guide A12).
pc_rows <- gene_map %>% filter(gene %in% positive_controls$gene, protein_group %in% rownames(arm_diff))
pc_points <- as_tibble(arm_diff[pc_rows$protein_group, req_Q1$slide, drop = FALSE], rownames = "protein_group") %>%
  pivot_longer(-protein_group, names_to = "slide", values_to = "diff") %>%
  left_join(pc_rows, by = "protein_group") %>%
  left_join(req_Q1 %>% select(slide, diagnosis), by = "slide") %>%
  filter(!is.na(diff)) %>%
  mutate(gene = factor(gene, levels = positive_controls$gene))
p_pc <- ggplot(pc_points, aes(diagnosis, diff, colour = diagnosis)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  geom_jitter(width = 0.15, size = 0.8, alpha = 0.7) +
  stat_summary(fun = mean, geom = "crossbar", width = 0.5, colour = "black", linewidth = 0.3) +
  facet_wrap(~ gene, scales = "free_y") +
  scale_colour_manual(values = diagnosis_colours, guide = "none") +
  labs(x = NULL, y = "Arm difference, log2 (disease - healthy-like)",
       title = "Positive-control markers", caption = "One point per requisition; bar = mean") +
  ms_theme
save_plot(p_pc, "05_positive_controls", width = 10, height = 7)

##### Volcano plots ####################

for (k in c("Overall_lymphoma", "FL", "DLBCL", "cHL", "Reactive")) {
  save_plot(volcano(res$tables[[k]], paste0("Disease vs healthy-like arm: ", k)),
            paste0("05_volcano_", k), width = 6, height = 6)
}
save_plot(volcano(res$tables$Lymphoma_vs_Reactive, "Arm difference: lymphoma vs reactive") +
            labs(x = "log2 (lymphoma arm difference - reactive arm difference)"),
          "05_volcano_Lymphoma_vs_Reactive", width = 6, height = 6)

##### Sensitivity (a): >= 2 usable tiles per arm ####################

req_sens <- req %>% filter(in_Q1_sens) %>% mutate(diagnosis = droplevels(diagnosis))
res_sens <- run_Q1(req_sens, filters$Q1_sens)

compare_runs <- function(main, other, k = "Overall_lymphoma") {
  # Overlap of significant proteins and correlation of the fold changes (plan doc).
  a <- main$tables[[k]]; b <- other$tables[[k]]
  both <- inner_join(select(a, protein_group, logFC_main = logFC, sig_main = significant),
                     select(b, protein_group, logFC_other = logFC, sig_other = significant),
                     by = "protein_group")
  tibble(contrast = k,
         sig_main = sum(a$significant), sig_other = sum(b$significant),
         sig_both = sum(both$sig_main & both$sig_other),
         proteins_in_both = nrow(both),
         cor_logFC = cor(both$logFC_main, both$logFC_other))
}
sens_a <- map_dfr(c("Overall_lymphoma", "FL", "DLBCL", "cHL", "Reactive"),
                  ~ compare_runs(res, res_sens, .x)) %>%
  mutate(analysis = "(a) >= 2 usable tiles per arm", .before = 1)

##### Sensitivity (b): depth difference as covariate ####################

# Healthy-like tiles detect fewer proteins (e.g. DLBCL median 4,604 vs 5,529). If part of an
# "arm difference" is only depth, adjusting for the arm difference in protein groups per run
# should shrink it.
res_depth <- run_Q1(req_Q1, filters$Q1, extra_covariate = "depth_diff")
sens_b <- map_dfr(c("Overall_lymphoma", "FL", "DLBCL", "cHL", "Reactive"),
                  ~ compare_runs(res, res_depth, .x)) %>%
  mutate(analysis = "(b) depth difference as covariate", .before = 1)

sensitivity <- bind_rows(sens_a, sens_b)
print(sensitivity)

##### Save ####################

# One sheet per contrast (Supplementary table): estimate, 95% CI, p, BH-adjusted p.
out_cols <- c("protein_group", "gene", "description", "logFC", "CI.L", "CI.R",
              "AveExpr", "t", "P.Value", "adj.P.Val", "significant")
write_xlsx(c(list(summary = summary_counts, positive_controls = pc),
             map(res$tables, ~ select(.x, any_of(out_cols))),
             list(arm_x_diagnosis_F = res$arm_x_diagnosis_F, sensitivity = sensitivity)),
           file.path(output_dir, "tables", "Q1_Q3_differential_abundance.xlsx"))
save_rds_out(list(main = res, sens_2tiles = res_sens, sens_depth = res_depth), "05_Q1_Q3_results")
