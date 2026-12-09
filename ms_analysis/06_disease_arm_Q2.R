##### Description ####################

# In this script (SECOND SECONDARY question, Q2; Result 9):
# Do the disease-arm proteomes differ between FL, DLBCL and cHL?
# - Unit: one disease-arm mean per requisition (script 04); requisitions with >= 3 usable
#   disease-arm tiles, whatever the healthy-like arm. This includes PR86_0073, PR86_0061 and
#   PR86_0017, which could not be re-sampled and have too few healthy-like tiles for Q1.
# - This is a comparison BETWEEN requisitions, so plate, age and sex do not cancel:
#   model  disease_mean ~ 0 + diagnosis + plate + age + sex   (paper, Statistical analysis)
#   Plate is a covariate in the model; no ComBat or other batch correction of the data
#   before testing (analysis guide A4).
# - Contrasts: FL vs DLBCL, FL vs cHL, DLBCL vs cHL, plus one F-test for any difference.
# - Protein filter: disease-arm mean available in >= 70% of requisitions in each of FL, DLBCL
#   and cHL (same 70% rule as for Q1). No imputation.
# - Sensitivity: the same model without age. Age and diagnosis overlap strongly in this
#   cohort (all FL and DLBCL >= 40 years, cHL partly < 40; Table 2), so an age-adjusted
#   difference between cHL and the B-cell lymphomas has little information left.
#   Decided 9 Dec 2026, before any MS analysis: age is in the MAIN model (as in the paper's
#   Statistical analysis); the model without age is the sensitivity analysis.

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

req          <- read_rds_out("04_requisitions")
disease_mean <- read_rds_out("04_disease_arm_means")
filters      <- read_rds_out("04_protein_filters")
gene_map     <- read_rds_out("01_gene_map")

if (!file.exists(path_clinical)) stop("Q2 needs age and sex: put clinical.csv (slide, age, sex) in data/")
clinical <- readr::read_csv(path_clinical, show_col_types = FALSE)

##### Requisitions and covariates ####################

req_Q2 <- req %>%
  filter(in_Q2) %>%
  left_join(clinical %>% select(slide, age, sex), by = "slide") %>%
  mutate(diagnosis = droplevels(diagnosis),
         plate = droplevels(factor(plate)),
         sex = factor(sex),
         age10 = (age - mean(age, na.rm = TRUE)) / 10)   # centred, per 10 years
stopifnot(!anyNA(req_Q2$age), !anyNA(req_Q2$sex))
cat("Requisitions in Q2:\n"); print(table(req_Q2$diagnosis, req_Q2$plate))

y <- disease_mean[filters$Q2$protein_group[filters$Q2$tested], req_Q2$slide, drop = FALSE]
cat("Proteins tested:", nrow(y), "\n")

##### Model ####################

run_Q2 <- function(formula) {
  design <- model.matrix(formula, data = req_Q2)
  colnames(design) <- sub("^diagnosis", "", colnames(design))
  cm <- makeContrasts(FL_vs_DLBCL = FL - DLBCL,
                      FL_vs_cHL = FL - cHL,
                      DLBCL_vs_cHL = DLBCL - cHL,
                      levels = design)
  fit <- fit_limma(y, design, cm)
  tables <- map(colnames(cm), ~ tidy_toptable(fit, .x, gene_map = gene_map)) %>% set_names(colnames(cm))
  f_tab <- topTable(fit, coef = colnames(cm)[1:2], number = Inf, sort.by = "F") %>%
    rownames_to_column("protein_group") %>%
    select(protein_group, F, P.Value, adj.P.Val) %>%
    mutate(significant = adj.P.Val < fdr_level) %>%
    left_join(gene_map, by = "protein_group")
  list(fit = fit, tables = tables, any_difference_F = f_tab)
}

res_main   <- run_Q2(~ 0 + diagnosis + plate + age10 + sex)
res_no_age <- run_Q2(~ 0 + diagnosis + plate + sex)

summary_Q2 <- map_dfr(list(main = res_main, without_age = res_no_age), function(r)
  map_dfr(c(r$tables, list(any_difference_F = r$any_difference_F)),
          ~ tibble(proteins_tested = nrow(.x), significant = sum(.x$significant)),
          .id = "contrast"), .id = "model")
print(summary_Q2)

##### Figures ####################

for (k in names(res_main$tables)) {
  save_plot(volcano(res_main$tables[[k]], paste0("Disease arm: ", gsub("_", " ", k))) +
              labs(x = paste0("log2 fold change (", sub("_vs_", " - ", k), ")")),
            paste0("06_volcano_", k), width = 6, height = 6)
}

# Heatmap-style overview of the top proteins by F-test: requisition means, centred per
# protein, ordered by diagnosis. ggplot tile plot, so no extra package is needed.
top <- res_main$any_difference_F %>% filter(significant) %>% slice_min(P.Value, n = 50)
if (nrow(top) > 1) {
  hm <- as_tibble(y[top$protein_group, ] - rowMeans(y[top$protein_group, ], na.rm = TRUE),
                  rownames = "protein_group") %>%
    pivot_longer(-protein_group, names_to = "slide", values_to = "z") %>%
    left_join(top %>% select(protein_group, gene), by = "protein_group") %>%
    left_join(req_Q2 %>% select(slide, diagnosis), by = "slide") %>%
    mutate(slide = factor(slide, levels = req_Q2$slide[order(req_Q2$diagnosis)]),
           gene = factor(gene, levels = rev(top$gene)))
  p_hm <- ggplot(hm, aes(slide, gene, fill = z)) +
    geom_tile() +
    facet_grid(~ diagnosis, scales = "free_x", space = "free_x") +
    scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", na.value = "grey90",
                         limits = c(-3, 3), oob = scales::squish, name = "log2,\ncentred") +
    labs(x = "Requisition (disease-arm mean)", y = NULL,
         title = "Top 50 proteins differing between FL, DLBCL and cHL (F-test)") +
    ms_theme + theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())
  save_plot(p_hm, "06_heatmap_top50", width = 9, height = 8)
}

##### Save ####################

out_cols <- c("protein_group", "gene", "description", "logFC", "CI.L", "CI.R",
              "AveExpr", "t", "P.Value", "adj.P.Val", "significant")
write_xlsx(c(list(summary = summary_Q2),
             map(res_main$tables, ~ select(.x, any_of(out_cols))),
             list(any_difference_F = res_main$any_difference_F)),
           file.path(output_dir, "tables", "Q2_disease_arm_between_diagnoses.xlsx"))
save_rds_out(list(main = res_main, without_age = res_no_age, requisitions = req_Q2), "06_Q2_results")
