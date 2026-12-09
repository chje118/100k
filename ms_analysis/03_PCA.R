##### Description ####################

# In this script:
# - missing values are imputed (Perseus down-shifted normal) for PCA ONLY
# - PCA of all usable tiles, coloured by arm, diagnosis, plate and depth (global structure,
#   check for plate effects; analysis guide A4)
# - PCA of the disease-arm tiles of FL, DLBCL and cHL (Result 9, second secondary question)
# Imputed values are never used in a test (missing-value rule, 8 Dec 2026).
# Same imputation as Max Planck 03_PCA.R.

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

usable <- read_rds_out("01_usable_tiles")
tiles  <- read_rds_out("01_tiles_log2")

##### Protein filter for PCA ####################

# PCA needs proteins that are quantified in most tiles, otherwise it mostly shows the
# imputed values. Proteins are kept if they are quantified in >= 70% of the usable tiles
# in at least one diagnosis x arm group (analysis guide A3: filter per group, not cohort-wide,
# because healthy-like tiles detect fewer proteins). This filter is for the picture only;
# it was not part of the 8 Dec decisions, so mention it in the figure legend.
groups <- interaction(usable$diagnosis, usable$arm, drop = TRUE)
frac_by_group <- sapply(levels(groups), function(g)
  rowMeans(!is.na(tiles[, groups == g, drop = FALSE])))
keep_pca <- apply(frac_by_group, 1, max) >= min_fraction_valid
cat("Proteins used for PCA:", sum(keep_pca), "of", nrow(tiles), "\n")

##### Imputation (Perseus) ####################

perseus_impute <- function(m) {
  # Column-wise (per tile): missing values are drawn from a normal distribution with
  # mean = tile mean - 1.8 x tile SD and SD = 0.3 x tile SD (Perseus defaults, Tyanova 2016;
  # the same formula as Max Planck 03_PCA.R).
  for (j in seq_len(ncol(m))) {
    x <- m[, j]
    miss <- is.na(x)
    m[miss, j] <- rnorm(sum(miss),
                        mean = mean(x, na.rm = TRUE) - perseus_downshift * sd(x, na.rm = TRUE),
                        sd   = perseus_width * sd(x, na.rm = TRUE))
  }
  m
}

set.seed(42)
tiles_imp <- perseus_impute(tiles[keep_pca, ])
save_rds_out(tiles_imp, "03_tiles_imputed_for_pca")

# Histogram as in Max Planck 03_PCA.R: imputed values should sit at the low end.
imp_check <- tibble(value = as.vector(tiles_imp),
                    imputed = as.vector(is.na(tiles[keep_pca, ])))
p_hist <- ggplot(imp_check, aes(value, fill = imputed)) +
  geom_histogram(bins = 80, position = "identity", alpha = 0.6) +
  scale_fill_manual(values = c(`FALSE` = "grey40", `TRUE` = "#D55E00")) +
  labs(x = "log2 intensity", y = "Values", title = "Measured and imputed values (PCA only)") +
  ms_theme
save_plot(p_hist, "03_imputation_histogram", width = 6, height = 4)

##### PCA helper ####################

run_pca <- function(m, meta) {
  # Proteins are centred and scaled (unit variance), as FactoMineR::PCA does by default
  # in the Max Planck script. prcomp wants samples in rows, so the matrix is transposed.
  pca <- prcomp(t(m), center = TRUE, scale. = TRUE)
  var_expl <- round(100 * pca$sdev^2 / sum(pca$sdev^2), 1)
  scores <- as_tibble(pca$x[, 1:4]) %>% bind_cols(meta)
  list(scores = scores, var = var_expl)
}

pca_plot <- function(res, colour, title, palette = NULL) {
  p <- ggplot(res$scores, aes(PC1, PC2, colour = .data[[colour]])) +
    geom_point(size = 1.2, alpha = 0.7) +
    labs(x = paste0("PC1 (", res$var[1], "%)"), y = paste0("PC2 (", res$var[2], "%)"),
         title = title, colour = NULL) +
    ms_theme
  if (!is.null(palette)) p <- p + scale_colour_manual(values = palette)
  p
}

##### PCA: all usable tiles ####################

pca_all <- run_pca(tiles_imp, usable)
save_plot(pca_plot(pca_all, "arm", "All usable tiles: arm", arm_colours), "03_PCA_all_arm")
save_plot(pca_plot(pca_all, "diagnosis", "All usable tiles: diagnosis", diagnosis_colours), "03_PCA_all_diagnosis")
save_plot(pca_plot(pca_all, "plate", "All usable tiles: plate"), "03_PCA_all_plate")
save_plot(pca_plot(pca_all, "protein_groups", "All usable tiles: protein groups per run") +
            scale_colour_viridis_c(), "03_PCA_all_depth")

# How strongly do the first PCs follow depth? A strong link means PC1 is partly "how much
# was measured", which is why depth is a sensitivity covariate for Q1 (plan doc).
cat("Correlation of PC1 / PC2 with protein groups per run:",
    round(cor(pca_all$scores$PC1, pca_all$scores$protein_groups), 2), "/",
    round(cor(pca_all$scores$PC2, pca_all$scores$protein_groups), 2), "\n")

##### PCA: disease arm, FL vs DLBCL vs cHL (Result 9) ####################

sel <- usable$arm == "disease" & usable$diagnosis %in% lymphomas
meta_dis <- usable[sel, ] %>% mutate(diagnosis = droplevels(diagnosis))
pca_dis <- run_pca(tiles_imp[, sel], meta_dis)
save_plot(pca_plot(pca_dis, "diagnosis", "Disease-arm tiles: FL, DLBCL and cHL", diagnosis_colours),
          "03_PCA_disease_arm_lymphomas")
save_rds_out(list(all = pca_all, disease_arm = pca_dis), "03_pca_results")
