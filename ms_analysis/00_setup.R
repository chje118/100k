##### Description ####################

# 100k DVP1 lymphoma – MS analysis
# 00_setup.R: settings shared by all scripts (paths, decided thresholds, packages,
# plotting theme, small helper functions). Every other script starts with
# source("00_setup.R"), so a threshold is changed in ONE place only.
#
# Run order (each script reads the .rds files the previous one saved in output/):
#   01_data_preprocessing.R          matrix + sample annotation -> usable tiles (log2)
#   02_qc_protein_ids.R              IDs per run, sample flow, sex check
#   03_PCA.R                         PCA (Perseus imputation, visualisation only)
#   04_requisition_arm_means.R       one mean per requisition and arm, arm differences
#   05_differential_abundance_Q1_Q3.R  primary Q1 + secondary Q3 (limma), sensitivity
#   06_disease_arm_Q2.R              secondary Q2: FL vs DLBCL vs cHL, disease arm
#   07_on_off_proteins.R             proteins found in one arm only (descriptive)
#   08_pathways_exploratory.R        optional, "only if time" (plan doc)
#
# Built on 9 Dec 2026 from:
#   - the "Decided" list in the plan doc (Lymphoma paper – plan and to-do),
#   - Statistical analysis + Data processing in 100k_lymphoma_results_v20.docx,
#   - Lymphoma analysis guide.docx (A3–A8),
#   - the Max Planck scripts (Documents/Max_Planck_april_2026/01–06_*.R):
#     file layout, 70% valid-value idea, Perseus imputation for PCA, limma + volcano.
#
# The script folder is the working directory (open ms_analysis.Rproj in RStudio,
# or setwd() to this folder). Input files go in data/, results are written to output/.

##### Package Setup ####################

# CRAN: tidyverse, data.table, readxl, writexl, ggrepel, FactoMineR
# Bioconductor: limma  (BiocManager::install("limma"))
# Only for 08 (optional): fgsea, msigdbr

suppressPackageStartupMessages({
  library(tidyverse)   # dplyr, tidyr, ggplot2, readr, stringr, purrr, tibble
  library(data.table)  # fread(): fast reading of the large DIA-NN matrix
  library(readxl)      # read the QC workbook
  library(writexl)     # write supplementary tables as .xlsx
  library(limma)       # moderated t-tests (lmFit, contrasts.fit, eBayes, topTable)
  library(ggrepel)     # non-overlapping labels in volcano plots
})

options(stringsAsFactors = FALSE)
set.seed(42)  # only used by the Perseus imputation in 03_PCA.R

##### Paths ####################

data_dir   <- "data"
output_dir <- "output"
dir.create(output_dir, showWarnings = FALSE)
dir.create(file.path(output_dir, "figures"), showWarnings = FALSE)
dir.create(file.path(output_dir, "tables"),  showWarnings = FALSE)

# DIA-NN 2.7.0 protein-group matrix (1% FDR, QuantUMS, RT-dependent normalisation,
# cRAP excluded from quantification). Linear scale, empty cell = not detected.
# Use the report that includes the redo plate L5 (all plates processed together,
# same locked setup; plan doc, 14 Dec).
path_pg_matrix <- file.path(data_dir, "report.pg_matrix.tsv")

# One row per well with your manual QC decisions ("Wells" sheet).
# Copy of DVP1_lymphomas/lymphoma_well_QC_final_after_rescan.xlsx
path_qc_xlsx <- file.path(data_dir, "lymphoma_well_QC_final_after_rescan.xlsx")

# Well assignment sheet of the redo plate L5 (same columns as
# 100k_DVP1_lymphoma_well_assignment_P1.xlsx). Its wells are not in the QC workbook,
# because that workbook was built on 3 Dec, before L5.
path_l5_sheet <- file.path(data_dir, "100k_DVP1_lymphoma_well_assignment_L5.xlsx")

# Clinical covariates, one row per requisition: columns slide (PR86_xxxx), age (years),
# sex ("F"/"M"). Same source as Table 2 of the paper. Needed for 02 (sex check) and 06.
path_clinical <- file.path(data_dir, "clinical.csv")

##### Decided thresholds ####################

# Depth cutoff (rule fixed 16 Nov 2026, field standard for DVP, Rosenberger et al. 2023):
# a tile is usable if it has >= 2,737 protein groups (median 5,342 - 1.5 x SD 1,737 of all
# cut samples in run 2). Kept as a fixed number, as written in the plan doc ("tile usable
# at >= 2,737 protein groups", 8 Dec), rather than recomputed on the new report.
# 01 prints what median - 1.5 SD would be on the new report, so you can see if it moved.
depth_cutoff_pg <- 2737

# Requisition inclusion (missing-value rule, fixed 8 Dec 2026, before any MS analysis):
min_tiles_per_arm      <- 3  # Q1 and Q3: >= 3 usable tiles in EACH arm
min_tiles_per_arm_sens <- 2  # sensitivity analysis: Q1 rerun with >= 2 usable tiles per arm
min_tiles_disease_arm  <- 3  # Q2 (disease arm only): >= 3 usable disease-arm tiles

# An arm mean exists only if the protein is quantified in >= 2 usable tiles of that arm.
min_tiles_for_arm_mean <- 2

# A protein is tested if its arm difference exists in >= 70% of requisitions in each of
# FL, DLBCL and cHL (and >= 70% of the reactive nodes for the reactive contrasts).
# 70% = the valid-value convention in the Max Planck scripts (01_data_preprocessing.R).
min_fraction_valid <- 0.70

# On/off proteins (descriptive only): >= 70% of usable tiles in one arm, <= 10% in the other.
onoff_present <- 0.70
onoff_absent  <- 0.10

# Multiple testing: Benjamini–Hochberg, 5% FDR. No fold-change cutoff (analysis guide A6:
# filtering on |log2FC| afterwards distorts the FDR); effect size reported with 95% CI.
fdr_level <- 0.05

# eBayes(robust = TRUE) was suggested in the analysis guide (A6) but is NOT in the decided
# list or the paper ("limma, moderated t-test"). Default limma is used. Set to TRUE only
# if you decide so, and then add it to the Methods.
ebayes_robust <- FALSE

# Perseus imputation, ONLY for PCA (paper, Data processing): per run, normal distribution
# 1.8 SD below the run mean, width 0.3 SD (same numbers as Max Planck 03_PCA.R).
perseus_downshift <- 1.8
perseus_width     <- 0.3

# Diagnosis labels as used in the paper, and the order of the groups in plots/tables.
diagnosis_levels <- c("FL", "DLBCL", "cHL", "Reactive")
lymphomas        <- c("FL", "DLBCL", "cHL")
arm_levels       <- c("healthy", "disease")   # "healthy" = the healthy-like arm

# Positive-control markers, reported BEFORE the hit list (plan doc + analysis guide A8).
positive_controls <- tribble(
  ~gene,      ~expectation,
  "MS4A1",    "CD20, B cells: higher in disease arm of B-cell lymphomas (FL, DLBCL)",
  "CD19",     "B cells: higher in FL and DLBCL",
  "PAX5",     "B cells: higher in FL and DLBCL",
  "BCL2",     "higher in FL",
  "MME",      "CD10, germinal-centre-like tumours (FL, some DLBCL)",
  "BCL6",     "germinal-centre-like tumours",
  "TNFRSF8",  "CD30, Hodgkin/Reed–Sternberg cells: cHL",
  "IRF4",     "MUM1: cHL and non-GC DLBCL",
  "CD3E",     "T cells: mixed / reactive regions",
  "CD68",     "macrophages: mixed / reactive regions",
  "CD163",    "macrophages: mixed / reactive regions"
)

# Y-chromosome proteins for the sample-identity check (analysis guide A2).
y_proteins <- c("RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "UTY", "USP9Y", "ZFY")

##### Plotting scheme ####################

# Same idea as "lisa_theme" in the Max Planck scripts, kept plain.
ms_theme <- theme_bw(base_size = 12) +
  theme(panel.grid = element_blank(),
        strip.background = element_blank(),
        strip.text = element_text(face = "bold"),
        plot.margin = unit(c(0.5, 0.5, 0.5, 0.5), "cm"))

# Colour-blind-safe colours (Okabe–Ito), one per diagnosis and per arm.
diagnosis_colours <- c(FL = "#0072B2", DLBCL = "#D55E00", cHL = "#009E73", Reactive = "#999999")
arm_colours       <- c(healthy = "#56B4E9", disease = "#E69F00")

save_plot <- function(plot, name, width = 7, height = 5) {
  # Saves the same plot as .pdf (for the paper) and .png (for a quick look).
  ggsave(file.path(output_dir, "figures", paste0(name, ".pdf")), plot, width = width, height = height)
  ggsave(file.path(output_dir, "figures", paste0(name, ".png")), plot, width = width, height = height, dpi = 300)
}

##### Helper functions ####################

recode_diagnosis <- function(x) {
  # QC workbook: FL / DLBCL / cHL / "reactive hyperplasia". Well sheets: Danish labels,
  # sometimes with broken "æ" encoding ("follikul√¶rt lymfom"), so matched on word parts.
  # The paper says "Reactive".
  x <- tolower(as.character(x))
  out <- case_when(
    x == "fl"    | grepl("follikul", x)                     ~ "FL",
    x == "dlbcl" | grepl("storcellet|stortcellet", x)       ~ "DLBCL",
    x == "chl"   | grepl("hodgkin", x)                      ~ "cHL",
    grepl("reactive|hyperplasi", x)                         ~ "Reactive",
    TRUE ~ NA_character_)
  factor(out, levels = diagnosis_levels)
}

run_basename <- function(x) {
  # Matrix columns are full Windows paths (J:\100k\...\file.raw). Matching on the file
  # name alone works whether the report was made from E:, G: or J: paths.
  basename(gsub("\\\\", "/", x))
}

fit_limma <- function(y, design, contrasts) {
  # y: proteins x samples (log2, NA allowed: limma leaves missing values out per protein).
  # Returns the eBayes fit with the contrasts applied.
  fit <- lmFit(y, design)
  fit <- contrasts.fit(fit, contrasts)
  eBayes(fit, robust = ebayes_robust)
}

tidy_toptable <- function(fit, coef, proteins = NULL, gene_map = NULL) {
  # topTable for one contrast, with the 95% CI (confint = TRUE). If 'proteins' is given,
  # only those proteins are kept and BH is recomputed within that set, so the FDR is
  # over exactly the proteins tested for this contrast (the 70% rule can differ per contrast).
  tt <- topTable(fit, coef = coef, number = Inf, sort.by = "none", confint = TRUE) %>%
    rownames_to_column("protein_group")
  if (!is.null(proteins)) tt <- filter(tt, protein_group %in% proteins)
  tt <- tt %>%
    filter(!is.na(P.Value)) %>%
    mutate(adj.P.Val = p.adjust(P.Value, method = "BH"),
           significant = adj.P.Val < fdr_level,
           contrast = coef)
  if (!is.null(gene_map)) tt <- left_join(tt, gene_map, by = "protein_group")
  as_tibble(arrange(tt, P.Value))
}

volcano <- function(tt, title, label_n = 15) {
  # Volcano as in Max Planck 04_Differential_Expression.R, but: y = -log10(raw p),
  # significance by BH-FDR only (no fold-change lines, see fdr_level above),
  # labels = the most significant proteins on each side.
  lab <- tt %>% filter(significant) %>% group_by(sign(logFC)) %>%
    slice_min(P.Value, n = label_n) %>% ungroup()
  ggplot(tt, aes(logFC, -log10(P.Value))) +
    geom_point(aes(colour = significant), size = 1, alpha = 0.6) +
    scale_colour_manual(values = c(`FALSE` = "grey70", `TRUE` = "black"), guide = "none") +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50") +
    geom_text_repel(data = lab, aes(label = gene), size = 3, max.overlaps = Inf) +
    labs(title = title,
         subtitle = paste0(sum(tt$significant), " of ", nrow(tt), " proteins at BH-FDR ", fdr_level * 100, "%"),
         x = "log2 fold change (disease - healthy-like)", y = "-log10 p") +
    ms_theme
}

read_rds_out <- function(name) readRDS(file.path(output_dir, paste0(name, ".rds")))
save_rds_out <- function(x, name) saveRDS(x, file.path(output_dir, paste0(name, ".rds")))
