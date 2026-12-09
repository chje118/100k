##### Description ####################

# In this script:
# - the DIA-NN protein-group matrix is read and log2-transformed
# - every run is matched to its well (plate, requisition, diagnosis, arm, tile)
# - each tile is marked usable or not, with the reason (sample flow for the Supplementary)
# - the redo plate L5 replaces the first-run tiles of the re-sampled requisitions
# Saved for the next scripts: tile annotation, log2 matrix of usable tiles, protein info.
#
# Same role as Max Planck 01_data_preprocessing.R, but WITHOUT the 70% filter here:
# in this study the filter is applied to the arm differences per requisition (script 04),
# not to tiles (decided 8 Dec 2026).

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

##### Load protein-group matrix ####################

pg <- data.table::fread(path_pg_matrix,
                        sep = "\t",
                        header = TRUE,
                        na.strings = c("", "NA", "Filtered"),
                        integer64 = "numeric",
                        data.table = FALSE,
                        check.names = FALSE)

# The first columns describe the protein group (Protein.Group, Protein.Names, Genes,
# First.Protein.Description, N.Sequences, N.Proteotypic.Sequences); every other column
# is one run, named by the full raw-file path.
run_cols <- grep("\\.raw$", colnames(pg), value = TRUE, ignore.case = TRUE)
info_cols <- setdiff(colnames(pg), run_cols)
cat("Protein groups in report:", nrow(pg), " | runs:", length(run_cols), "\n")

# Contaminants: cRAP proteins were already excluded from quantification in DIA-NN
# (--cont-quant-exclude cRAP-), so they should not be here. Removed anyway, to be safe.
is_crap <- grepl("cRAP-", pg$Protein.Group)
cat("cRAP protein groups removed:", sum(is_crap), "\n")
pg <- pg[!is_crap, ]

# Protein information kept for labels and tables (gene names are used in all plots).
gene_map <- pg %>%
  transmute(protein_group = Protein.Group,
            gene = ifelse(is.na(Genes) | Genes == "", Protein.Group, Genes),
            description = First.Protein.Description)

# Log2 on intensities (linear QuantUMS quantities). Zero or negative values cannot be
# logged; they are set to missing, like "not detected" (same as the SDU exercise:
# is.finite() check after log2).
mat <- as.matrix(pg[, run_cols])
rownames(mat) <- pg$Protein.Group
mat[mat <= 0] <- NA
mat_log2 <- log2(mat)
colnames(mat_log2) <- run_basename(colnames(mat_log2))  # match on file name only
rm(mat)

##### Depth per run ####################

# Number of protein groups per run, used for the depth cutoff. The cutoff (2,737) was set
# on Proteins.Identified in report.stats.tsv, so that file is used when it is in data/;
# otherwise the number of quantified protein groups in the matrix is used (nearly the same).
path_stats <- file.path(data_dir, "report.stats.tsv")
if (file.exists(path_stats)) {
  stats <- data.table::fread(path_stats, data.table = FALSE) %>%
    transmute(raw_file = run_basename(File.Name), protein_groups = Proteins.Identified)
  cat("Depth taken from report.stats.tsv (Proteins.Identified)\n")
} else {
  stats <- tibble(raw_file = colnames(mat_log2),
                  protein_groups = colSums(!is.na(mat_log2)))
  cat("report.stats.tsv not found: depth = quantified protein groups per run in the matrix\n")
}

##### Sample annotation: plates P1–P4 (QC workbook) ####################

wells <- readxl::read_excel(path_qc_xlsx, sheet = "Wells")

ann_p14 <- wells %>%
  transmute(plate        = Plate,
            well         = `Well (384)`,
            slide        = Slide,                 # requisition ID (PR86_xxxx) = independent unit
            patient      = as.character(Patient),
            diagnosis    = recode_diagnosis(Diagnosis),
            arm          = factor(Arm, levels = arm_levels),
            tile_id      = `Tile ID`,
            cut_verdict  = `Cut verdict`,
            lab_note     = `Lab note`,
            my_decision  = `My decision`,
            redo_patient = !is.na(`Redo (patient)`) & `Redo (patient)` == "redo patient",
            raw_file     = `Raw file`)

# Requisitions re-sampled on L5. Their first-run tiles are replaced by the L5 tiles (the redo
# rule re-did a requisition as a whole, both arms, so both arms stay on one plate; 2 Dec).
# The 3 requisitions that could NOT be re-sampled (PR86_0073, PR86_0061, PR86_0017; 9 Dec)
# are no longer marked "redo patient" in the after-rescan workbook: they keep their first-run
# tiles and, with 0–2 usable healthy-like tiles, enter only the disease-arm analysis (06).
redo_slides <- unique(ann_p14$slide[ann_p14$redo_patient])
cat("Requisitions replaced by L5:", length(redo_slides), "(expected 26)\n")

##### Sample annotation: redo plate L5 ####################

if (file.exists(path_l5_sheet)) {
  l5 <- readxl::read_excel(path_l5_sheet)
  # Diagnosis comes from the L5 sheet itself (Danish label, recoded). The QC workbook cannot be
  # used for this: PR86_0040 (FL, all 10 wells never acquired) has no diagnosis there.
  # Patient number is taken from the first-run annotation of the same requisition.
  pat_by_slide <- ann_p14 %>% filter(!is.na(slide), !is.na(patient)) %>% distinct(slide, patient)
  ann_l5 <- l5 %>%
    transmute(plate       = "L5",
              well        = plate_well,
              slide       = table_id,
              diagnosis   = recode_diagnosis(diagnose),
              arm         = factor(arm, levels = arm_levels),
              tile_id     = tile_id,
              cut_verdict = ifelse(is.na(tile_id), "not cut (no tile / shape)", "cut"),
              lab_note    = NA_character_,
              # No manual QC decisions for L5 yet: every cut L5 tile counts as "keep" and is
              # judged by the depth cutoff only. Add a column my_decision to the L5 sheet if
              # you make manual decisions (same words as in the QC workbook).
              my_decision = if ("my_decision" %in% names(l5)) l5$my_decision else "keep",
              redo_patient = FALSE) %>%
    left_join(pat_by_slide, by = "slide")
  if (anyNA(ann_l5$diagnosis)) stop("L5 sheet: diagnosis not recognised for ",
                                    paste(unique(ann_l5$slide[is.na(ann_l5$diagnosis)]), collapse = ", "))
  # Raw files of L5: the file name holds plate and well, e.g. ..._L5_posb2_q4_1.raw
  # (P1–P4 follow ..._P1_posb2_q4_1.raw; all 1,177 first-run files match this pattern).
  l5_files <- tibble(raw_file = colnames(mat_log2)) %>%
    mutate(m = str_match(raw_file, regex("_(?:L|P)5_pos([a-p][0-9]+)_", ignore_case = TRUE))[, 2]) %>%
    filter(!is.na(m)) %>%
    transmute(raw_file, well = toupper(m))
  ann_l5 <- left_join(ann_l5, l5_files, by = "well")
  cat("L5 wells in sheet:", nrow(ann_l5), " | with a raw file:", sum(!is.na(ann_l5$raw_file)), "\n")
} else {
  warning("L5 well sheet not found (", path_l5_sheet, "): running on plates P1–P4 only. ",
          "The 26 re-sampled requisitions are then excluded (their first-run tiles are not used).")
  ann_l5 <- NULL
}

ann <- bind_rows(ann_p14, ann_l5) %>%
  left_join(stats, by = "raw_file") %>%
  mutate(plate = factor(plate),
         in_matrix = raw_file %in% colnames(mat_log2))

##### Usable tiles: one reason per well ####################

# Each well gets the FIRST reason that applies, in this order, so that the reasons add up
# to the sample-flow diagram (1,188 wells -> ... -> usable tiles).
ann <- ann %>%
  mutate(status = case_when(
    is.na(slide) | is.na(arm)              ~ "not a sample: no requisition (P1 O16–O23)",
    is.na(tile_id)                         ~ "not a sample: no tile selected (empty well)",
    plate != "L5" & slide %in% redo_slides ~ "replaced by redo plate L5",
    !in_matrix                             ~ "cut, no raw file",
    protein_groups < depth_cutoff_pg       ~ "below depth cutoff (< 2,737 protein groups)",
    !my_decision %in% c("keep", "keep (sensitivity check)") ~ "excluded in manual QC",
    TRUE                                   ~ "usable"),
    usable = status == "usable",
    # Tiles you kept but marked for a sensitivity check (P2 spill etc.).
    sensitivity_flag = my_decision == "keep (sensitivity check)" | !is.na(lab_note))

flow <- ann %>% count(plate, status) %>%
  pivot_wider(names_from = plate, values_from = n, values_fill = 0) %>%
  mutate(total = rowSums(across(where(is.numeric))))
print(flow)
write_xlsx(flow, file.path(output_dir, "tables", "sample_flow.xlsx"))

# How the depth cutoff would look on THIS report (information only; the fixed 2,737 is used).
cut_samples <- ann %>% filter(!is.na(tile_id), in_matrix, !(plate != "L5" & slide %in% redo_slides))
cat(sprintf("On this report: median %.0f, SD %.0f, median - 1.5 SD = %.0f protein groups (fixed cutoff: %d)\n",
            median(cut_samples$protein_groups), sd(cut_samples$protein_groups),
            median(cut_samples$protein_groups) - 1.5 * sd(cut_samples$protein_groups), depth_cutoff_pg))

# Usable tiles per requisition and arm: decides which requisitions enter which analysis.
tiles_per_arm <- ann %>% filter(usable) %>%
  count(slide, diagnosis, arm) %>%
  pivot_wider(names_from = arm, values_from = n, values_fill = 0, names_prefix = "n_")
for (a in c("n_healthy", "n_disease")) if (!a %in% names(tiles_per_arm)) tiles_per_arm[[a]] <- 0L
cat("\nRequisitions with >= 3 usable tiles in each arm (Q1):\n")
print(tiles_per_arm %>% filter(n_healthy >= min_tiles_per_arm, n_disease >= min_tiles_per_arm) %>% count(diagnosis))

##### Log2 matrix of usable tiles ####################

usable <- ann %>% filter(usable) %>% mutate(sample_id = raw_file)
tiles_log2 <- mat_log2[, usable$sample_id, drop = FALSE]

# Proteins never quantified in any usable tile carry no information.
tiles_log2 <- tiles_log2[rowSums(!is.na(tiles_log2)) > 0, , drop = FALSE]
cat("Usable tiles:", ncol(tiles_log2), " | protein groups quantified in >= 1 usable tile:", nrow(tiles_log2), "\n")

##### Save ####################

save_rds_out(ann,           "01_well_annotation")      # every well, with status
save_rds_out(usable,        "01_usable_tiles")         # annotation of usable tiles only
save_rds_out(tiles_log2,    "01_tiles_log2")           # proteins x usable tiles, log2, NA = not detected
save_rds_out(tiles_per_arm, "01_tiles_per_arm")
save_rds_out(gene_map,      "01_gene_map")
