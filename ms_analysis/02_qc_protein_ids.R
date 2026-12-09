##### Description ####################

# In this script (data quality, for the Supplementary):
# - protein groups per run, by diagnosis, arm and plate, with the depth cutoff
# - median protein groups per diagnosis and arm (usable tiles) as a table
# - sample-identity check: Y-chromosome proteins against the recorded sex
# Same role as Max Planck 02_ProteinIDs.R (counts + boxplot).

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

ann      <- read_rds_out("01_well_annotation")
usable   <- read_rds_out("01_usable_tiles")
tiles    <- read_rds_out("01_tiles_log2")
gene_map <- read_rds_out("01_gene_map")

##### Protein groups per run ####################

# All tile samples that were acquired and are used in this analysis (so not the empty
# wells and not the first-run tiles replaced by L5), with and without the cutoff.
tile_samples <- ann %>%
  filter(!is.na(tile_id), in_matrix, status != "replaced by redo plate L5")

p_ids <- ggplot(tile_samples, aes(arm, protein_groups, fill = arm)) +
  geom_boxplot(outlier.shape = NA, alpha = 0.6, width = 0.6) +
  geom_jitter(width = 0.15, size = 0.6, alpha = 0.5) +
  geom_hline(yintercept = depth_cutoff_pg, linetype = "dashed") +
  facet_wrap(~ diagnosis, nrow = 1) +
  scale_fill_manual(values = arm_colours, guide = "none") +
  scale_y_continuous(labels = scales::comma) +
  labs(x = NULL, y = "Protein groups per run",
       title = "Depth per tile",
       caption = paste0("Dashed line: depth cutoff, ", scales::comma(depth_cutoff_pg),
                        " protein groups. n = ", nrow(tile_samples), " tile samples")) +
  ms_theme
save_plot(p_ids, "02_protein_groups_per_run", width = 9, height = 4)

p_plate <- ggplot(tile_samples, aes(plate, protein_groups, fill = arm)) +
  geom_boxplot(outlier.size = 0.5, alpha = 0.6) +
  geom_hline(yintercept = depth_cutoff_pg, linetype = "dashed") +
  scale_fill_manual(values = arm_colours) +
  scale_y_continuous(labels = scales::comma) +
  labs(x = "Plate", y = "Protein groups per run") +
  ms_theme
save_plot(p_plate, "02_protein_groups_per_plate", width = 6, height = 4)

# Numbers for the text (Results: "median of X protein groups per run").
id_table <- tile_samples %>%
  group_by(diagnosis, arm) %>%
  summarise(tile_samples = n(),
            below_cutoff = sum(protein_groups < depth_cutoff_pg),
            usable = sum(usable),
            median_pg_all = median(protein_groups),
            median_pg_usable = median(protein_groups[usable]),
            .groups = "drop")
print(id_table)
cat("Usable tiles:", sum(tile_samples$usable),
    " | median protein groups (usable):", median(tile_samples$protein_groups[tile_samples$usable]),
    " | protein groups in >= 1 usable tile:", nrow(tiles), "\n")
write_xlsx(id_table, file.path(output_dir, "tables", "protein_groups_per_diagnosis_arm.xlsx"))

##### Sample-identity check (sex) ####################

# Analysis guide A2: all tiles of a male requisition should contain Y-chromosome proteins,
# no tile of a female one. A mismatch points to a sample swap. Technical check only; it is
# done before any group comparison and does not use the results.
if (file.exists(path_clinical)) {
  clinical <- readr::read_csv(path_clinical, show_col_types = FALSE)

  y_rows <- gene_map %>% filter(gene %in% y_proteins) %>% pull(protein_group)
  y_rows <- intersect(y_rows, rownames(tiles))
  cat("Y-chromosome proteins quantified:", length(y_rows), "\n")

  sex_check <- usable %>%
    mutate(n_y_detected = colSums(!is.na(tiles[y_rows, sample_id, drop = FALSE]))) %>%
    group_by(slide, diagnosis) %>%
    summarise(tiles = n(),
              tiles_with_y = sum(n_y_detected > 0),
              .groups = "drop") %>%
    left_join(clinical %>% select(slide, sex), by = "slide") %>%
    mutate(y_call = ifelse(tiles_with_y / tiles >= 0.5, "M", "F"),
           match = y_call == sex)
  cat("Requisitions where the Y-protein call does not match the recorded sex:\n")
  print(filter(sex_check, !match))
  write_xlsx(sex_check, file.path(output_dir, "tables", "sex_check.xlsx"))
} else {
  message("clinical.csv not found: sex check skipped")
}
