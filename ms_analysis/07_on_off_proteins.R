##### Description ####################

# In this script (descriptive only, no test; decided 8 Dec 2026):
# Proteins quantified in >= 70% of the usable tiles of one arm and in <= 10% of the other.
# Such proteins cannot get an arm difference under the missing-value rule (an arm mean needs
# >= 2 tiles), but "found in one arm, absent in the other" is a finding in itself
# (analysis guide A5). Listed in one Supplementary table, per diagnosis and for the three
# lymphomas pooled. Same tiles as the primary analysis (requisitions in Q1).

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

usable   <- read_rds_out("01_usable_tiles")
tiles    <- read_rds_out("01_tiles_log2")
req      <- read_rds_out("04_requisitions")
gene_map <- read_rds_out("01_gene_map")

tiles_Q1 <- usable %>% filter(slide %in% req$slide[req$in_Q1])

##### Detection per arm ####################

on_off <- function(tile_set, label) {
  # Fraction of usable tiles with the protein quantified, per arm.
  f_h <- rowMeans(!is.na(tiles[, tile_set$sample_id[tile_set$arm == "healthy"], drop = FALSE]))
  f_d <- rowMeans(!is.na(tiles[, tile_set$sample_id[tile_set$arm == "disease"], drop = FALSE]))
  tibble(protein_group = rownames(tiles), group = label,
         frac_disease = f_d, frac_healthy = f_h,
         n_tiles_disease = sum(tile_set$arm == "disease"),
         n_tiles_healthy = sum(tile_set$arm == "healthy")) %>%
    mutate(pattern = case_when(
      frac_disease >= onoff_present & frac_healthy <= onoff_absent ~ "on in disease arm",
      frac_healthy >= onoff_present & frac_disease <= onoff_absent ~ "on in healthy-like arm",
      TRUE ~ NA_character_)) %>%
    filter(!is.na(pattern))
}

onoff_tab <- bind_rows(
  on_off(filter(tiles_Q1, diagnosis %in% lymphomas), "Lymphomas (FL, DLBCL, cHL)"),
  map_dfr(diagnosis_levels, ~ on_off(filter(tiles_Q1, diagnosis == .x), .x))) %>%
  left_join(gene_map, by = "protein_group") %>%
  arrange(group, pattern, desc(abs(frac_disease - frac_healthy)))

print(count(onoff_tab, group, pattern))
write_xlsx(onoff_tab, file.path(output_dir, "tables", "on_off_proteins.xlsx"))
save_rds_out(onoff_tab, "07_on_off_proteins")
