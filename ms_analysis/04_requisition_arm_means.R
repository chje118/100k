##### Description ####################

# In this script (tile handling, decided 4 Dec 2026; missing-value rule, decided 8 Dec 2026):
# 1. One mean per requisition and arm: the mean of the log2 values over the usable tiles of
#    that arm. Tiles are repeated measurements of one requisition, not independent samples
#    (pseudoreplication; analysis guide A0/A6). Each requisition counts once.
# 2. An arm mean exists only if the protein is quantified in >= 2 usable tiles of that arm;
#    the mean is over the tiles where it was quantified (no imputation).
# 3. Arm difference per requisition = disease mean - healthy-like mean.
# 4. Which requisitions enter which analysis:
#      Q1 + Q3 (main):        >= 3 usable tiles in EACH arm
#      Q1 sensitivity:        >= 2 usable tiles in each arm
#      Q2 (disease arm only): >= 3 usable disease-arm tiles, whatever the healthy-like arm
# 5. Which proteins are tested: arm difference available in >= 70% of requisitions in each of
#    FL, DLBCL and cHL; for the reactive contrasts also in >= 70% of the reactive nodes.
#    (Max Planck convention: 70% valid values per group.)

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")

usable        <- read_rds_out("01_usable_tiles")
tiles         <- read_rds_out("01_tiles_log2")
tiles_per_arm <- read_rds_out("01_tiles_per_arm")

##### Arm means ####################

arm_means <- function(arm_name, slides) {
  # Returns proteins x requisitions: mean log2 over usable tiles of one arm.
  # rowMeans(na.rm = TRUE) averages only the tiles where the protein was quantified;
  # where fewer than min_tiles_for_arm_mean tiles have a value, the mean is set to NA.
  sapply(slides, function(s) {
    ids <- usable$sample_id[usable$slide == s & usable$arm == arm_name]
    m <- tiles[, ids, drop = FALSE]
    n_valid <- rowSums(!is.na(m))
    out <- rowMeans(m, na.rm = TRUE)
    out[n_valid < min_tiles_for_arm_mean] <- NA
    out
  })
}

# Requisition-level information. Plate is the same for both arms of a requisition
# (decided at plating), so it is taken from any of its tiles.
req <- usable %>%
  group_by(slide, diagnosis) %>%
  summarise(plate = first(plate),
            # Mean depth per arm, for the depth sensitivity analysis (plan doc: depth difference
            # between the arms as a covariate for Q1).
            pg_healthy = mean(protein_groups[arm == "healthy"]),
            pg_disease = mean(protein_groups[arm == "disease"]),
            n_spill_or_flag = sum(sensitivity_flag),
            .groups = "drop") %>%
  left_join(tiles_per_arm %>% select(slide, n_healthy, n_disease), by = "slide") %>%
  mutate(depth_diff = pg_disease - pg_healthy,
         in_Q1      = n_healthy >= min_tiles_per_arm      & n_disease >= min_tiles_per_arm,
         in_Q1_sens = n_healthy >= min_tiles_per_arm_sens & n_disease >= min_tiles_per_arm_sens,
         in_Q2      = n_disease >= min_tiles_disease_arm & diagnosis %in% lymphomas)

cat("Requisitions per analysis:\n")
print(req %>% group_by(diagnosis) %>%
        summarise(all = n(), Q1 = sum(in_Q1), Q1_sens = sum(in_Q1_sens), Q2 = sum(in_Q2)))
# Expected for Q1 after L5: 98 lymphomas + 20 reactive minus requisitions that still lack
# 3 usable tiles in an arm (at least PR86_0073, PR86_0061, PR86_0017).

slides_paired  <- req$slide[req$in_Q1_sens]          # superset of in_Q1
slides_disease <- req$slide[req$n_disease >= min_tiles_for_arm_mean]

healthy_mean <- arm_means("healthy", slides_paired)
disease_mean <- arm_means("disease", union(slides_paired, slides_disease))

# Arm difference (disease - healthy-like); NA if either arm mean is missing.
arm_diff <- disease_mean[, slides_paired, drop = FALSE] - healthy_mean

##### Protein filter (70% rule) ####################

frac_valid <- function(m, slides) {
  # Fraction of requisitions in 'slides' with a value, per protein.
  rowMeans(!is.na(m[, slides, drop = FALSE]))
}

protein_filter <- function(m, req_set) {
  # Returns a table with the fraction of requisitions with a value, per diagnosis, and
  # two logical columns:
  #   tested_lymphoma: >= 70% in each of FL, DLBCL and cHL  (overall + per-diagnosis contrasts)
  #   tested_reactive: tested_lymphoma AND >= 70% in reactive (reactive control, lymphoma vs reactive)
  fr <- sapply(diagnosis_levels, function(d)
    frac_valid(m, req_set$slide[req_set$diagnosis == d]))
  as_tibble(fr) %>%
    mutate(protein_group = rownames(m), .before = 1) %>%
    mutate(tested_lymphoma = FL >= min_fraction_valid & DLBCL >= min_fraction_valid & cHL >= min_fraction_valid,
           tested_reactive = tested_lymphoma & Reactive >= min_fraction_valid)
}

req_Q1      <- filter(req, in_Q1)
req_Q1_sens <- filter(req, in_Q1_sens)
filt_Q1      <- protein_filter(arm_diff, req_Q1)
filt_Q1_sens <- protein_filter(arm_diff, req_Q1_sens)
cat("Proteins tested, Q1 (lymphoma contrasts):", sum(filt_Q1$tested_lymphoma),
    " | also reactive contrasts:", sum(filt_Q1$tested_reactive), "\n")
cat("Proteins tested, Q1 sensitivity (>= 2 tiles/arm):", sum(filt_Q1_sens$tested_lymphoma), "\n")

# Q2: the same 70% rule on the disease-arm means of FL, DLBCL and cHL.
req_Q2 <- filter(req, in_Q2) %>% mutate(diagnosis = droplevels(diagnosis))
fr_Q2 <- sapply(lymphomas, function(d) frac_valid(disease_mean, req_Q2$slide[req_Q2$diagnosis == d]))
filt_Q2 <- as_tibble(fr_Q2) %>%
  mutate(protein_group = rownames(disease_mean), .before = 1) %>%
  mutate(tested = FL >= min_fraction_valid & DLBCL >= min_fraction_valid & cHL >= min_fraction_valid)
cat("Proteins tested, Q2 (disease arm):", sum(filt_Q2$tested), "\n")

##### Save ####################

save_rds_out(req,          "04_requisitions")
save_rds_out(healthy_mean, "04_healthy_arm_means")
save_rds_out(disease_mean, "04_disease_arm_means")
save_rds_out(arm_diff,     "04_arm_differences")
save_rds_out(list(Q1 = filt_Q1, Q1_sens = filt_Q1_sens, Q2 = filt_Q2), "04_protein_filters")
write_xlsx(req, file.path(output_dir, "tables", "requisitions_and_inclusion.xlsx"))
