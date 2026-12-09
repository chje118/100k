##### Description ####################

# OPTIONAL ("only if time" in the plan doc: exploratory pathways, Supplementary only, or drop).
# In this script:
# Gene-set enrichment (GSEA, fgsea) on the primary contrast and the lymphoma-vs-reactive
# contrast. Proteins are ranked by the moderated t-statistic, so no significance cutoff is
# needed (analysis guide A8). Gene sets: MSigDB Hallmark. The Max Planck script
# (06_Pathway_Enrichment.R) used WebGestaltR GSEA with Reactome + GO BP; fgsea + Hallmark
# is used here because it runs offline and Hallmark is small (50 sets), which keeps the
# Supplementary short. Background = the tested proteins (they are the ranked list).
#
# Needs: BiocManager::install("fgsea"); install.packages("msigdbr")

##### Prepare Workspace ####################

rm(list = ls())
source("00_setup.R")
library(fgsea)
library(msigdbr)

res <- read_rds_out("05_Q1_Q3_results")$main

##### Gene sets ####################

# msigdbr >= 10 uses 'collection', older versions 'category'.
hallmark <- tryCatch(msigdbr(species = "Homo sapiens", collection = "H"),
                     error = function(e) msigdbr(species = "Homo sapiens", category = "H"))
pathways <- split(hallmark$gene_symbol, hallmark$gs_name)

##### GSEA ####################

run_gsea <- function(tt) {
  # A protein group can list several genes ("A;B"): the first gene is used. If two protein
  # groups give the same gene, the one with the largest |t| is kept.
  ranks <- tt %>%
    mutate(gene1 = sub(";.*", "", gene)) %>%
    group_by(gene1) %>% slice_max(abs(t), n = 1, with_ties = FALSE) %>% ungroup()
  stats <- setNames(ranks$t, ranks$gene1)
  set.seed(42)
  fgsea(pathways, stats, minSize = 10, maxSize = 500) %>%
    as_tibble() %>%
    arrange(padj) %>%
    mutate(leadingEdge = map_chr(leadingEdge, paste, collapse = ";"))
}

gsea <- list(Overall_lymphoma     = run_gsea(res$tables$Overall_lymphoma),
             Lymphoma_vs_Reactive = run_gsea(res$tables$Lymphoma_vs_Reactive))
walk2(gsea, names(gsea), ~ { cat("\n", .y, ": ", sum(.x$padj < fdr_level), " Hallmark sets at FDR 5%\n", sep = "")
                            print(head(select(.x, pathway, NES, padj), 10)) })

write_xlsx(gsea, file.path(output_dir, "tables", "GSEA_hallmark_exploratory.xlsx"))
save_rds_out(gsea, "08_gsea")
