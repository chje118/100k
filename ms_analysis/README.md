# 100k DVP1 lymphoma: MS analysis (R)

Open `ms_analysis.Rproj`, put the inputs in `data/`, then run the scripts in order (01 to 07; 08 is optional).
All thresholds and decisions are in `00_setup.R`, with the date each was decided.

## Inputs in `data/` (not in git: patient data)

| File | Source |
| --- | --- |
| `report.pg_matrix.tsv` | DIA-NN 2.7.0 report that includes the redo plate L5 |
| `report.stats.tsv` | same report; protein groups per run for the depth cutoff (optional, falls back to the matrix) |
| `lymphoma_well_QC_final_after_rescan.xlsx` | DVP1_lymphomas/, "Wells" sheet with your QC decisions |
| `100k_DVP1_lymphoma_well_assignment_L5.xlsx` | L5 well sheet, same columns as P1–P4 |
| `clinical.csv` | one row per requisition: `slide` (PR86_xxxx), `age`, `sex` (F/M); same source as Table 2 |

## Scripts

| Script | Paper |
| --- | --- |
| 01_data_preprocessing.R | sample flow, usable tiles (Data processing) |
| 02_qc_protein_ids.R | depth per run, sex check (Supplementary) |
| 03_PCA.R | PCA, Perseus imputation for PCA only (Result 9, Supplementary) |
| 04_requisition_arm_means.R | one mean per requisition and arm; 70% rule |
| 05_differential_abundance_Q1_Q3.R | Result 7 (primary) and Result 8; sensitivity analyses |
| 06_disease_arm_Q2.R | Result 9 |
| 07_on_off_proteins.R | Supplementary table of on/off proteins |
| 08_pathways_exploratory.R | optional, exploratory GSEA |

Packages: tidyverse, data.table, readxl, writexl, ggrepel, limma (Bioconductor); for 08 also fgsea and msigdbr.
Tested on 9 Dec 2026 with simulated intensities on the real well layout (R 4.4, limma from Bioconductor). Not yet run on real data.
