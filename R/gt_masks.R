library(tidyverse)
library(pheatmap)

df <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download/all_roi_metrics_minsampler.csv")
df_img <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download/all_image_metrics_minsampler.csv")

df_abc <- df_img |>
  separate(
    col = dataset_id,
    into = c("dataset", "subset"),
    sep = ":",
    remove = FALSE,
    fill = "right",   # if no ":", subset becomes NA
    extra = "merge"   # if multiple ":", keep rest in subset
  ) |>
  group_by(dataset) |>
  summarise(across(where(is.numeric), ~mean(.x, na.rm = TRUE)))

df_mean <- df |>
  mutate(
    density_index = nn1_dist_px / equiv_diam_px,
    density_k5 = nn5_dist_px / equiv_diam_px,
    edge_snr =  abs(edge_g-bg_g) / bg_g_mad
  ) |>
  separate(
    col = dataset_id,
    into = c("dataset", "subset"),
    sep = ":",
    remove = FALSE,
    fill = "right",   # if no ":", subset becomes NA
    extra = "merge"   # if multiple ":", keep rest in subset
  ) |>
  group_by(dataset) |>
  summarise(across(where(is.numeric), ~mean(.x, na.rm = TRUE)))

mat <- as.matrix(df_mean[,-1])
rownames(mat) <- df_mean$dataset_id

# 1) remove non-finite columns
keep_finite <- apply(mat, 2, function(x) all(is.finite(x)))
mat <- mat[, keep_finite, drop = FALSE]

# 2) remove zero-variance columns (cause NaN when scaling)
keep_var <- apply(mat, 2, function(x) sd(x, na.rm = TRUE) > 0)
mat <- mat[, keep_var, drop = FALSE]

# 3) scale safely and drop any remaining bad cols
mat_scaled <- scale(mat)
mat_scaled <- mat_scaled[, apply(mat_scaled, 2, function(x) all(is.finite(x))), drop = FALSE]

pheatmap(mat_scaled,
         cluster_rows = FALSE,
         cluster_cols = TRUE,
         main = "Z-scored Feature Comparison Across Datasets")
