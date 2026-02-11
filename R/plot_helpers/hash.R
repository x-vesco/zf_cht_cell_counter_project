library(tidyverse)
color_map <- c(
  "stardist"     = "#009E73",
  "micro_sam"    = "#56B4E9",
  "own_method"   = "#CC79A7",
  "chem_screen"  = "#B8860B",
  "keyence"      = "#E41A1C",
  "cellpose_sam" = "#0072B2",
  "global"       = "black",
)

label_map <- c(
  "stardist"    = "StarDist",
  "micro_sam"   = "Micro-SAM",
  "own_method"  = "Custom (Combined)",
  "chem_screen" = "Custom (Chem-Screen Only)",
  "keyence"     = "Custom (Keyence Only)",
  "cellpose_sam"= "Cellpose SAM",
  "global"      = "Full-Img Normalization"
)

metric_hash <- c(
  'ap'="Precision",
  'tp'="True Positive",
  'fp'="False Positive",
  'fn'="False Negative",
  'recall'="Recall",
  'f1' = "F-1 Score",
  'dc'= "DICE coefficient",
  'loss' = "Weighted Loss"
)

ref_df <- tibble::tribble(
  ~method,            ~metric,  ~value,
  "chem_screen",  "ap",     0.65,
  "chem_screen",  "recall", 0.61,
  "chem_screen",  "f1",     0.63,
  "keyence",      "ap",     0.70,
  "keyence",      "recall", 0.72,
  "keyence",      "f1",     0.70
) |>
  dplyr::mutate(
    metric = factor(metric, levels = c("ap","recall","f1"))
  )

## the keyence values
key_ref <- ref_df %>%
  filter(method == "keyence") %>%
  select(metric, yref = value)

chem_ref <- ref_df %>%
  filter(method == "chem_screen") %>%
  select(metric, yref = value)
