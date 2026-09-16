library(tidyverse)
results_file <- path.expand(
  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/instance_seg_comp/keyence_comp_inst_seg_keyence_080626.csv"
)

# IoU threshold used to evaluate instance matches
iou_threshold <- 0.5

# Metric used to select the best parameters:
#   "mean_ap"   = mean AP across images
#   "pooled_ap" = AP calculated after pooling TP, FP, and FN
#   "pooled_f1" = F1 calculated after pooling TP, FP, and FN
selection_metric <- "pooled_f1"

keyence_results <- read_csv(
  results_file,
  show_col_types = FALSE
)

# -------------------------------------------------------------------------
# Check that the required columns exist
# -------------------------------------------------------------------------

required_columns <- c(
  "file",
  "threshold",
  "img_type",

  "ap_recop",
  "tp_recop",
  "fp_recop",
  "fn_recop",

  "ap_cc",
  "tp_cc",
  "fp_cc",
  "fn_cc",

  "ap_watershed",
  "tp_watershed",
  "fp_watershed",
  "fn_watershed",

  "ap_fps",
  "tp_fps",
  "fp_fps",
  "fn_fps",

  "rgb_to_grey",
  "aug_type",
  "thr_relative",
  "minsize_frac_area",
  "min_distance_frac_radius",
  "niter",
  "goal_diameter",
  "scale_factor"
)

missing_columns <- setdiff(
  required_columns,
  names(keyence_results)
)

if (length(missing_columns) > 0) {
  stop(
    "The results file is missing these columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

# -------------------------------------------------------------------------
# Keep only Keyence images at the selected IoU threshold
#
# Convert:
#   ap_cc, tp_cc, fp_cc, fn_cc
#   ap_watershed, ...
#
# into:
#   method, ap, tp, fp, fn
# -------------------------------------------------------------------------

keyence_long <- keyence_results |>
  filter(
    tolower(img_type) == "keyence",
    aug_type %in% c("original", "normalize_original"),
    near(threshold, iou_threshold)
  ) |>
  pivot_longer(
    cols = matches("^(ap|tp|fp|fn)_(recop|cc|watershed|fps)$"),
    names_to = c(".value", "method"),
    names_pattern = "(ap|tp|fp|fn)_(recop|cc|watershed|fps)"
  )

if (nrow(keyence_long) == 0) {
  stop(
    "No Keyence results were found at IoU threshold ",
    iou_threshold
  )
}

# -------------------------------------------------------------------------
# Function for pooled performance metrics
# -------------------------------------------------------------------------

add_pooled_metrics <- function(data) {
  data |>
    mutate(
      pooled_ap = if_else(
        tp + fp + fn > 0,
        tp / (tp + fp + fn),
        NA_real_
      ),

      precision = if_else(
        tp + fp > 0,
        tp / (tp + fp),
        NA_real_
      ),

      recall = if_else(
        tp + fn > 0,
        tp / (tp + fn),
        NA_real_
      ),

      pooled_f1 = if_else(
        2 * tp + fp + fn > 0,
        2 * tp / (2 * tp + fp + fn),
        NA_real_
      )
    )
}

# -------------------------------------------------------------------------
# Rank the parameters separately for CC, watershed, and FPS
# -------------------------------------------------------------------------

parameter_columns <- c(
  "rgb_to_grey",
  "thr_relative",
  "minsize_frac_area",
  "min_distance_frac_radius",
  "niter",
  "goal_diameter",
  "scale_factor",
  "gaussian_sigma"
)

parameter_ranking <- keyence_long |>
  filter(
    method %in% c("cc", "watershed", "fps")
  ) |>
  group_by(
    method,
    across(all_of(parameter_columns))
  ) |>
  summarise(
    n_images = n_distinct(file),

    # Each image contributes equally
    mean_ap = mean(ap, na.rm = TRUE),

    # Counts pooled across all images
    tp = sum(tp, na.rm = TRUE),
    fp = sum(fp, na.rm = TRUE),
    fn = sum(fn, na.rm = TRUE),

    .groups = "drop"
  ) |>
  add_pooled_metrics() |>
  group_by(method) |>
  arrange(
    desc(.data[[selection_metric]]),
    desc(mean_ap),
    desc(pooled_f1),
    .by_group = TRUE
  ) |>
  mutate(
    rank = row_number()
  ) |>
  ungroup()

# Best parameter combination for each method
best_params_by_method <- parameter_ranking |>
  filter(rank <= 70)
# -------------------------------------------------------------------------
# Summarize recop
#
# Recop does not use the post-processing parameter grid. Its results are
# repeated for every parameter combination, so duplicates must be removed.
# -------------------------------------------------------------------------

recop_summary <- keyence_long |>
  filter(method == "recop") |>
  distinct(
    file,
    threshold,
    method,
    .keep_all = TRUE
  ) |>
  summarise(
    method = "recop",
    n_images = n_distinct(file),
    mean_ap = mean(ap, na.rm = TRUE),
    tp = sum(tp, na.rm = TRUE),
    fp = sum(fp, na.rm = TRUE),
    fn = sum(fn, na.rm = TRUE)
  ) |>
  add_pooled_metrics()

# -------------------------------------------------------------------------
# Compare recop against the best configuration for each other method
# -------------------------------------------------------------------------

best_method_comparison <- bind_rows(
  best_params_by_method,
  recop_summary
) |>
  arrange(
    desc(.data[[selection_metric]]),
    desc(mean_ap),
    desc(pooled_f1)
  )

# -------------------------------------------------------------------------
# Print results
# -------------------------------------------------------------------------

message("\nBest Keyence parameters for each method:")

print(
  best_params_by_method |>
    select(
      method,
      all_of(parameter_columns),
      mean_ap,
      pooled_ap,
      pooled_f1,
      precision,
      recall,
      tp,
      fp,
      fn
    ),
  width = Inf
)

message("\nComparison of all four methods:")

print(
  best_method_comparison |>
    select(
      method,
      mean_ap,
      pooled_ap,
      pooled_f1,
      precision,
      recall,
      tp,
      fp,
      fn
    ),
  width = Inf
)

threshold_label <- gsub(
  "\\.",
  "p",
  as.character(iou_threshold)
)

