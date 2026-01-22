## script to compare all of the different variables in the loop
library(tidyverse)

DIRR <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete"
dirrs <- list.dirs(DIRR, recursive = FALSE)

parse_folder_vars <- function(base_dir) {
  folder <- basename(base_dir)
  parts  <- strsplit(folder, "X", fixed = TRUE)[[1]]
  list(
    aug_type    = parts[1],
    lr          = parts[2],
    rgb_to_grey = parts[3]
  )
}

read_first_csv <- function(path, pattern) {
  files <- list.files(path = path, pattern = pattern, full.names = TRUE, recursive = FALSE)
  if (length(files) == 0) return(NULL)
  files[1]
}

# 1) crop_and_rotated: cellcounts*.csv
crop_list <- lapply(dirrs, function(base_dir) {
  fp <- read_first_csv(file.path(base_dir, "crop_and_rotated"), "cellcounts.*\\.csv$")
  if (is.null(fp)) return(NULL)

  v <- parse_folder_vars(base_dir)

  read_csv(fp, show_col_types = FALSE) |>
    mutate(
      aug_type    = v$aug_type,
      lr          = v$lr,
      rgb_to_grey = v$rgb_to_grey,
      base_dir    = base_dir,
      file_path   = fp
    )
})

crop_df <- bind_rows(crop_list)

# 2) base dir (no subdir): *tail_met.csv
tail_list <- lapply(dirrs, function(base_dir) {
  fp <- read_first_csv(base_dir, "tail_met\\.csv$")
  if (is.null(fp)) return(NULL)

  v <- parse_folder_vars(base_dir)

  read_csv(fp, show_col_types = FALSE) |>
    mutate(
      aug_type    = v$aug_type,
      lr          = v$lr,
      rgb_to_grey = v$rgb_to_grey,
      base_dir    = base_dir,
      file_path   = fp
    )
})

tail_df <- bind_rows(tail_list)

metrics <- crop_df |>
  group_by(aug_type, lr, threshold, rgb_to_grey) |>
  summarise(
    tp = sum(tp, na.rm = TRUE),
    fp = sum(fp, na.rm = TRUE),
    fn = sum(fn, na.rm = TRUE),
    .groups = "drop"
  ) |>
  mutate(
    prec   = if_else(tp + fp > 0, tp / (tp + fp), NA_real_),
    recall = if_else(tp + fn > 0, tp / (tp + fn), NA_real_),
    f1     = if_else(!is.na(prec + recall) & (prec + recall) > 0,
                     2 * prec * recall / (prec + recall),
                     NA_real_)
  )

thresh05_hspc <- metrics |>
  dplyr::filter(threshold > 0.47 & threshold < 0.53)

ggplot(metrics, aes(x = threshold, y = f1, linetype = lr, color = rgb_to_grey)) +
  facet_wrap(~aug_type) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  labs(x = "Threshold", y = "F1 score",
       color = "HSPC aug", linetype = "CHT aug")

tail_df |>
  pivot_longer(cols = ends_with("dc"),
               names_to = "split",
               values_to = "dice") |>
  ggplot(aes(x = epochs_list, y = dice, linetype = split, color = rgb_to_grey))+
  facet_wrap(~aug_type + lr) +
  geom_line(linewidth = 1) +
  labs(x = "Threshold", y = "F1 score",
       color = "HSPC aug", linetype = "CHT aug") +
  theme_bw()

# path <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_lr/_lr_5e-5_hspc_stdgreyconv/crop_and_rotated/crop_and_rotated_cellcounts_01_04_2026.csv"
# int_df <- read_csv(path) |>
#   group_by(threshold) |>
#   summarise(
#     tp = sum(tp, na.rm = TRUE),
#     fp = sum(fp, na.rm = TRUE),
#     fn = sum(fn, na.rm = TRUE),
#     .groups = "drop"
#   ) |>
#   mutate(
#     prec   = if_else(tp + fp > 0, tp / (tp + fp), NA_real_),
#     recall = if_else(tp + fn > 0, tp / (tp + fn), NA_real_),
#     f1     = if_else(!is.na(prec + recall) & (prec + recall) > 0,
#                      2 * prec * recall / (prec + recall),
#                      NA_real_)
#   ) |> ggplot(aes(x = threshold, y = f1)) +
#   geom_line(linewidth = 1) +
#   geom_point(size = 2) +
#   labs(x = "Threshold", y = "F1 score") +
#   theme_bw()

