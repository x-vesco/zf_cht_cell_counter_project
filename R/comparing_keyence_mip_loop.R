## script to compare all of the different variables in the loop
library(tidyverse)

DIRR <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_lr"
dirrs <- list.dirs(DIRR, recursive = FALSE)

out_list <- lapply(dirrs, function(base_dir) {

  # 1) find first matching csv
  files <- list.files(
    path = file.path(base_dir, "crop_and_rotated"),
    pattern = "cellcounts.*\\.csv$",
    full.names = TRUE,
    recursive = FALSE
  )
  if (length(files) == 0) return(NULL)

  print(base_dir)
  # 2) parse folder name into vars
  folder <- basename(base_dir)
  parts  <- strsplit(folder, "X", fixed = TRUE)[[1]]

  hspc_aug_type <- parts[1]
  cht_aug_type  <- parts[2]
  lr            <- parts[3]
  rgb_to_grey   <- parts[4]

  # 3) read + annotate
  read_csv(files[1], show_col_types = FALSE) |>
    mutate(
      hspc_aug_type = hspc_aug_type,
      cht_aug_type  = cht_aug_type,
      lr  =           lr,
      base_dir      = base_dir,
      rgb_to_grey   = rgb_to_grey
    )
})

out_df <- bind_rows(out_list)

metrics <- out_df |>
  group_by(hspc_aug_type, cht_aug_type, lr, threshold, rgb_to_grey) |>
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

ggplot(metrics, aes(x = threshold, y = f1, linetype = lr, color = rgb_to_grey)) +
  facet_grid(rows = vars(hspc_aug_type), cols = vars(cht_aug_type)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  labs(x = "Threshold", y = "F1 score",
       color = "HSPC aug", linetype = "CHT aug")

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

