## script to compare all of the different variables in the loop
library(tidyverse)

DIRR <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_clean"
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
  m <- regexec("^hspc_(.+)_cht_(.+)_([^_]+)$", folder)
  splt <- regmatches(folder, m)[[1]]
  if (length(splt) == 0) return(NULL)

  hspc_aug_type <- splt[2]
  cht_aug_type  <- splt[3]
  rgb_to_grey   <- splt[4]

  # 3) read + annotate
  read_csv(files[1], show_col_types = FALSE) |>
    mutate(
      hspc_aug_type = hspc_aug_type,
      cht_aug_type  = cht_aug_type,
      rgb_to_grey   = rgb_to_grey,
      base_dir      = base_dir
    )
})

out_df <- bind_rows(out_list)

metrics <- out_df |>
  group_by(hspc_aug_type, cht_aug_type, rgb_to_grey, threshold) |>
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

ggplot(metrics, aes(x = threshold, y = f1, linetype = rgb_to_grey, color = interaction(hspc_aug_type, cht_aug_type))) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  labs(x = "Threshold", y = "F1 score",
       color = "HSPC aug", linetype = "CHT aug") +
  theme_bw()


library(tidyverse)


path <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_lr/_lr_5e-5_hspc_stdgreyconv/crop_and_rotated/crop_and_rotated_cellcounts_01_04_2026.csv"
int_df <- read_csv(path) |>
  group_by(threshold) |>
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
  ) |> ggplot(aes(x = threshold, y = f1)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  labs(x = "Threshold", y = "F1 score") +
  theme_bw()

