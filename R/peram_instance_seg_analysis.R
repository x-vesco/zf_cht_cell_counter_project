## purpose: comparing the different forms of instance segmenation on ground truth data + in training loop
library(tidyverse)
library(patchwork)
library(cowplot)
library(patchwork)
library(cowplot)

## ground truth
# gtruth_chemscreen <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_train_011926.csv")
# gtruth_uw <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_full_img_split_020426.csv")
# gtruth_uw_updated <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_uw_images_training_green2_020426.csv")
gtruth_keyence <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_normalize_originalX3e-4Xstdgreyconv_020426.csv")

metric_hash <- c(
  'ap'="Precision",
  'tp'="True Positive",
  'fp'="False Positive",
  'fn'="False Negative",
  'recall'="Recall",
  'f1' = "F-1 Score",
  'dc'= "DICE coefficient",
  'loss' = "Weighted Loss")

## splitting up into sep for each condition
## cc - connected components, recop - cellpose compute masks, wshd - connected components + watershed based on image intensities
instance_types <- c("cc", "recop", "fps")

three_dfs <- purrr::map(instance_types, function(x) {
  temp_df <- gtruth_keyence |>
    dplyr::select(file, threshold, ends_with(x),
                  rgb_to_grey, aug_type, thr_percentile,
                  minsize_frac_area, min_distance_frac_radius)

  # only remove the trailing _cc/_recop/_fps from metric columns
  colnames(temp_df) <- sub(paste0("_(?:", x, ")$"), "", colnames(temp_df), perl = TRUE)

  temp_df |>
    dplyr::mutate(inst_type = x,
                  recall = tp / (tp + fn),
                  f1 = (2 * ap * recall) / (ap + recall))
})


## "long" file that is easier to analyze for just i.o.u = 0.5
three_dfs2 <- purrr::map(three_dfs, \(df) dplyr::select(df, -dplyr::any_of("improvement_ap_fps_minus")))
inst_met <- dplyr::bind_rows(three_dfs2)


## just doing at I.O.U >= 0.5 as common cutoff
inst_stats <- inst_met |>
  dplyr::group_by(threshold, inst_type, rgb_to_grey, aug_type, thr_percentile,
    minsize_frac_area, min_distance_frac_radius
  ) |>
  dplyr::summarise(
    n = dplyr::n(),
    tp = sum(tp, na.rm = TRUE),
    fp = sum(fp, na.rm = TRUE),
    fn = sum(fn, na.rm = TRUE),
    ap = tp / (tp + fp),
    recall = tp / (tp + fn),
    f1 = (2 * tp) / (2 * tp + fp + fn),
    .groups = "drop"
  )

ggplot(
  inst_stats,
  aes(
    x = threshold, y = f1,
    color = inst_type,
    group = interaction(inst_type, thr_percentile, minsize_frac_area, min_distance_frac_radius)
  )
) +
  geom_line(alpha = 0.5) +
  geom_point(size = 0.9, alpha = 0.7) +
  facet_grid(
    minsize_frac_area + min_distance_frac_radius ~ rgb_to_grey + aug_type
  ) +
  theme_cowplot()

ith05 <- inst_stats |>
       dplyr::filter(threshold > 0.4 & threshold < 0.6)

lm_keyence <- lm(f1 ~ factor(inst_type) + factor(rgb_to_grey) + factor(aug_type) + factor(thr_percentile) + factor(minsize_frac_area) + factor(min_distance_frac_radius), data = ith05)
summary(lm_keyence)

fps_05_f <- ith05 %>%
  filter(inst_type == "fps" & rgb_to_grey  == "stdgreyconv") |>
  mutate(
    rgb_to_grey = factor(rgb_to_grey),
    aug_type = factor(aug_type),
    thr_percentile = factor(thr_percentile),
    minsize_frac_area = factor(minsize_frac_area),
    min_distance_frac_radius = factor(min_distance_frac_radius)
  )

lm_keyence_fps <- lm(
  f1 ~ aug_type + thr_percentile + minsize_frac_area + min_distance_frac_radius,
  data = fps_05_f
)

# prediction grid: all unique factor combos in data
newdat <- fps_05_f %>%
  distinct(rgb_to_grey, aug_type, thr_percentile, minsize_frac_area, min_distance_frac_radius) %>%
  mutate(
    combo = interaction(rgb_to_grey, aug_type, thr_percentile, minsize_frac_area, min_distance_frac_radius, sep = " | ", drop = TRUE)
  )

p <- predict(lm_keyence_fps, newdata = newdat, se.fit = TRUE)

pred_df <- newdat %>%
  mutate(
    fit = p$fit,
    se  = p$se.fit,
    lo  = fit - 1.96 * se,
    hi  = fit + 1.96 * se,
    combo = fct_reorder(combo, fit)  # order combos by predicted value within full data
  )

ggplot(pred_df, aes(x = combo, y = fit, color = interaction(rgb_to_grey, aug_type))) +
  geom_point() +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.15) +
  coord_flip() +
  labs(x = "thr_percentile|minsize_frac_area|min_distance_frac_radius",
       y = "Predicted f1 (± 95% CI)")

inst_labs <- c(cc = "Connected\nComponents",
               recop = "Cellpose\nCompute Masks",
               fps = "Watershed + FPS")
