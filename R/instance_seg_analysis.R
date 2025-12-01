## purpose: comparing the different forms of instance segmenation on ground truth data + in training loop
library(tidyverse)
library(patchwork)
library(cowplot)
library(patchwork)
library(cowplot)

## first on ground truth data
gtruth_keyence <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_tail_image_annotations_110725.csv") |>
  mutate(method = "keyence")
gtruth_chemscreen <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_all_chemscreen_imgs_110725.csv") |>
  mutate(method = "chem_screen")
gtruth_inst <- rbind(gtruth_keyence, gtruth_chemscreen)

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

three_dfs <- map(instance_types, function(x) {
  temp_df <- gtruth_inst |>
    select(file, threshold, ends_with(x), method)

  colnames(temp_df) <- sub("_.*", "", colnames(temp_df))

  final_df <- temp_df |>
    mutate(inst_type = x,
           recall = tp/(tp+fn)) |>
    mutate(f1 = (2*ap*recall)/(ap+recall))
  return(final_df)
})


## "long" file that is easier to analyze for just i.o.u = 0.5
inst_met <- do.call(rbind, three_dfs)


## just doing at I.O.U >= 0.5 as common cutoff
inst_stats <- inst_met |>
  filter(threshold == 0.5) |>
  select(file, threshold, ap, recall, f1, inst_type, method) |>
  pivot_longer(cols = c(ap, recall, f1),
               names_to = "metric", values_to = "value") |>
  group_by(method, inst_type, metric) |>
  summarise(
    n   = sum(!is.na(value)),
    mean = mean(value, na.rm = TRUE),
    sd   = sd(value, na.rm = TRUE),
    se   = sd / sqrt(n),
    t_crit = qt(0.975, pmax(n - 1, 1)),
    ci  = t_crit * se,
    ymin = mean - ci,
    ymax = mean + ci,
    .groups = "drop"
  )


inst_labs <- c(cc = "Connected\nComponents",
               recop = "Cellpose\nCompute Masks",
               fps = "Watershed + FPS")

pd <- position_dodge(width = 0.8)
library(ggplot2)
library(dplyr)

# pretty labels if you like
method_labs <- c(keyence = "Keyence", chem_screen = "Chem Screen")

inst_plot <- inst_stats %>%
  mutate(
    method = factor(method, levels = c("keyence", "chem_screen")),
    metric_lab = dplyr::recode(metric, !!!metric_hash),
    # mirror: chem_screen goes negative
    mean_plot = if_else(method == "chem_screen", -mean, mean),
    ymin_plot = if_else(method == "chem_screen", -ymin, ymin),
    ymax_plot = if_else(method == "chem_screen", -ymax, ymax)
  )

pd <- position_dodge(width = 0.75)

ggplot(inst_plot, aes(x = metric_lab, y = mean_plot, fill = inst_type)) +
  geom_hline(yintercept = 0, linewidth = 0.4, color = "black") +
  geom_col(position = pd, width = 0.65, color = "black", size = 0.2) +
  geom_errorbar(aes(ymin = ymin_plot, ymax = ymax_plot),
                position = pd, width = 0.2, linewidth = 0.4) +
  facet_grid(
    rows = vars(method),
    switch = "y",
    scales = "free_y",
    labeller = labeller(method = as_labeller(method_labs))
  ) +
  # show positive tick labels on both rows
  scale_y_continuous(
    labels = function(x) abs(x),
    expand = expansion(mult = c(0, 0.05))
  ) +
  expand_limits(y = 0) +     # ensure each panel includes y = 0, but not the other side
  scale_fill_manual(
    values = c(cc = "#1b9e77", recop = "#d95f02", fps = "#7570b3"),
    labels = c(cc = "Connected\nComponents",
               recop = "Cellpose\nCompute Masks",
               fps = "Watershed +\nFPS"),
    name = "Instance Method"
  ) +
  labs(x = "Metric @ IOU > 0.5", y = "Mean (±95% CI)") +
  theme_classic(base_size = 12) +
  theme(
    panel.grid = element_blank(),
    strip.placement = "outside",
    strip.background = element_blank(),
    strip.text.y.left = element_text(angle = 0, face = "bold"),
    panel.spacing.y = unit(0.8, "lines")
  ) +
  theme(
    legend.position = "bottom"
  )

## function below that offered these results
# unf.train_unet(hspc_screen_new_root,
#                model_dir,
#                output_path,
#                aug_type='none_of_above',
#                rgb_to_grey='rgb',
#                train_aug_multiply = 5,
#                batch_size = 4,
#                learning_rate = 3e-4,
#                epochs = 50,
#                fract_cell_threshold=0.7,
#                needs_interpol = False,
#                mask_type = "hspc",
#                weighted_BCEWithLogitsLoss = True)

create_metrics_plot <- function(df,
                                metric_hash = metric_hash,
                                subtitle = "ADD SUBTITLE HERE",
                                xaxis = "epoch") {

  # 0) Normalize implementation column -> inst_seg_type (rename first, THEN filter)
  if ("implementation" %in% names(df)) {
    df <- dplyr::rename(df, inst_seg_type = implementation)
    df <- dplyr::filter(df, inst_seg_type == "watershed_min_4")
  }

  # 1) Find columns that exist AND have >1 unique non-NA values
  poss_distinct_terms <- c("threshold", "epoch", "inst_seg_type", "train_test", "cellprob_threshold")
  real_dist_terms <- Filter(
    function(p) p %in% names(df) && dplyr::n_distinct(df[[p]], na.rm = TRUE) > 1,
    poss_distinct_terms
  )
  message("Varying columns: ", paste(real_dist_terms, collapse = ", "))

  # 2) Summarize and pivot
  df_long <- df |>
    dplyr::group_by(dplyr::across(dplyr::all_of(real_dist_terms))) |>
    dplyr::summarise(
      total_tp = sum(tp, na.rm = TRUE),
      total_fp = sum(fp, na.rm = TRUE),
      total_fn = sum(fn, na.rm = TRUE),
      summary_ap     = total_tp / pmax(total_tp + total_fp, 1e-9),
      summary_recall = total_tp / pmax(total_tp + total_fn, 1e-9),
      summary_tp = mean(tp, na.rm = TRUE),
      summary_fp = mean(fp, na.rm = TRUE),
      summary_fn = mean(fn, na.rm = TRUE),
      summary_f1 = 2 * (summary_ap * summary_recall) / pmax(summary_ap + summary_recall, 1e-9),
      .groups = "drop"
    ) |>
    tidyr::pivot_longer(
      cols = dplyr::starts_with("summary_"),
      names_to = "metric",
      values_to = "value"
    ) |>
    dplyr::mutate(
      metric = sub("^summary_", "", metric),
      facet_row = dplyr::case_when(
        metric %in% c("ap", "recall", "f1") ~ "Score",
        metric %in% c("tp", "fp", "fn")     ~ "Count",
        TRUE ~ "Other"
      )
    )

  # 3) Choose xvar/xname
  pickable <- intersect(c("epoch","cellprob_threshold","threshold"), real_dist_terms)
  if (xaxis %in% pickable) {
    xvar <- xaxis
  } else if (length(pickable)) {
    xvar <- pickable[[1]]
  } else {
    stop("No suitable x variable found (need one of epoch, cellprob_threshold, threshold with >1 unique values).")
  }
  xname <- switch(xvar,
                  epoch              = "Epoch",
                  cellprob_threshold = "Cell Probability Threshold",
                  threshold          = "I.O.U Threshold")

  # 4) Fix threshold / cellprob_threshold to 0.5 when not on x-axis
  if (xvar != "threshold" && "threshold" %in% names(df_long)) {
    df_long <- dplyr::filter(df_long, threshold == 0.5)
  }
  if (xvar != "cellprob_threshold" && "cellprob_threshold" %in% names(df_long)) {
    df_long <- dplyr::filter(df_long, cellprob_threshold == 0.5)
  }

  # 5) Optional aesthetics (only if they vary)
  color_var    <- if ("inst_seg_type" %in% real_dist_terms) "inst_seg_type" else NULL
  linetype_var <- if ("train_test"     %in% real_dist_terms) "train_test"     else NULL

  # Build mapping lists and turn them into aes()
  aes_args <- list(x = as.name(xvar), y = quote(value))
  if (!is.null(color_var))    aes_args$colour  <- as.name(color_var)
  if (!is.null(linetype_var)) aes_args$linetype <- as.name(linetype_var)
  mapping <- do.call(ggplot2::aes, aes_args)

  # 6) Plots
  p_score <- ggplot2::ggplot(dplyr::filter(df_long, facet_row == "Score"), mapping) +
    ggplot2::geom_line(show.legend = TRUE) +
    ggplot2::facet_wrap(~factor(metric, c("ap", "recall", "f1")),
                        labeller = ggplot2::as_labeller(metric_hash),
                        scales = "fixed") +
    cowplot::theme_cowplot() +
    cowplot::background_grid() +
    ggplot2::theme(axis.title.x = ggplot2::element_blank()) +
    labs(y = "Average across Files") +
    ggplot2::scale_color_manual(
      values = c("connected_comp" = "#1b9e77",
                 "watershed_no_rmv" = "#7570b3",
                 "watershed_min_4" = "chocolate4",
                 "fps" = "#201B7D",
                 "r2unet" = "#004949",
                 "small_Unet" = "violet",
                 "att_unet" = "lightblue2",
                 "own_method" = "darkblue",
                 "own_method_chem_screen" = "#1b9e77",
                 "own_method_keyence" = "#7570b3",
                 "stardist" = "green3",
                 "micro_sam" = "red3",
                 "cellpose_sam" = "chocolate4"),
      labels = c("connected_comp" = "Connected\nComponents",
                 "watershed_no_rmv" = "Watershed",
                 "watershed_min_4" = "Watershed\n(n ≥ 4 px)",
                 "fps" = "Farthest Point\nSampling + Watershed",
                 "small_Unet" = "small UNet",
                 "att_unet" = "Attention UNet",
                 "r2unet"= "R2UNet",
                 "own_method" = "Own Method (U-Net)",
                 "own_method_chem_screen" = "Own(Chem-Screen Only)",
                 "own_method_keyence" = "Own(Keyence Only)",
                 "stardist" = "Stardist",
                 "micro_sam" = "Micro-SAM",
                 "cellpose_sam" = "Cellpose-SAM")
    )

  p_count <- ggplot2::ggplot(dplyr::filter(df_long, facet_row == "Count"), mapping) +
    ggplot2::geom_line() +
    ggplot2::facet_wrap(~factor(metric, c("tp", "fp", "fn")),
                        labeller = ggplot2::as_labeller(metric_hash),
                        scales = "fixed") +
    cowplot::theme_cowplot() +
    cowplot::background_grid() +
    ggplot2::scale_color_manual(
      values = c("connected_comp" = "#1b9e77",
                 "watershed_no_rmv" = "#7570b3",
                 "watershed_min_4" = "chocolate4",
                 "fps" = "#201B7D",
                 "r2unet" = "#004949",
                 "small_Unet" = "violet",
                 "own_method" = "darkblue",
                 "stardist" = "green3",
                 "micro_sam" = "red3",
                 "cellpose_sam" = "chocolate4",
                 "own_method" = "darkblue",
                 "own_method_chem_screen" = "#1b9e77",
                 "own_method_keyence" = "#7570b3"
                 ),
      labels = c("connected_comp" = "Connected\nComponents",
                 "watershed_no_rmv" = "Watershed",
                 "watershed_min_4" = "Watershed\n(n ≥ 4 px)",
                 "fps" = "Farthest Point\nSampling + Watershed",
                 "small_Unet" = "small UNet",
                 "r2unet"= "R2UNet",
                 "own_method" = "Own Method (U-Net)",
                 "stardist" = "Stardist",
                 "micro_sam" = "Micro-SAM",
                 "cellpose_sam" = "Cellpose-SAM",
                 "own_method" = "Own Method (U-Net)",
                 "own_method_chem_screen" = "Own(Chem-Screen Only)",
                 "own_method_keyence" = "Own(Keyence Only)"
                 )
    ) +
    labs(x = xname,
         y = "Average across Files",
         linetype = "Train/Test Split",
         color = "Instance Type")

  final_plot <- (p_score / p_count) +
    plot_layout(guides = "collect") +
    plot_annotation(
      title = "Metrics: HSPCs Instance Segmentation",
      subtitle = subtitle
    ) &
    theme(legend.position = "right")

  return(final_plot)
}


create_loss_plot <- function(df, metric_hash = metric_hash, subtitle = "ADD SUBTITLE HERE")  {
  loss_dice_long <- df |>
    pivot_longer(cols = ends_with("loss"),
                 names_to = "group_a",
                 values_to = "loss") |>
    pivot_longer(cols = ends_with("dc"),
                 names_to = "group_b",
                 values_to = "dc") |>
    mutate(group_a = str_replace(group_a, "\\_.*", ""),
           group_b = str_replace(group_b, "\\_.*", "")) |>
    filter(group_a == group_b) |>
    pivot_longer(cols = c("loss", "dc"),
                 names_to = "metric",
                 values_to = "value") |>
    distinct(group_a, metric, value, epochs_list) |>
    ggplot(aes(x = epochs_list, y = value, colour = group_a)) +
    geom_line(linewidth=1) +
    facet_wrap(~ metric, labeller = as_labeller(metric_hash), scale = "free_y") +
    theme_linedraw() +
    labs(title = "Loss/DICE Over Epochs: HSPCs Semantic Segemenation",
         subtitle = subtitle,
         y = "Average",
         x = "Epoch",
         color = "Group")
  return(loss_dice_long)
}

## notes for Rmd -- poor training with unweighted loss function

### NOW FOCUSING ON TRAINING DATA --- WAY DIFF STORY NUMBERS ARE LOW
# wgt_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_07_2025_hspc_temp_train_test_withweights_ap_metrics.csv")
# wgt_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_07_2025_hspc_temp_train_test_withweights_met.csv")
#
# wgt_ap_plot <- create_metrics_plot(df = wgt_ap_metrics, metric_hash = metric_hash, subtitle = "Non-Cropped Full CHT Regions (1024x1024)")
# wgt_loss_dc_plot <- create_loss_plot(df = wgt_losses, metric_hash = metric_hash, subtitle = "Non-Cropped Full CHT Regions (1024x1024)")
#
# crop_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_08_2025_patches_hspcs_cht_split_withweights_ap_metrics.csv")
# crop_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_08_2025_patches_hspcs_cht_split_withweights_met.csv")
#
# crop_ap_plot <- create_metrics_plot(df = crop_ap_metrics, metric_hash = metric_hash, subtitle = "Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
# crop_loss_dc_plot <- create_loss_plot(df = crop_losses, metric_hash = metric_hash, subtitle = "Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
#
# comb_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_10_2025_chem_stitched_10x_comb_weight_ap_metrics.csv")
# comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_10_2025_chem_stitched_10x_comb_weight_met.csv")
#
# comb_ap_plot <- create_metrics_plot(df = comb_ap_metrics, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched \n Overlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
# comb_loss_dc_plot <- create_loss_plot(df = comb_losses, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched \n Overlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
#
#
# ## want to see if any particular imgtype was "training" better
# comb_ap_metrics_10x_stitch <- comb_ap_metrics |>
#   filter(str_detect(file, "^runx_mcherry"))
# comb_ap_metrics_cs <- comb_ap_metrics |>
#   filter(!str_detect(file, "^runx_mcherry"))
#
# comb_ap_10x_stitch_plot <- create_metrics_plot(df = comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
# comb_ap_chemscreen_plot <- create_metrics_plot(df = comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")
#
#
# seq_10x_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_stitched_10x_hspcs_patch_split_weight_ap_metrics.csv")
# seq_10x_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_stitched_10x_hspcs_patch_split_weight_met.csv")
# seq_10x_ap_plot <- create_metrics_plot(df = seq_10x_ap_metrics, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
# seq_10x_loss_dc_plot <- create_loss_plot(df = seq_10x_losses, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
#
# seq_chem_screen_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_chem_screen_hspcs_patch_split_weight_ap_metrics.csv")
# seq_chem_screen_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_chem_screen_hspcs_patch_split_weight_met.csv")
# seq_chem_screen_ap_plot <- create_metrics_plot(df = seq_chem_screen_ap_metrics, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
# seq_chem_screen_loss_dc_plot <- create_loss_plot(df = seq_chem_screen_losses, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
#
# ## ATTENTION UNET
# att_comb_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/att_unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_ap_metrics.csv") |>
#   mutate(implementation = "att_unet")
# att_comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/att_unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_met.csv") |>
#   mutate(implementation = "att_unet")
# att_comb_loss_dc_plot <- create_loss_plot(df = att_comb_losses, metric_hash = metric_hash)
#
# ## SMALL UNET
# small_unet_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/small_UNet_stdgreyconv_original_07_14_2025_chem_stitched_10x_comb_weight_ap_metrics.csv") |>
#   mutate(implementation = "small_Unet")
# small_unet_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/small_UNet_stdgreyconv_original_07_14_2025_chem_stitched_10x_comb_weight_met.csv") |>
#   mutate(implementation = "small_Unet")
# small_unet_loss_dc_plot <- create_loss_plot(df = small_unet_losses, metric_hash = metric_hash)
#
# ## R2UNET
# r2unet_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/r2unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_ap_metrics.csv") |>
#   mutate(implementation = "r2unet")
# r2unet_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/r2unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_met.csv") |>
#   mutate(implementation = "r2unet")
# r2unet_loss_dc_plot <- create_loss_plot(df = r2unet_losses, metric_hash = metric_hash)
#
# alt_implent_metrics <- rbind(att_comb_metrics, small_unet_metrics, r2unet_metrics)
# alt_implent_losses <- rbind(att_comb_losses, small_unet_losses, r2unet_losses)
# alt_implent_ap_plot <- create_metrics_plot(df = alt_implent_metrics, metric_hash = metric_hash, subtitle = "Comparing Networks: Combined Directory Training")
#
#   ## WEIGHT MAP UNET TRAINED SEQUENTIALLY
# wgt_seq_10x_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_stch_hspcs_patch_split_weight_ap_metrics.csv")
# wgt_seq_10x_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_stch_hspcs_patch_split_weight_met.csv")
# wgt_seq_10x_ap_plot <- create_metrics_plot(df = wgt_seq_10x_ap_metrics, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
# wgt_seq_10x_loss_dc_plot <- create_loss_plot(df = wgt_seq_10x_losses, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
#
# wgt_seq_chem_screen_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_cs_hspcs_patch_split_weight_ap_metrics.csv")
# wgt_seq_chem_screen_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_cs_hspcs_patch_split_weight_met.csv")
# wgt_seq_chem_screen_ap_plot <- create_metrics_plot(df = wgt_seq_chem_screen_ap_metrics, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
# wgt_seq_chem_screen_loss_dc_plot <- create_loss_plot(df = wgt_seq_chem_screen_losses, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
#
#   ## WEIGHTED COMBINED REGULAR UNET
# wgt_comb_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_17_2025_wgt_chem_stitched_10x_comb_weight_ap_metrics.csv")
# wgt_comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_17_2025_wgt_chem_stitched_10x_comb_weight_met.csv")
#
# wgt_comb_ap_plot <- create_metrics_plot(df = wgt_comb_ap_metrics, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOverlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
# wgt_comb_loss_dc_plot <- create_loss_plot(df = wgt_comb_losses, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOverlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
#
#
#   ## want to see if any particular imgtype was "training" better
# wgt_comb_ap_metrics_10x_stitch <- comb_ap_metrics |>
#   filter(str_detect(file, "^runx_mcherry"))
# wgt_comb_ap_metrics_cs <- comb_ap_metrics |>
#   filter(!str_detect(file, "^runx_mcherry"))
#
# wgt_comb_ap_10x_stitch_plot <- create_metrics_plot(df = wgt_comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
# wgt_comb_ap_chemscreen_plot <- create_metrics_plot(df = wgt_comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")
#
# testing_wgt_comb_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/testing/wgt_chem_stitched_10x_comb_stdgreyconv_original_tested_07_21_2025_ap_metrics.csv")
# testing_wgt_comb_ap_plot <- create_metrics_plot(df = testing_wgt_comb_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Combined Directory + Weight Maps Model")
#
testing_wgt_stch_fps_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/testing/wgt_stch_hspcs_patch_split_stdgreyconv_original_tested_07_24_2025_ap_metrics.csv")
testing_wgt_stch_fps_plot <- create_metrics_plot(df = testing_wgt_stch_fps_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Sequential Weighted 10x Stitched Model")
#
# testing_wgt_cs_fps_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/testing/wgt_cs_hspcs_patch_split_stdgreyconv_original_tested_07_25_2025_ap_metrics.csv")
# testing_wgt_cs_fps_plot <- create_metrics_plot(df = testing_wgt_cs_fps_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Sequential Weighted Chem Screen Model")
#
# wgt_comb_dir_full_fps <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_25_2025_wgt_chem_stitched_10x_comb_weight_ap_metrics.csv")
# wgt_comb_dir_fps_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_25_2025_wgt_chem_stitched_10x_comb_weight_met.csv")
# wgt_comb_loss_dc_plot <- create_loss_plot(df = wgt_comb_dir_fps_losses, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOverlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
#
# fps_wgt_comb_ap_metrics_10x_stitch <- wgt_comb_dir_full_fps |>
#   filter(str_detect(file, "^runx_mcherry"))
# fps_wgt_comb_ap_metrics_cs <- wgt_comb_dir_full_fps |>
#   filter(!str_detect(file, "^runx_mcherry"))
# fps_wgt_comb_ap_10x_stitch_plot <- create_metrics_plot(df = fps_wgt_comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
# fps_wgt_comb_ap_chemscreen_plot <- create_metrics_plot(df = fps_wgt_comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")
#
# full_img_fps_metrics <- read_csv("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_rot_crop/validation/stitched/validation_stitched_ap_metrics.csv")
# full_img_fps_ap_plot <- create_metrics_plot(df = full_img_fps_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Validation Full Chem Screen Images")
# full_img_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/validation_stdgreyconv_original_tested_07_30_2025.csv")
# full_img_loss_plot <- create_loss_plot(full_img_losses, metric_hash = metrics_hash, subtitle = "FUll VAL TRAINING")
#
full_img_stch_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_10x_no_resize/crop_and_rotated/stitched/crop_and_rotated_stitched_ap_metrics.csv")
full_img_stch_ap_plot <- create_metrics_plot(df = full_img_stch_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Validation Full Keyence Images")
full_img_stch_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/validation_stdgreyconv_original_tested_07_30_2025.csv")
full_img_stch_loss_plot <- create_loss_plot(full_img_losses, metric_hash = metrics_hash, subtitle = "FUll VAL TRAINING")

cmb_wgt_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ap_metrics.csv")
cmb_wgt_ap_plot <- create_metrics_plot(df = cmb_wgt_metrics, metric_hash = metric_hash, subtitle = "Precision Across Training for All-Purpose Patch Segmentation")
cmb_wgt_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/validation_stdgreyconv_original_tested_07_30_2025.csv")
cmb_wgt_loss_plot <- create_loss_plot(full_img_losses, metric_hash = metrics_hash, subtitle = "FUll VAL TRAINING")


test_sdst_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/test_stardist_vers_fluo_finetune_start_2D_versatile_fluo_09172025_ap_metrics.csv")
val_sdst_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/val_stardist_vers_fluo_finetune_start_2D_versatile_fluo_09172025_ap_metrics.csv")
test_sdst_ap_plot <- create_metrics_plot(df = test_sdst_metrics, metric_hash = metric_hash, subtitle = "Stardist-Trained Model Through Validation")
# looking just simply at validation of val metrics
sdst_val_plot <- val_sdst_metrics |>
  group_by(threshold) |>
  summarise(
    sum_tp = sum(tp, na.rm = T),
    sum_fp = sum(fp, na.rm = T),
    sum_fn = sum(fn, na.rm = T),
    .groups = "drop"
  ) |>
  mutate(
    avg_prec = sum_tp / (sum_tp + sum_fp),
    avg_recall = sum_tp / (sum_tp + sum_fn),
    avg_f1 = 2*avg_prec*avg_recall/(avg_prec + avg_recall)) |>
  pivot_longer(cols = c("avg_prec", "avg_recall", "avg_f1"),
               names_to = "Metric",
               values_to = "Value") |>
  ggplot(aes(x = threshold, y = Value, col = Metric)) +
  theme_cowplot() +
  geom_line()

full_img_stch_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_training_imgs/crop_and_rotated/crop_and_rotated__cellcounts_08_06_2025.csv")
df_long <- full_img_stch_metrics |>
  group_by(threshold, inst_seg_type) |>
  summarise(
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),

    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),

    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),

    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

full_img_stch_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_training_imgs/crop_and_rotated/crop_and_rotated__cellcounts_08_05_2025.csv")
df_long <- full_img_stch_metrics |>
  group_by(threshold, inst_seg_type) |>
  summarise(
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),

    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),

    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),

    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

full_img_patches <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_training_imgs/output/stdgreyconv_original_08_05_2025_patches_weight_ap_metrics.csv")

### for comparing foundational models
cmb_wgt_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ap_metrics.csv")  |>
  filter(inst_seg_type == "fps" & train_test == "test" & threshold == 0.50) |>
  mutate(inst_seg_type = "own_method") |>
  group_by(threshold, inst_seg_type, epoch) |>
  summarise(
    inst_seg_type = inst_seg_type,
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),
    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),
    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),
    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

cpsam090125_loop_results <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose/cpsam090125_loop_results.csv")
cp_sam_best_model <- cpsam090125_loop_results |>
  filter(learning_rate == 5e-05 & flow_threshold == 1.0 & cellprob_threshold == -0.5) |>
  reframe(
    threshold = 0.5,
    epoch = epoch,
    inst_seg_type = "cellpose-sam",
    total_tp = tp_0.5,
    total_fp = fp_0.5,
    total_fn = fn_0.5,
    summary_ap = ap_0.5,
    summary_recall = recall_0.5,
    summary_tp = tp_0.5,
    summary_fp = fp_0.5,
    summary_fn = fn_0.5,
    summary_f1 = f1_score_0.5
  )

stardist_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/test_stardist_vers_fluo_finetune_start_2D_versatile_fluo_09172025_ap_metrics.csv")  |>
  filter(train_test == "test" & threshold == 0.50) |>
  mutate(inst_seg_type = "stardist") |>
  group_by(threshold, epoch) |>
  summarise(
    inst_seg_type = inst_seg_type,
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),
    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),
    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),
    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

micro_sam_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam/test_start_vit_b_lm_09182025_ap_metrics.csv")  |>
  filter(train_test == "test" & threshold == 0.50) |>
  mutate(inst_seg_type = "micro_sam") |>
  group_by(threshold, epoch) |>
  summarise(
    inst_seg_type = inst_seg_type,
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),
    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),
    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),
    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

foundational_comparision <- rbind(cmb_wgt_metrics, micro_sam_metrics, cp_sam_best_model, stardist_metrics)

## purpose: comparing the different forms of instance segmenation on ground truth data + in training loop
library(tidyverse)

## first on ground truth data
gtruth_inst <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_070225.csv")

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
instance_types <- c("cc", "recop", "wshd")

three_dfs <- map(instance_types, function(x) {
  temp_df <- gtruth_inst |>
    select(file, threshold, ends_with(x))

  colnames(temp_df) <- sub("_.*", "", colnames(temp_df))

  final_df <- temp_df |>
    mutate(inst_type = x,
           arecall = tp/(tp+fn)) |>
    mutate(af1 = (2*ap*arecall)/(ap+arecall))
  return(final_df)
})


## "long" file that is easier to analyze for just i.o.u = 0.5
inst_met <- do.call(rbind, three_dfs)
inst_long_met <- inst_met |>
  pivot_longer(cols = c(ap, arecall, af1, tp, fp, fn), names_to = "metric", values_to = "value") |>
  group_by(metric, inst_type, threshold) |>
  mutate(avg_per_metric_thresh = round(base::mean(value, na.rm=TRUE),3)) |>
  ungroup()

labels_averages <- inst_long_met |>
  distinct(metric, inst_type, threshold, avg_per_metric_thresh) |>
  pivot_wider(
    names_from = inst_type,
    values_from  = avg_per_metric_thresh
  ) |>
  mutate(label = paste0("AVGs\nCC:",cc,"\nCP:",recop,"\nWSHD:",wshd))



plot_inst_gt <- inst_long_met |>
  left_join(labels_averages, by = c("threshold", "metric")) |>
  filter(threshold == 0.5) |>
  ggplot(aes(x = value, fill = inst_type)) +
  geom_histogram(alpha = 0.5, position = "identity", color = "black", size = 0.2) +
  facet_wrap(~ metric, labeller = as_labeller(metric_hash), scales="free_x") +
  labs(title = "Ground Truth (1 = Cell) Binary Segmentations to Instance Segmentations",
       subtitle = "51 Images: Comparing 3 Methods at I.O.U Threshold >= 0.5",
       x = "Value", y = "Frequency", fill = "Instance Method") +
  scale_fill_manual(
    values = c("cc" = "#1b9e77", "recop" = "#d95f02", "wshd" = "#7570b3"),
    labels = c("cc" = "Connected\nComponents", "recop" = "Cellpose\nCompute Masks", "wshd" = "Watershed")
  ) +
  theme_minimal() +
  geom_text(
    aes(x = -Inf, y = Inf, label = label),
    hjust = -0.1, vjust = 1.0,
    inherit.aes = TRUE,
    size = 4,
    alpha = 0.5
  )

## function below that offered these results
# unf.train_unet(hspc_screen_new_root,
#                model_dir,
#                output_path,
#                aug_type='none_of_above',
#                rgb_to_grey='rgb',
#                train_aug_multiply = 5,
#                batch_size = 4,
#                learning_rate = 3e-4,
#                epochs = 50,
#                fract_cell_threshold=0.7,
#                needs_interpol = False,
#                mask_type = "hspc",
#                weighted_BCEWithLogitsLoss = True)



## notes for Rmd -- poor training with unweighted loss function

### NOW FOCUSING ON TRAINING DATA --- WAY DIFF STORY NUMBERS ARE LOW
# wgt_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_07_2025_hspc_temp_train_test_withweights_ap_metrics.csv")
# wgt_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_07_2025_hspc_temp_train_test_withweights_met.csv")
#
# wgt_ap_plot <- create_metrics_plot(df = wgt_ap_metrics, metric_hash = metric_hash, subtitle = "Non-Cropped Full CHT Regions (1024x1024)")
# wgt_loss_dc_plot <- create_loss_plot(df = wgt_losses, metric_hash = metric_hash, subtitle = "Non-Cropped Full CHT Regions (1024x1024)")
#
# crop_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_08_2025_patches_hspcs_cht_split_withweights_ap_metrics.csv")
# crop_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_08_2025_patches_hspcs_cht_split_withweights_met.csv")
#
# crop_ap_plot <- create_metrics_plot(df = crop_ap_metrics, metric_hash = metric_hash, subtitle = "Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
# crop_loss_dc_plot <- create_loss_plot(df = crop_losses, metric_hash = metric_hash, subtitle = "Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
#
# comb_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_10_2025_chem_stitched_10x_comb_weight_ap_metrics.csv")
# comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_10_2025_chem_stitched_10x_comb_weight_met.csv")
#
# comb_ap_plot <- create_metrics_plot(df = comb_ap_metrics, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched \n Overlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
# comb_loss_dc_plot <- create_loss_plot(df = comb_losses, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched \n Overlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
#
#
# ## want to see if any particular imgtype was "training" better
# comb_ap_metrics_10x_stitch <- comb_ap_metrics |>
#   filter(str_detect(file, "^runx_mcherry"))
# comb_ap_metrics_cs <- comb_ap_metrics |>
#   filter(!str_detect(file, "^runx_mcherry"))
#
# comb_ap_10x_stitch_plot <- create_metrics_plot(df = comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
# comb_ap_chemscreen_plot <- create_metrics_plot(df = comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")
#
#
# seq_10x_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_stitched_10x_hspcs_patch_split_weight_ap_metrics.csv")
# seq_10x_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_stitched_10x_hspcs_patch_split_weight_met.csv")
# seq_10x_ap_plot <- create_metrics_plot(df = seq_10x_ap_metrics, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
# seq_10x_loss_dc_plot <- create_loss_plot(df = seq_10x_losses, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
#
# seq_chem_screen_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_chem_screen_hspcs_patch_split_weight_ap_metrics.csv")
# seq_chem_screen_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_chem_screen_hspcs_patch_split_weight_met.csv")
# seq_chem_screen_ap_plot <- create_metrics_plot(df = seq_chem_screen_ap_metrics, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
# seq_chem_screen_loss_dc_plot <- create_loss_plot(df = seq_chem_screen_losses, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
#
# ## ATTENTION UNET
# att_comb_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/att_unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_ap_metrics.csv") |>
#   mutate(implementation = "att_unet")
# att_comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/att_unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_met.csv") |>
#   mutate(implementation = "att_unet")
# att_comb_loss_dc_plot <- create_loss_plot(df = att_comb_losses, metric_hash = metric_hash)
#
# ## SMALL UNET
# small_unet_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/small_UNet_stdgreyconv_original_07_14_2025_chem_stitched_10x_comb_weight_ap_metrics.csv") |>
#   mutate(implementation = "small_Unet")
# small_unet_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/small_UNet_stdgreyconv_original_07_14_2025_chem_stitched_10x_comb_weight_met.csv") |>
#   mutate(implementation = "small_Unet")
# small_unet_loss_dc_plot <- create_loss_plot(df = small_unet_losses, metric_hash = metric_hash)
#
# ## R2UNET
# r2unet_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/r2unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_ap_metrics.csv") |>
#   mutate(implementation = "r2unet")
# r2unet_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/r2unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_met.csv") |>
#   mutate(implementation = "r2unet")
# r2unet_loss_dc_plot <- create_loss_plot(df = r2unet_losses, metric_hash = metric_hash)
#
# alt_implent_metrics <- rbind(att_comb_metrics, small_unet_metrics, r2unet_metrics)
# alt_implent_losses <- rbind(att_comb_losses, small_unet_losses, r2unet_losses)
# alt_implent_ap_plot <- create_metrics_plot(df = alt_implent_metrics, metric_hash = metric_hash, subtitle = "Comparing Networks: Combined Directory Training")
#
#   ## WEIGHT MAP UNET TRAINED SEQUENTIALLY
# wgt_seq_10x_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_stch_hspcs_patch_split_weight_ap_metrics.csv")
# wgt_seq_10x_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_stch_hspcs_patch_split_weight_met.csv")
# wgt_seq_10x_ap_plot <- create_metrics_plot(df = wgt_seq_10x_ap_metrics, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
# wgt_seq_10x_loss_dc_plot <- create_loss_plot(df = wgt_seq_10x_losses, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
#
# wgt_seq_chem_screen_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_cs_hspcs_patch_split_weight_ap_metrics.csv")
# wgt_seq_chem_screen_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_16_2025_wgt_cs_hspcs_patch_split_weight_met.csv")
# wgt_seq_chem_screen_ap_plot <- create_metrics_plot(df = wgt_seq_chem_screen_ap_metrics, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
# wgt_seq_chem_screen_loss_dc_plot <- create_loss_plot(df = wgt_seq_chem_screen_losses, metric_hash = metric_hash, subtitle = "W/ Weight Map 10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
#
#   ## WEIGHTED COMBINED REGULAR UNET
# wgt_comb_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_17_2025_wgt_chem_stitched_10x_comb_weight_ap_metrics.csv")
# wgt_comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_17_2025_wgt_chem_stitched_10x_comb_weight_met.csv")
#
# wgt_comb_ap_plot <- create_metrics_plot(df = wgt_comb_ap_metrics, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOverlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
# wgt_comb_loss_dc_plot <- create_loss_plot(df = wgt_comb_losses, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOverlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
#
#
#   ## want to see if any particular imgtype was "training" better
# wgt_comb_ap_metrics_10x_stitch <- comb_ap_metrics |>
#   filter(str_detect(file, "^runx_mcherry"))
# wgt_comb_ap_metrics_cs <- comb_ap_metrics |>
#   filter(!str_detect(file, "^runx_mcherry"))
#
# wgt_comb_ap_10x_stitch_plot <- create_metrics_plot(df = wgt_comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
# wgt_comb_ap_chemscreen_plot <- create_metrics_plot(df = wgt_comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")
#
# testing_wgt_comb_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/testing/wgt_chem_stitched_10x_comb_stdgreyconv_original_tested_07_21_2025_ap_metrics.csv")
# testing_wgt_comb_ap_plot <- create_metrics_plot(df = testing_wgt_comb_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Combined Directory + Weight Maps Model")
#
# testing_wgt_stch_fps_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/testing/wgt_stch_hspcs_patch_split_stdgreyconv_original_tested_07_24_2025_ap_metrics.csv")
# testing_wgt_stch_fps_plot <- create_metrics_plot(df = testing_wgt_stch_fps_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Sequential Weighted 10x Stitched Model")
#
# testing_wgt_cs_fps_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/testing/wgt_cs_hspcs_patch_split_stdgreyconv_original_tested_07_25_2025_ap_metrics.csv")
# testing_wgt_cs_fps_plot <- create_metrics_plot(df = testing_wgt_cs_fps_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Sequential Weighted Chem Screen Model")
#
# wgt_comb_dir_full_fps <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_25_2025_wgt_chem_stitched_10x_comb_weight_ap_metrics.csv")
# wgt_comb_dir_fps_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_25_2025_wgt_chem_stitched_10x_comb_weight_met.csv")
# wgt_comb_loss_dc_plot <- create_loss_plot(df = wgt_comb_dir_fps_losses, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOverlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
#
# fps_wgt_comb_ap_metrics_10x_stitch <- wgt_comb_dir_full_fps |>
#   filter(str_detect(file, "^runx_mcherry"))
# fps_wgt_comb_ap_metrics_cs <- wgt_comb_dir_full_fps |>
#   filter(!str_detect(file, "^runx_mcherry"))
# fps_wgt_comb_ap_10x_stitch_plot <- create_metrics_plot(df = fps_wgt_comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
# fps_wgt_comb_ap_chemscreen_plot <- create_metrics_plot(df = fps_wgt_comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "With Weight Maps: Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")
#
# full_img_fps_metrics <- read_csv("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_rot_crop/validation/stitched/validation_stitched_ap_metrics.csv")
# full_img_fps_ap_plot <- create_metrics_plot(df = full_img_fps_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Validation Full Chem Screen Images")
# full_img_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/validation_stdgreyconv_original_tested_07_30_2025.csv")
# full_img_loss_plot <- create_loss_plot(full_img_losses, metric_hash = metrics_hash, subtitle = "FUll VAL TRAINING")
#
# full_img_stch_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_10x_no_resize/crop_and_rotated/stitched/crop_and_rotated_stitched_ap_metrics.csv")
# full_img_stch_ap_plot <- create_metrics_plot(df = full_img_stch_metrics, metric_hash = metric_hash, subtitle = "P(Cell) = [0.2-0.8] On Validation Full Keyence Images")
# full_img_stch_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/validation_stdgreyconv_original_tested_07_30_2025.csv")
# full_img_stch_loss_plot <- create_loss_plot(full_img_losses, metric_hash = metrics_hash, subtitle = "FUll VAL TRAINING")

cmb_wgt_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/_original_10_14_2025_comb_cs_stch_weight_hspc_ap_metrics.csv")
cmb_wgt_ap_plot <- create_metrics_plot(df = cmb_wgt_metrics, metric_hash = metric_hash, subtitle = "Precision Across Training for All-Purpose Patch Segmentation")
cmb_wgt_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/_original_10_14_2025_comb_cs_stch_weight_hspc_met.csv")
cmb_wgt_loss_plot <- create_loss_plot(cmb_wgt_losses, metric_hash = metric_hash, subtitle = "FUll VAL TRAINING")



test_sdst_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/test_stardist_vers_fluo_finetune_start_2D_versatile_fluo_09172025_ap_metrics.csv")
val_sdst_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/val_stardist_vers_fluo_finetune_start_2D_versatile_fluo_09172025_ap_metrics.csv")
test_sdst_ap_plot <- create_metrics_plot(df = test_sdst_metrics, metric_hash = metric_hash, subtitle = "Stardist-Trained Model Through Validation")
# looking just simply at validation of val metrics
sdst_val_plot <- val_sdst_metrics |>
  group_by(threshold) |>
  summarise(
    sum_tp = sum(tp, na.rm = T),
    sum_fp = sum(fp, na.rm = T),
    sum_fn = sum(fn, na.rm = T),
    .groups = "drop"
  ) |>
  mutate(
    avg_prec = sum_tp / (sum_tp + sum_fp),
    avg_recall = sum_tp / (sum_tp + sum_fn),
    avg_f1 = 2*avg_prec*avg_recall/(avg_prec + avg_recall)) |>
  pivot_longer(cols = c("avg_prec", "avg_recall", "avg_f1"),
               names_to = "Metric",
               values_to = "Value") |>
  ggplot(aes(x = threshold, y = Value, col = Metric)) +
  theme_cowplot() +
  geom_line()

full_img_stch_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_training_imgs/crop_and_rotated/crop_and_rotated__cellcounts_08_06_2025.csv")

df_long <- full_img_stch_metrics |>
  group_by(threshold, inst_seg_type) |>
  summarise(
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),

    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),

    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),

    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

full_img_stch_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_training_imgs/crop_and_rotated/crop_and_rotated__cellcounts_08_05_2025.csv")
df_long <- full_img_stch_metrics |>
  group_by(threshold, inst_seg_type) |>
  summarise(
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),

    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),

    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),

    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

full_img_patches <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_training_imgs/output/_original_10_14_2025_comb_cs_stch_weight_hspc_met.csv")

### for comparing foundational models
cmb_wgt_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/")  |>
  filter(inst_seg_type == "fps" & train_test == "test" & threshold == 0.50) |>
  mutate(inst_seg_type = "own_method") |>
  group_by(threshold, inst_seg_type, epoch) |>
  summarise(
    inst_seg_type = inst_seg_type,
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),
    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),
    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),
    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

cpsam090125_loop_results <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose/cpsam090125_loop_results.csv")
cp_sam_best_model <- cpsam090125_loop_results |>
  filter(learning_rate == 5e-05 & flow_threshold == 1.0 & cellprob_threshold == -0.5) |>
  reframe(
    threshold = 0.5,
    epoch = epoch,
    inst_seg_type = "cellpose-sam",
    total_tp = tp_0.5,
    total_fp = fp_0.5,
    total_fn = fn_0.5,
    summary_ap = ap_0.5,
    summary_recall = recall_0.5,
    summary_tp = tp_0.5,
    summary_fp = fp_0.5,
    summary_fn = fn_0.5,
    summary_f1 = f1_score_0.5
  )

stardist_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/test_stardist_vers_fluo_finetune_start_2D_versatile_fluo_09172025_ap_metrics.csv")  |>
  filter(train_test == "test" & threshold == 0.50) |>
  mutate(inst_seg_type = "stardist") |>
  group_by(threshold, epoch) |>
  summarise(
    inst_seg_type = inst_seg_type,
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),
    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),
    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),
    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

micro_sam_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam/test_start_vit_b_lm_09182025_ap_metrics.csv")  |>
  filter(train_test == "test" & threshold == 0.50) |>
  mutate(inst_seg_type = "micro_sam") |>
  group_by(threshold, epoch) |>
  summarise(
    inst_seg_type = inst_seg_type,
    total_tp = sum(tp, na.rm = TRUE),
    total_fp = sum(fp, na.rm = TRUE),
    total_fn = sum(fn, na.rm = TRUE),
    summary_ap = total_tp / (total_tp + total_fp),
    summary_recall = total_tp / (total_tp + total_fn),
    summary_tp = mean(tp, na.rm = TRUE),
    summary_fp = mean(fp, na.rm = TRUE),
    summary_fn = mean(fn, na.rm = TRUE),
    summary_f1 = 2 * (summary_ap * summary_recall) / (summary_ap + summary_recall)
  )

foundational_comparision <- rbind(cmb_wgt_metrics, micro_sam_metrics, cp_sam_best_model, stardist_metrics)

library(tidyverse)
library(cowplot)

score_labels <- c(
  summary_ap = "Precision (AP)",
  summary_recall = "Recall",
  summary_f1 = "F1"
)

plot_foundational_scores <- foundational_comparision |>
  filter(epoch <= 100) |>
  mutate(inst_seg_type = factor(
    inst_seg_type,
    levels = c("own_method", "cellpose-sam", "stardist", "micro_sam")
  )) %>%
  select(epoch, inst_seg_type, summary_ap, summary_recall, summary_f1) %>%
  pivot_longer(
    cols = c(summary_ap, summary_recall, summary_f1),
    names_to = "metric",
    values_to = "value"
  ) %>%
  ggplot(aes(x = epoch, y = value, color = inst_seg_type)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ metric, nrow = 1, labeller = as_labeller(score_labels), scales = "fixed") +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.1), expand = expansion(mult = c(0, 0.02))) +
  scale_color_manual(
    values = c(
      "own_method"   = "#1b9e77",
      "cellpose-sam" = "#d95f02",
      "stardist"     = "#7570b3",
      "micro_sam"    = "#e7298a"
    ),
    labels = c(
        "own_method"   = "Own Method (U-Net Based)",
        "cellpose-sam" = "Cellpose SAM",
        "stardist"     = "Stardist\n(2D_versatile_fluo)",
        "micro_sam"    = "Micro-SAM\n(Vit-B)"
      )
  ) +
  theme_cowplot() +
  background_grid() +
  labs(
    title = "Foundational Model Comparision", subtitle = "Test Data over Epochs",
    x = "Epoch",
    y = "Score (0–1)",
    color = "Method"
  )

plot_foundational_scores


## 10/10
all_chem_noisy_tail_loss <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_split/stdgreyconv_normalize_original_10_01_2025_full_img_split_weight_tail_met.csv")
all_chem_noisy_loss_plot <- create_loss_plot(all_chem_noisy_tail_loss, metric_hash = metric_hash, subtitle = "All Chem Screen Tails", xaxis = "threshold")

all_chem_noisy_hspc_met <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_split/stdgreyconv_original_10_01_2025_patches_all_chemscreen_split_weight_hspc_ap_metrics.csv")
all_chem_noisy_hspc_plot <- create_metrics_plot(df = all_chem_noisy_hspc_met, metric_hash = metric_hash, subtitle = "All Chem Screen Images (Including Noisy) HSPC", xaxis = "cellprob_threshold")
all_chem_noisy_hspc_val <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_split/crop_and_rotated/crop_and_rotated_cellcounts_10_01_2025.csv")

## 10/20
all_hspc_met <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/crop_and_rotated/stardist_cellcounts_10_22_2025.csv") |>
    mutate(inst_seg_type = "stardist")

all_hspc_plot <- create_metrics_plot(df = all_hspc_met, metric_hash = metric_hash, subtitle = "All Images (Including Noisy) HSPC", xaxis = "threshold")
all_chem_sep <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_comb_temp/crop_and_rotated/crop_and_rotated_cellcounts_10_24_2025.csv")

val_chem_sep <- all_chem_sep |>
  filter(inst_seg_type == "fps") |>
  mutate(inst_seg_type = "own_method_chem_screen")

all_key_sep <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_comb_temp/crop_and_rotated/crop_and_rotated_cellcounts_10_24_2025.csv")
val_key_sep <- all_key_sep |>
  filter(inst_seg_type == "fps") |>
  mutate(inst_seg_type = "own_method_keyence")

## 10/21-10/23 micro_sam retrain
val_hspc_micro_sam <- read_csv("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/crop_and_rotated/microsam_cellcounts_10_24_2025.csv") |>
  mutate(inst_seg_type = "micro_sam")

val_hspc_cp <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/crop_and_rotated/cellpose_sam_cellcounts_10_24_2025.csv") |>
  mutate(inst_seg_type = "cellpose_sam")

### own model validation
val_hspc_chem_screen <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_comb_temp/crop_and_rotated/crop_and_rotated_cellcounts_10_23_2025.csv")
val_hspc_keyence <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_comb_temp/crop_and_rotated/crop_and_rotated_cellcounts_10_23_2025.csv")
val_own_model <- rbind(val_hspc_chem_screen, val_hspc_keyence) |>
  filter(inst_seg_type == "fps") |>
  mutate(inst_seg_type = "own_method")


val_dfs <- list(all_hspc_met, val_hspc_micro_sam, val_own_model, val_chem_sep, val_key_sep, val_hspc_cp)
common_cols <- Reduce(intersect, lapply(val_dfs, names))
val_dfs_clean <- lapply(val_dfs, function(df) {
  select(df, all_of(common_cols))
})

# 1) Put YOUR values here
ref_df <- tibble::tribble(
  ~inst_seg_type,            ~metric,  ~value,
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

## from chatgpt
create_metrics_plot_chat <- function(df,
                                metric_hash = metric_hash,
                                subtitle = "ADD SUBTITLE HERE",
                                xaxis = "epoch",
                                p_line = F) {

  # 0) Rename implementation -> inst_seg_type (no filtering!)
  if ("implementation" %in% names(df) && !"inst_seg_type" %in% names(df)) {
    df <- dplyr::rename(df, inst_seg_type = implementation)
  }

  # Color/label maps (only the four you care about)
  color_map <- c(
    "stardist"               = "#4daf4a",
    "micro_sam"              = "#ff7f00",
    "combined"             = "#984ea3",
    "chem_screen" = "#377eb8",
    "keyence" = "#e41a1c",
    "cellpose_sam" = "#ffff33"
  )


  label_map <- c(
    "stardist"               = "StarDist",
    "micro_sam"              = "Micro-SAM",
    "combined"             = "Own Method (Combined)",
    "chem_screen" = "Own (Chem-Screen Only)",
    "keyence" = "Own (Keyence)",
    "cellpose_sam" = "Cellpose SAM"
  )

  # 1) Find columns that exist AND vary
  poss_distinct_terms <- c("threshold", "epoch", "inst_seg_type", "train_test")
  real_dist_terms <- Filter(
    function(p) p %in% names(df) && dplyr::n_distinct(df[[p]], na.rm = TRUE) > 1,
    poss_distinct_terms
  )
  message("Varying columns: ", paste(real_dist_terms, collapse = ", "))

  # 2) Summarize and pivot
  df_long <- df |>
    dplyr::group_by(dplyr::across(dplyr::all_of(real_dist_terms))) |>
    dplyr::summarise(
      total_tp = sum(tp, na.rm = TRUE),
      total_fp = sum(fp, na.rm = TRUE),
      total_fn = sum(fn, na.rm = TRUE),
      summary_ap     = total_tp / pmax(total_tp + total_fp, 1e-9),
      summary_recall = total_tp / pmax(total_tp + total_fn, 1e-9),
      summary_tp = mean(tp, na.rm = TRUE),
      summary_fp = mean(fp, na.rm = TRUE),
      summary_fn = mean(fn, na.rm = TRUE),
      summary_f1 = 2 * (summary_ap * summary_recall) / pmax(summary_ap + summary_recall, 1e-9),
      .groups = "drop"
    ) |>
    tidyr::pivot_longer(
      cols = dplyr::starts_with("summary_"),
      names_to = "metric",
      values_to = "value"
    ) |>
    dplyr::mutate(
      metric = sub("^summary_", "", metric),
      facet_row = dplyr::case_when(
        metric %in% c("ap", "recall", "f1") ~ "Score",
        metric %in% c("tp", "fp", "fn")     ~ "Count",
        TRUE ~ "Other"
      )
    )

  # 3) Choose xvar/xname
  pickable <- intersect(c("epoch","cellprob_threshold","threshold"), real_dist_terms)
  if (xaxis %in% pickable) {
    xvar <- xaxis
  } else if (length(pickable)) {
    xvar <- pickable[[1]]
  } else {
    stop("No suitable x variable found (need one of epoch, cellprob_threshold, threshold with >1 unique values).")
  }
  xname <- switch(xvar,
                  epoch              = "Epoch",
                  cellprob_threshold = "Cell Probability Threshold",
                  threshold          = "I.O.U Threshold")

  # 4) Fix threshold / cellprob_threshold to 0.5 when not on x-axis
  if (xvar != "threshold" && "threshold" %in% names(df_long)) {
    df_long <- dplyr::filter(df_long, threshold == 0.5)
  }
  if (xvar != "cellprob_threshold" && "cellprob_threshold" %in% names(df_long)) {
    df_long <- dplyr::filter(df_long, cellprob_threshold == 0.5)
  }

  # 5) Optional aesthetics (only if they vary)
  color_var    <- if ("inst_seg_type" %in% real_dist_terms) "inst_seg_type" else NULL
  linetype_var <- if ("train_test"     %in% real_dist_terms) "train_test"     else NULL
  print(color_var)
  aes_args <- list(x = as.name(xvar), y = quote(value))
  if (!is.null(color_var))    aes_args$colour   <- as.name(color_var)
  if (!is.null(linetype_var)) aes_args$linetype <- as.name(linetype_var)
  mapping <- do.call(ggplot2::aes, aes_args)

  # Build a dynamic color scale only for present levels
  scale_color_dynamic <- NULL
  if (!is.null(color_var) && "inst_seg_type" %in% names(df_long)) {
    present <- intersect(names(color_map), unique(df_long$inst_seg_type))
    if (length(present)) {
      scale_color_dynamic <- ggplot2::scale_color_manual(
        values = color_map[present],
        labels = label_map[present],
        drop   = TRUE
      )
    }
  }

  # 6) Plots
  p_score <- ggplot2::ggplot(dplyr::filter(df_long, facet_row == "Score"), mapping) +
    ggplot2::geom_line(show.legend = TRUE) +
    ggplot2::facet_wrap(~factor(metric, c("ap", "recall", "f1")),
                        labeller = ggplot2::as_labeller(metric_hash),
                        scales = "fixed") +
    cowplot::theme_cowplot() +
    cowplot::background_grid() +
    ggplot2::theme(axis.title.x = ggplot2::element_blank()) +
    ggplot2::labs(y = "Average across Files")

  if (!is.null(scale_color_dynamic)) p_score <- p_score + scale_color_dynamic

  if (p_line == T) {
    p_score <- p_score +
      ggplot2::geom_hline(
        data = ref_df,
        ggplot2::aes(yintercept = value, colour = inst_seg_type),
        linetype = "dashed",
        linewidth = 0.6,
        inherit.aes = FALSE,
        show.legend = FALSE
      )
  }

  p_count <- ggplot2::ggplot(dplyr::filter(df_long, facet_row == "Count"), mapping) +
    ggplot2::geom_line() +
    ggplot2::facet_wrap(~factor(metric, c("tp", "fp", "fn")),
                        labeller = ggplot2::as_labeller(metric_hash),
                        scales = "fixed") +
    cowplot::theme_cowplot() +
    cowplot::background_grid() +
    ggplot2::labs(x = xname,
                  y = "Average across Files",
                  linetype = "Train/Test Split",
                  color = "Instance Type")

  if (!is.null(scale_color_dynamic)) p_count <- p_count + scale_color_dynamic

  final_plot <- (p_score / p_count) +
    patchwork::plot_layout(guides = "collect") +
    patchwork::plot_annotation(
      title = "Metrics: HSPCs Instance Segmentation",
      subtitle = subtitle
    ) &
    ggplot2::theme(legend.position = "right")

  return(final_plot)
}



val_df_comb <- do.call(rbind, val_dfs_clean)
val_comb_plot <- create_metrics_plot_chat(df = val_df_comb, metric_hash = metric_hash, subtitle = "Validation Across Foundation Methods", xaxis = "threshold", p_line = T)

all_chem_noisy_hspc_val <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_split/crop_and_rotated/crop_and_rotated_cellcounts_10_01_2025.csv")

## just loading in small patch height only keyence images
keyence_small_patch <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/output/stdgreyconv_original_10_29_2025_patches_small_weight_hspc_ap_metrics.csv")
keyence_small_patch_plot <- create_metrics_plot_chat(df = keyence_small_patch, metric_hash = metric_hash, subtitle = "Validation Across Foundation Methods", xaxis = "epoch", p_line = T)

ks <- keyence_small_patch |>
  filter(threshold == 0.5) |>
  filter(train_test == "test") |>
  select("file", "epoch", "ap", "tp", "fp", "fn", "inst_seg_type") |>
  group_by(threshold, inst_seg_type) |>
  summarise(
    ap = sum(tp) / (sum(tp) + sum(fp)),
    recall = sum(tp) / (sum(tp) + sum(fn)),
    f1 =(2 * (ap * recall) / (ap + recall))
  ) |>
  pivot_longer(
    cols = c(ap, recall, f1),
    names_to = "metric",
    values_to = "value"
  ) |>
  mutate(metric = factor(metric, levels = c("ap", "recall", "f1"))) |>
  ggplot(aes(x = threshold, y = value, colour = inst_seg_type)) +
  facet_wrap(~ metric, labeller = as_labeller(metric_hash)) +
  geom_line()


all_chem_noisy_hspc_val_plot <- all_chem_noisy_hspc_val |>
  group_by(threshold) |>
  summarise(
    sum_tp = sum(tp, na.rm = T),
    sum_fp = sum(fp, na.rm = T),
    sum_fn = sum(fn, na.rm = T),
    .groups = "drop"
  ) |>
  mutate(
    avg_prec = sum_tp / (sum_tp + sum_fp),
    avg_recall = sum_tp / (sum_tp + sum_fn),
    avg_f1 = 2*avg_prec*avg_recall/(avg_prec + avg_recall)) |>
  pivot_longer(cols = c("avg_prec", "avg_recall", "avg_f1"),
               names_to = "Metric",
               values_to = "Value") |>
  ggplot(aes(x = threshold, y = Value, col = Metric)) +
  theme_cowplot() +
  geom_line() +
  labs(subtitle = "Validation Images of Full Chem Screen Images (Noisy Included",
       y = "Metric",
       x = "IOU Threshold")
