## purpose: comparing the different forms of instance segmenation on ground truth data + in training loop
library(tidyverse)

## first on ground truth data
gtruth_inst <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_070225.csv")

metric_hash <- c(
  'ap'="Precision",
  'tp'="True Positive",
  'fp'="False Positive",
  'fn'="False Negative",
  'arecall'="Recall",
  'af1' = "F-1 Score",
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
  mutate(avg_per_metric_thresh = round(base::mean(value, na.rm=TRUE),2)) |>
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

create_metrics_plot <- function(df,
                                metric_hash = metric_hash,
                                subtitle = "ADD SUBTITLE HERE") {
  sum_stats <- df |>
    mutate(
      arecall = if_else((tp + fn) > 0, tp / (tp + fn), 0),
      af1 = if_else((ap + arecall) > 0, (2 * ap * arecall) / (ap + arecall), 0)
    ) |>
    group_by(threshold, epoch, inst_seg_type, train_test) |>
    summarise(
      avg_ap = base::mean(ap, na.rm=T),
      sd_ap = sd(ap, na.rm=T),
      avg_tp = base::mean(tp, na.rm=T),
      avg_fp = base::mean(fp, na.rm=T),
      sd_fp = sd(fp, na.rm=T),
      avg_fn = base::mean(fn, na.rm=T),
      sd_fn = sd(fn, na.rm=T),
      avg_arecall = base::mean(arecall, na.rm=T),
      sd_arecall = sd(arecall, na.rm=T),
      avg_af1 = base::mean(af1, na.rm=T),
      sd_af1 = sd(af1, na.rm=T))


  sum_stats_long <- sum_stats |>
    pivot_longer(
      cols = starts_with("avg_") | starts_with("sd_"),
      names_to = c("stat", "metric"),
      names_pattern = "(avg|sd)_(.*)",
      values_to = "value"
    ) |>
    pivot_wider(
      names_from = stat,
      values_from = value
    ) |>
    distinct(threshold, epoch, inst_seg_type, train_test, metric, avg, sd)

  ofive_sum_stats <- sum_stats_long |> filter(threshold == 0.5)
  ofive_sum_stats_plot <- ggplot(ofive_sum_stats, aes(x = epoch, y = avg, color = inst_seg_type, linetype = train_test)) +
    geom_line() +
    facet_wrap(~metric, labeller = as_labeller(metric_hash), scales = "free_y") +
    theme_minimal() +
    labs(title = "Metrics: HSPCs Instance Segmentation (I.U.O >= 0.5)",
         subtitle = subtitle,
         x = "Epoch",
         y = "Average across Files",
         linetype = "Train/Test Split") +
    scale_color_manual(
      values = c("connected_comp" = "#1b9e77", "watershed_no_rmv" = "#7570b3", "watershed_min_4" = "chocolate4"),
      labels = c("connected_comp" = "Connected\nComponents", "watershed_no_rmv" = "Watershed", "watershed_min_4" = "Watershed \n (n pixels >= 4)")
    )

  return(ofive_sum_stats_plot)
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
    geom_line(size=1) +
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


# unf.train_unet(new_crop_hspc,
#                model_dir,
#                output_path,
#                aug_type='original_hspcs',
#                rgb_to_grey='rgb',
#                train_aug_multiply = 3,
#                batch_size = 32,
#                learning_rate = 3e-4,
#                epochs = 100,
#                fract_cell_threshold=0.7,
#                needs_interpol = False,
#                mask_type="hspc",
#                weighted_BCEWithLogitsLoss = True)

### NOW FOCUSING ON TRAINING DATA --- WAY DIFF STORY NUMBERS ARE LOW
wgt_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_07_2025_hspc_temp_train_test_withweights_ap_metrics.csv")
wgt_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_07_2025_hspc_temp_train_test_withweights_met.csv")

wgt_ap_plot <- create_metrics_plot(df = wgt_ap_metrics, metric_hash = metric_hash, subtitle = "Non-Cropped Full CHT Regions (1024x1024)")
wgt_loss_dc_plot <- create_loss_plot(df = wgt_losses, metric_hash = metric_hash, subtitle = "Non-Cropped Full CHT Regions (1024x1024)")

crop_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_08_2025_patches_hspcs_cht_split_withweights_ap_metrics.csv")
crop_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_hspcs_07_08_2025_patches_hspcs_cht_split_withweights_met.csv")

crop_ap_plot <- create_metrics_plot(df = crop_ap_metrics, metric_hash = metric_hash, subtitle = "Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
crop_loss_dc_plot <- create_loss_plot(df = crop_losses, metric_hash = metric_hash, subtitle = "Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")

comb_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_10_2025_chem_stitched_10x_comb_weight_ap_metrics.csv")
comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_10_2025_chem_stitched_10x_comb_weight_met.csv")

comb_ap_plot <- create_metrics_plot(df = comb_ap_metrics, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched \n Overlapping (25%) CHT-Cropped Tiles (~128x128 pix)")
comb_loss_dc_plot <- create_loss_plot(df = comb_losses, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched \n Overlapping (25%) CHT-Cropped Tiles (~128x128 pix)")


## want to see if any particular imgtype was "training" better
comb_ap_metrics_10x_stitch <- comb_ap_metrics |>
  filter(str_detect(file, "^runx_mcherry"))
comb_ap_metrics_cs <- comb_ap_metrics |>
  filter(!str_detect(file, "^runx_mcherry"))

comb_ap_10x_stitch_plot <- create_metrics_plot(df = comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nOnly 10x Stitch Tiles")
comb_ap_chemscreen_plot <- create_metrics_plot(df = comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nOnly Chem Screen Tiles")


seq_10x_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_stitched_10x_hspcs_patch_split_weight_ap_metrics.csv")
seq_10x_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_stitched_10x_hspcs_patch_split_weight_met.csv")
seq_10x_ap_plot <- create_metrics_plot(df = seq_10x_ap_metrics, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")
seq_10x_loss_dc_plot <- create_loss_plot(df = seq_10x_losses, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 1: 10X Stitch Images")

seq_chem_screen_ap_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_chem_screen_hspcs_patch_split_weight_ap_metrics.csv")
seq_chem_screen_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_hspcs_07_10_2025_chem_screen_hspcs_patch_split_weight_met.csv")
seq_chem_screen_ap_plot <- create_metrics_plot(df = seq_chem_screen_ap_metrics, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")
seq_chem_screen_loss_dc_plot <- create_loss_plot(df = seq_chem_screen_losses, metric_hash = metric_hash, subtitle = "10X Stitch --> Chem Screen HSPCs Segmentation Training\nLoop 2: Chem Screen Images")

att_comb_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/att_unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_ap_metrics.csv")
att_comb_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/att_unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_met.csv")

att_comb_ap_plot <- create_metrics_plot(df = att_comb_metrics, metric_hash = metric_hash, subtitle = "Attention U-Net: Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
att_comb_loss_dc_plot <- create_loss_plot(df = att_comb_losses, metric_hash = metric_hash, subtitle = "Attention U-Net: Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")

att_comb_ap_metrics_10x_stitch <- att_comb_metrics |>
  filter(str_detect(file, "^runx_mcherry"))
att_comb_ap_metrics_cs <- att_comb_metrics |>
  filter(!str_detect(file, "^runx_mcherry"))

att_comb_ap_10x_stitch_plot <- create_metrics_plot(df = att_comb_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nAttention U-Net: Only 10x Stitch Tiles")
att_comb_ap_chemscreen_plot <- create_metrics_plot(df = att_comb_ap_metrics_cs, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nAttention U-Net: Only Chem Screen Tiles")

## SMALL UNET
small_unet_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/small_UNet_stdgreyconv_original_07_14_2025_chem_stitched_10x_comb_weight_ap_metrics.csv")
small_unet_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/small_UNet_stdgreyconv_original_07_14_2025_chem_stitched_10x_comb_weight_met.csv")


small_unet_ap_plot <- create_metrics_plot(df = small_unet_metrics, metric_hash = metric_hash, subtitle = "Small U-Net: Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
small_unet_loss_dc_plot <- create_loss_plot(df = small_unet_losses, metric_hash = metric_hash, subtitle = "Small U-Net: Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")

small_unet_ap_metrics_10x_stitch <- small_unet_metrics |>
  filter(str_detect(file, "^runx_mcherry"))
small_unet_ap_metrics_cs <- small_unet_metrics |>
  filter(!str_detect(file, "^runx_mcherry"))

small_unet_ap_10x_stitch_plot <- create_metrics_plot(df = small_unet_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nSmall U-Net: Only 10x Stitch Tiles")
small_unet_ap_chemscreen_plot <- create_metrics_plot(df = small_unet_ap_metrics_cs, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nSmall U-Net: Only Chem Screen Tiles")


## R2UNET
r2unet_metrics <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/r2unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_ap_metrics.csv")
r2unet_losses <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/r2unet_stdgreyconv_original_07_11_2025_chem_stitched_10x_comb_weight_met.csv")

r2unet_ap_plot <- create_metrics_plot(df = r2unet_metrics, metric_hash = metric_hash, subtitle = "R2-UNet: Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")
r2unet_loss_dc_plot <- create_loss_plot(df = r2unet_losses, metric_hash = metric_hash, subtitle = "R2-UNet: Overlapping (25%) CHT-Cropped Tiles (~96x96 pix)")

r2unet_ap_metrics_10x_stitch <- r2unet_metrics |>
  filter(str_detect(file, "^runx_mcherry"))
r2unet_ap_metrics_cs <- r2unet_metrics |>
  filter(!str_detect(file, "^runx_mcherry"))

r2unet_ap_10x_stitch_plot <- create_metrics_plot(df = r2unet_ap_metrics_10x_stitch, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nR2-UNet: Only 10x Stitch Tiles")
r2unet_ap_chemscreen_plot <- create_metrics_plot(df = r2unet_ap_metrics_cs, metric_hash = metric_hash, subtitle = "Combined Chem Screen and 10X Stitched\nR2-UNet: Only Chem Screen Tiles")
