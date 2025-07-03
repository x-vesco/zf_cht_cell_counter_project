## purpose: comparing the different forms of instance segmenation on ground truth data + in training loop
library(tidyverse)

## first on ground truth data
gtruth_inst <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/comparing_instance_seg_metrics_070225.csv")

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

metric_hash <- c(
  'ap'="Precision",
  'tp'="True Positive",
  'fp'="False Positive",
  'fn'="False Negative",
  'arecall'="Recall",
  'af1' = "F-1 Score")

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



inst_long_met |>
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
    size = 5,
    alpha = 0.5
  )

### NOW FOCUSING ON TRAINING DATA --- WAY DIFF STORY NUMBERS ARE LOW
weighted_train_data <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_none_of_above_07_02_2025_hspc_temp_train_test_withweights_met.csv")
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




