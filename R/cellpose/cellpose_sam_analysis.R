##purpose: to visualize the results of rerunning the high res models utilizing confusion matrix metrics to find
##         suitable models for further training and visualization
library(tidyverse)
library(cowplot)

## vector of parameters
param_names = c("flow_threshold", "cellprob_threshold")

# Creates AP, Recall, and F1 score curves for given thresholds from csv of confusion matrix metrics outputs
#'
#' @param x df from csv of confusion matrix metrics from high_res_cm_metrics_loop.py (some variables need to start with ap, recall, f1)
#' @param y
#' @return a list of dfs for AP, Recall, and F1 score with values for each threshold
#' @examples
#'
#'
#'
base_sam_df <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/sam_cellpose_base_by_params061725.csv")

summarize_metric <- function(df, metric_prefix) {
  df |>
    pivot_longer(
      cols = starts_with(metric_prefix),
      names_to = "threshold",
      values_to = "value"
    ) |>
    mutate(
      threshold = as.double(sub(".*_", "", threshold)),
      metric = metric_prefix
    ) |>
    group_by(flow_threshold, cellprob_threshold, threshold, metric) |>
    mutate(avg_value = mean(value, na.rm = TRUE),
           sigma = var(value, na.rm = TRUE)) |>
    distinct(flow_threshold, cellprob_threshold, threshold, metric, avg_value, sigma)
}
heatplot_across_sam_param <- function(df) {
    # summaries for all metrics
    avg_ap <- summarize_metric(df, "ap")
    avg_recall <- summarize_metric(df, "recall")
    avg_f1 <- summarize_metric(df, "f1")

    averages <- bind_rows(avg_ap, avg_recall, avg_f1)

    plots <- list()
    for (i in unique(averages$threshold)) {
        thresh <- averages |> filter(threshold == i)
        title <- paste0("Base Cellpose-SAM on 51 HSPC images (IoU =", i,")")
        p <- ggplot(thresh,
               aes(x = factor(cellprob_threshold),
                   y = factor(flow_threshold),
                   fill = avg_value)) +
          geom_tile(colour = "white", linewidth = 0.4) +
          geom_text(aes(label = sprintf("%.3f", avg_value)), size = 3) +   # value labels
          facet_wrap(~ metric, nrow = 1) +
          scale_fill_viridis_c(option = "C", name = "Avg\nvalue") +
          labs(x = "Cell-probability threshold",
               y = "Flow threshold",
               title = title) +
          theme_minimal(base_size = 12) +
          theme(panel.grid = element_blank())
        plots[[as.character(i)]] <- p
        append(plots, p)
    }
    return(plots)
}

plot_heatmap_no_train_sam <- heatplot_across_sam_param(base_sam_df)

## NOW FOCUSING ON TRAINED DATA
fix_uneven_csv_sam <- function(csv_path) {
    df <- read_csv(csv_path)
    train_sam_slices <- list()
    s_idx <- 1
    for (k in 1:nrow(df)) {
      if ((k+3) %% 4 == 0) {
        params <- df[k, 1:5]
        data_025 <- df[k+1, 6:11]
        data_050 <- df[k+2, 12:17]
        data_075 <- df[k+3, 18:23]
        one_slice <- cbind(params, data_025, data_050, data_075)
        train_sam_slices[[s_idx]] <- one_slice
        s_idx <- s_idx+1
      }
    }
    clean_df <- do.call(rbind, train_sam_slices)
    return(clean_df)
}

epoch_plots_sam <- function(df, title_end = "") {
  # Get all metric columns with pattern: <metric>_<threshold>
  metric_columns <- colnames(df) %>%
    str_subset("^(ap|tp|fp|fn|recall|f1_score)_")

  uniq_metric_thresh <- tibble(
    var = metric_columns,
    metric = sub("_[^_]+$", "", metric_columns),
    thresh = sub(".*_", "", metric_columns)
  ) %>%
    distinct(metric, thresh, var)

  over_epoch_train <- map2(.x = uniq_metric_thresh$thresh, .y = uniq_metric_thresh$metric, .f = function(thresh, metric) {
    metric_labels <- c(
      "ap" = "Average Precision",
      "tp" = "True Positives",
      "fp" = "False Positives",
      "fn" = "False Negatives",
      "recall" = "Recall",
      "f1_score" = "F1 Score"
    )
    met_name <- if (!is.null(metric_labels[[metric]])) {
      metric_labels[[metric]]
    } else {
      paste("Metric:", metric)
    }
    title <- paste("Cellpose SAM Training Results", title_end)
    subtitle <- paste(met_name, "at I.O.U >=", thresh, "on Test Images")
    y_name <- paste0(met_name," (I.O.U >= ", thresh, ")")
    var_of_int <- paste0(metric,"_",thresh)

    ggplot(df, aes(x = epoch, y = .data[[var_of_int]], color = factor(learning_rate))) +
      facet_grid(cellprob_threshold ~ flow_threshold,
                 labeller = labeller(
                   flow_threshold = c("0" = "Flow: 0", "1" = "Flow: 1", "2" = "Flow: 2"),
                   cellprob_threshold = c("-2" = "CellProb: -2", "0" = "CellProb: 0", "-1" = "CellProb: -1")
                 )) +
      geom_jitter(width = 5, height = 0) +
      geom_line(alpha = 0.8) +
      labs(
        title = title,
        subtitle = subtitle,
        x = "Epoch",
        y = y_name,
        color = "Learning Rate"
      ) +
      theme_bw()
  }) |>
    set_names((paste0(uniq_metric_thresh$thresh,"_", uniq_metric_thresh$metric)))
  return(over_epoch_train)
}

train_sam_df <- fix_uneven_csv_sam("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cpsam_061825_loop_results.csv")
high_lr_no_crop_plots <- epoch_plots_sam(train_sam_df, title_end = "Not Cropped to CHT / High LRs")

### NOW FOCUSING ON TRAINING AT 06/25 with lower LR and bounding box to ROI
low_lr_sam <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cpsam_062425_loop_results.csv") |>
  select(-train_loss)
low_further_sam <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cpsam_062525_loop_results.csv") |>
  select(-train_loss)

low_lr_crop_plots <- epoch_plots_sam(low_lr_sam, title_end = "Cropped to CHT / Low LRs")

low_lr_crop_plots <- epoch_plots_sam(low_lr_sam, title_end = "Cropped to CHT / Low LRs")

uniq_selections <- colnames(low_lr_sam[1:5])

chosen_further_epoch <- low_lr_sam |>
  filter(ap_0.5 >= 0.1 & recall_0.5 >= 0.1 & f1_score_0.5 >= 0.1) |>
  distinct(across(all_of(uniq_selections)), .keep_all = TRUE)

tested_params <- chosen_further_epoch[1:4] |> distinct()
write_csv(tested_params, "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cpsam_0624_all_metrics_abv_0.1.csv")

param_names <- colnames(tested_params)
tested_params_one_var <- tested_params |>
  unite("all_param", all_of(param_names), sep = "_", remove = FALSE)

# Add combined param column to full dataset
all_low_lr_sam <- bind_rows(low_lr_sam, low_further_sam) |>
  group_by(across(all_of(param_names))) |>
  filter(any(epoch ==  400)) |>
  ungroup()

further_training_plots <- epoch_plots_sam(all_low_lr_sam, title_end = "Further Training: Cropped to CHT / Low LRs")
