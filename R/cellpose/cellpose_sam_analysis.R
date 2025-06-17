##purpose: to visualize the results of rerunning the high res models utilizing confusion matrix metrics to find
##         suitable models for further training and visualization
library(tidyverse)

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

# summaries for all metrics
avg_ap <- summarize_metric(base_sam_df, "ap")
avg_recall <- summarize_metric(base_sam_df, "recall")
avg_f1 <- summarize_metric(base_sam_df, "f1")

averages <- bind_rows(avg_ap, avg_recall, avg_f1)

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
print(p)
}
