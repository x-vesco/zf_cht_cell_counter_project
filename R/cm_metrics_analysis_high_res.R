##purpose: to visualize the results of rerunning the high res models utilizing confusion matrix metrics to find
##         suitable models for further training and visualization
library(tidyverse)

## vector of parameters
param_names = c("starting_model", "learning_rate", "flow_threshold", "cellprob_threshold", "epoch")

# Creates AP, Recall, and F1 score curves for given thresholds from csv of confusion matrix metrics outputs
#'
#' @param x df from csv of confusion matrix metrics from high_res_cm_metrics_loop.py (some variables need to start with ap, recall, f1)
#' @param y
#' @return a list of dfs for AP, Recall, and F1 score with values for each threshold
#' @examples
#'
#'
#'
create_curves_cm <- function(df_cm_results) {
  ap_curves <- df_cm_results |>
    pivot_longer(
      cols = starts_with("ap"),
      names_to = "threshold",
      values_to = "value"
    ) |>
    mutate(threshold = as.double(sub(".*_", "", threshold)))

   recall_curves <- df_cm_results |>
    pivot_longer(
      cols = starts_with("recall"),
      names_to = "threshold",
      values_to = "value"
    ) |>
    mutate(threshold = as.double(sub(".*_", "", threshold)))

    f1_curves <- df_cm_results |>
    pivot_longer(
      cols = starts_with("f1"),
      names_to = "threshold",
      values_to = "value"
    ) |>
    mutate(threshold = as.double(sub(".*_", "", threshold)))

    return(list(ap = ap_curves, recall = recall_curves, f1 = f1_curves))
}

add_train_test_label <- function(df, type) {
  # type needs to be string
  if (!is.character(type) & length(type) != 1) {
    stop("Type must be a single string value.")
  }
  # add_label with type
  include <- setdiff(colnames(df), param_names)
  lab_df <- df %>%
    rename_with(~ paste0(.x, "_", type), all_of(include))

  return(lab_df)
}


hr_cm_train <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_confusion_metrics_train.csv")
hr_cm_test <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_confusion_metrics_test.csv")


list_curves <- create_curves_cm(hr_cm_train)

ap <- as_tibble(list_curves[[1]]) |>
  mutate(metric = "ap") |>
  select(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, threshold, metric, value, epoch, f1_score_0.5)

recall <- as_tibble(list_curves[[2]]) |>
  mutate(metric = "recall") |>
  select(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, threshold, metric, value, epoch, f1_score_0.5)


f1_score <- as_tibble(list_curves[[3]]) |>
  mutate(metric = "f1") |>
  select(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, threshold, metric, value, epoch)

map_f1_0.5 <- recall |>
  select(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, f1_score_0.5) |>
  distinct() |>
  left_join(f1_score, by = param_names) |>
  select(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, threshold, metric, value, epoch, f1_score_0.5)


combined_df <- bind_rows(ap, recall, map_f1_0.5)



## adding test and train label so can visualize into graphs
hr_cm_test_labeled <- add_train_test_label(hr_cm_test, type = "test")
hr_cm_train_labeled <- add_train_test_label(hr_cm_train, type = "train")

## join into one df to visualize epoch over f1s
hr_cm_epoch_df <- left_join(hr_cm_train_labeled, hr_cm_test_labeled, by = param_names)

unique_combinations <- combined_df %>%
  distinct(starting_model, learning_rate)

combined_graph_0.5_plots <- map2(
  unique_combinations$starting_model,
  unique_combinations$learning_rate,
  function(starting_model, learning_rate) {
    # Filter the DataFrame for the specific combination
    filtered_df <- combined_df %>%
      filter(
        starting_model == !!starting_model,  # argument passed by map2
        learning_rate == !!learning_rate     # argument passed by map2
      ) |>
      mutate(ft_cb = paste0("FT: ", flow_threshold, " CP:", cellprob_threshold, " E:", epoch),
      threshold = as.numeric(threshold),
      value = as.numeric(value))

    chosen_epochs <- filtered_df %>%
        group_by(flow_threshold, cellprob_threshold) %>%
        slice_max(order_by = f1_score_0.5, n = 1) %>%
        select(flow_threshold, cellprob_threshold, starting_model, learning_rate, epoch) %>%
        ungroup()

      # Filter the data to keep only the rows corresponding to the chosen epochs
    best_model_df <- filtered_df %>%
        semi_join(chosen_epochs, by = c("flow_threshold", "cellprob_threshold", "starting_model", "learning_rate", "epoch"))

    print(best_model_df$ft_cb)

    # Generate the plot
    plot <- ggplot(best_model_df, aes(x = threshold, y = value, color = metric, linetype = metric)) +
      geom_line(size = 1) +
      facet_wrap(~ft_cb) +
      labs(
        title = paste("AP, Recall, and F1 for:", starting_model, "LR:", learning_rate),
        x = "Threshold",
        y = "Metric Value",
        color = "Metric",
        linetype = "Metric"
      )
    return(plot)
  }
)

f1_over_epochs <- map2(
  unique_combinations$starting_model,
  unique_combinations$learning_rate,
  function(starting_model, learning_rate) {
    # Filter the DataFrame for the specific combination
    filtered_df <- hr_cm_epoch_df %>%
      filter(
        starting_model == !!starting_model,  # argument passed by map2
        learning_rate == !!learning_rate     # argument passed by map2
      )

    # Create the plot
    x <- create_epoch_graph(filtered_df, threshold = 0.5)
    return(x)
  }
)
