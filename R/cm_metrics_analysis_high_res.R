##purpose: to visualize the results of rerunning the high res models utilizing confusion matrix metrics to find
##         suitable models for further training and visualization
library(tidyverse)
# Creates AP, Recall, and F1 score curves for given thresholds from csv of confusion matrix metrics outputs
#'
#' @param x df from csv of confusion matrix metrics from high_res_cm_metrics_loop.py (some variables need to start with ap, recall, f1)
#' @param y
#' @return a list of dfs for AP, Recall, and F1 score with values for each threshold
#' @examples
#'
#'
#'

param_names = c("starting_model", "learning_rate", "flow_threshold", "cellprob_threshold", "epoch")

create_curves_cm <- function(df_cm_results) {
  ap_curves <- df_cm_results |>
    pivot_longer(
      cols = starts_with("ap"),
      names_to = "ap_thresh",
      values_to = "ap_value"
    ) |>
    mutate(ap_thresh = as.double(sub(".*_", "", ap_thresh)))

   recall_curves <- df_cm_results |>
    pivot_longer(
      cols = starts_with("recall"),
      names_to = "recall_thresh",
      values_to = "recall_value"
    ) |>
    mutate(recall_thresh = as.double(sub(".*_", "", recall_thresh)))

    f1_curves <- df_cm_results |>
    pivot_longer(
      cols = starts_with("f1"),
      names_to = "f1_thresh",
      values_to = "f1_value"
    ) |>
    mutate(f1_thresh = as.double(sub(".*_", "", f1_thresh)))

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


x <- create_curves_cm(hr_cm_train)
y <- create_curves_cm(hr_cm_test)

## adding test and train label so can visualize into graphs
hr_cm_test_labeled <- add_train_test_label(hr_cm_test, type = "test")
hr_cm_train_labeled <- add_train_test_label(hr_cm_train, type = "train")

## join into one df to visualize epoch over f1s
hr_cm_epoch_df <- left_join(hr_cm_train_labeled, hr_cm_test_labeled, by = param_names)

unique_combinations <- hr_cm_epoch_df %>%
  distinct(starting_model, learning_rate)

epoch_f1_0.5_plots <- map2(
  unique_combinations$starting_model,
  unique_combinations$learning_rate,
  function(starting_model, learning_rate) {
    # Filter the dataframe for the specific combination
    filtered_df <- hr_cm_epoch_df %>%
      filter(
        starting_model == !!starting_model,  #  argument passed by map2
        learning_rate == !!learning_rate    #  argument passed by map2
      )

    # Generate the plot
    x <- create_epoch_graph(filtered_df, threshold = "0.5")
    return(x)
  }
)

