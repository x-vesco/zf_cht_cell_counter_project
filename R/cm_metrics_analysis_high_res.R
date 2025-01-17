##purpose: to visualize the results of rerunning the high res models utilizing confusion matrix metrics to find
##         suitable models for further training and visualization
roxygen2::roxygenise()

# Creates AP, Recall, and F1 score curves for given thresholds from csv of confusion matrix metrics outputs
#'
#' @param x df from csv of confusion matrix metrics from high_res_cm_metrics_loop.py (some variables need to start with ap, recall, f1)
#' @param y
#' @return a list of dfs for AP, Recall, and F1 score with values for each threshold
#' @examples
#'
#'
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


library(tidyverse)
hr_cm_train <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_confusion_metrics_train.csv")
hr_cm_test <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_confusion_metrics_test.csv")

x <- create_curves_cm(hr_cm_train)
y <- create_curves_cm(hr_cm_test)

