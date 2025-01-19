## Purpose: Visualize the effect of certain cellpose hyperperameters on low-res trained models' accuracy

## loading necessary packages
library(tidyverse)
library(ggtext)
## adding an output file from ~/xavier_workspace/cellpose_r_modeling/scripts/python/opt_low_res_images_loop.npy
if (file.exists("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_cellpose_opt_loop_results.csv")) {
  print("Training Results are Found")
} else {
  cat("Cellpose output csv is not in correct location\n",
      "Should be found at:\n",
      "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_cellpose_opt_loop_results.csv")
}


## should be 720x9
training_results <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_cellpose_opt_loop_results.csv")

## factorizing certain hyperparameters
training_results$starting_model <- as.factor(training_results$starting_model)
training_results$cellprob_threshold <- as.factor(training_results$cellprob_threshold)
training_results$learning_rate <- as.factor(training_results$learning_rate)
training_results$epoch <- as.factor(training_results$epoch)
training_results$flow_threshold <- as.factor(training_results$flow_threshold)


## filtering only those hyperparameters with accuracy above -500 for both train and test data
training_results_epoch <- training_results |>
  filter(
    !is.infinite(avg_accuracy_train) &
      !is.infinite(avg_accuracy_test) &
      !is.na(avg_accuracy_train) &
      !is.na(avg_accuracy_test) &
      !is.nan(avg_accuracy_train) &
      !is.nan(avg_accuracy_test)
  ) |>
  group_by(starting_model, learning_rate, flow_threshold, cellprob_threshold) |>
  mutate(max_avg_acc_test = max(avg_accuracy_test),
         max_avg_acc_train = max(avg_accuracy_train)) |>
  ungroup() |>
  filter(max_avg_acc_test >= -500 & max_avg_acc_train >= -500) |>
  distinct(starting_model, learning_rate, flow_threshold, cellprob_threshold)

## from 12/11 -- adding in those models that were ran to gain all even values from 2-40 epochs for each hyperparamater
further_training_hyper <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_cellpose_performing_model_results.csv")

## factorizing certain hyperparameters
further_training_hyper$starting_model <- as.factor(further_training_hyper$starting_model)
further_training_hyper$cellprob_threshold <- as.factor(further_training_hyper$cellprob_threshold)
further_training_hyper$learning_rate <- as.factor(further_training_hyper$learning_rate)
further_training_hyper$epoch <- as.factor(further_training_hyper$epoch)
further_training_hyper$flow_threshold <- as.factor(further_training_hyper$flow_threshold)

## putting together into one df -- all epochs ran for given model
all_epochs_training <- rbind(training_results,further_training_hyper)

default_lr <- .01
default_ft <- 0.4
default_cp <- 0

create_epoch_graph <- function(df, threshold) {

  param_names = c("starting_model", "learning_rate", "flow_threshold", "cellprob_threshold", "epoch")

  # Title
  title_text <- paste0(
    "Model: ", substr(unique(df$starting_model), 1, 9),
    " | LR: ", unique(df$learning_rate),
    " | F1 Scores (At IOU Threshold = 0.5)"
  )


  # Pivot longer to reshape the data
  df_long <- df |>
    pivot_longer(
      cols = c(f1_score_0.5_test, f1_score_0.5_train),
      names_to = "measure",
      values_to = "f1_score"
    )

  def_longer  <- df_long |>
    drop_na(f1_score) |>
    distinct(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, measure, f1_score, .keep_all = TRUE) |>
    mutate(ft_cb = paste0("Flow Thresh: ", flow_threshold, " Cell Prob: ", cellprob_threshold))


  plot <- def_longer |>
    ggplot(aes(x = epoch, y = f1_score, color = measure)) +
    geom_point(size = 3, aes(shape = measure)) +
    facet_wrap(~ ft_cb) +
    scale_color_manual(
      values = c("f1_score_0.5_test" = "blue", "f1_score_0.5_train" = "red"),
      labels = c("Test", "Train")
    ) +
    labs(
      title = title_text,
      x = "Epoch",
      y = "F1 Score",
      color = "Measure",
      shape = "Measure"
    )


  return(plot)
}

create_epoch_graph_just_train <- function(df, threshold) {

  param_names = c("starting_model", "learning_rate", "flow_threshold", "cellprob_threshold", "epoch")

  # Title
  title_text <- paste0(
    "Model: ", substr(unique(df$starting_model), 1, 9),
    " | LR: ", unique(df$learning_rate),
    " | F1 Scores (At IOU Threshold = 0.5)"
  )


  # Pivot longer to reshape the data
  df_long <- df |>
    pivot_longer(
      cols = c(f1_score_0.5_train),
      names_to = "measure",
      values_to = "f1_score"
    )

  def_longer  <- df_long |>
    drop_na(f1_score) |>
    distinct(starting_model, learning_rate, flow_threshold, cellprob_threshold, epoch, measure, f1_score, .keep_all = TRUE) |>
    mutate(ft_cb = paste0("Flow Thresh: ", flow_threshold, " Cell Prob: ", cellprob_threshold))


  plot <- def_longer |>
    ggplot(aes(x = epoch, y = f1_score, color = measure)) +
    geom_line() +
    facet_wrap(~ ft_cb) +
    scale_color_manual(
      values = ("f1_score_0.5_train" = "red"),
      labels = "Train")  +
    labs(
      title = title_text,
      x = "Epoch",
      y = "F1 Score",
      color = "Measure",
      shape = "Measure"
    )


  return(plot)
}



# Row-wise application of line-plot function to more highly accurate models
high_res_line_plots <- pmap(training_results_epoch, create_epoch_graph)

write_csv(training_results_epoch, "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/params_model_above_-500")
