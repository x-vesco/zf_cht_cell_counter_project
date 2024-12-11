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

## A function that for each unique set of hyperparameters, filters based on those hyperparameters, and creates lineplot of both train and test accuracies
create_epoch_graph <- function(starting_model, learning_rate, flow_threshold, cellprob_threshold) {
  # Filter logic
  sr <- starting_model
  lr <- learning_rate
  ft <- flow_threshold
  cp <- cellprob_threshold

  # Determine colors for each hyperparameter
  lr_color <- if (lr == default_lr) "red" else "black"
  ft_color <- if (ft == default_ft) "red" else "black"
  cp_color <- if (cp == default_cp) "red" else "black"

  # Construct the title dynamically with colored parts
  title_text <- paste0(
    "Model: ", sr, ", ",
    "LR: <span style='color:", lr_color, "'>", lr, "</span>, ",
    "F: <span style='color:", ft_color, "'>", ft, "</span>, ",
    "CP: <span style='color:", cp_color, "'>", cp, "</span>"
  )


  filtered <- all_epochs_training %>%
    filter(starting_model == sr, flow_threshold == ft, learning_rate == lr, cellprob_threshold == cp) |>
    pivot_longer(cols = c(avg_accuracy_train, avg_accuracy_test),
                 names_to = "measure",
                 values_to = "accuracy"
    ) |>
    ggplot(aes(x=epoch, y=accuracy, color=measure, group=measure)) +
    geom_line(aes(linetype=measure)) +
    scale_color_manual(values=c("avg_accuracy_train"="blue", "avg_accuracy_test"="red"),
                       labels=c("Train", "Test")) +
    scale_linetype_manual(values=c("avg_accuracy_train"="solid", "avg_accuracy_test"="dashed"),
                          labels=c("Train", "Test")) +
    labs(
      title = title_text,
      x="Epoch",
      y="Accuracy",
      color="Acuracy Measure",
      linetype="Measure"
    ) +
    theme(
      plot.title = ggtext::element_markdown(size = 14, face = "bold"), # Enable HTML rendering
      axis.title = element_text(color = "black")
    )


}


# Row-wise application of line-plot function to more highly accurate models
high_res_line_plots <- pmap(training_results_epoch, create_epoch_graph)

write_csv(training_results_epoch, "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/params_model_above_-500")
