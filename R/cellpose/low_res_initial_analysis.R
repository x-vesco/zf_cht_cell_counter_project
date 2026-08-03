## Purpose: Visualize the effect of certain cellpose hyperperameters on low-res trained models' accuracy

## loading necessary packages
library(tidyverse)

 ## adding an output file from ~/xavier_workspace/zf_cht_cell_counter_project/scripts/python/opt_low_res_images_loop.npy
if (file.exists("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_opt_training_results.csv")) {
  print("Training Results are Found")
} else {
  cat("Cellpose output csv is not in correct location\n",
      "Should be found at:\n",
      "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_opt_training_results.csv")
}

## should be 720x9
training_results <- read_csv("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_opt_training_results.csv")


# Natural Log transformation of each (accuracy score + minimum accuracy score)
training_results_append <- training_results |>
  filter(
      !is.infinite(avg_accuracy_train) &
      !is.infinite(avg_accuracy_test) &
      !is.na(avg_accuracy_train) &
      !is.na(avg_accuracy_test) &
      !is.nan(avg_accuracy_train) &
      !is.nan(avg_accuracy_test)
  ) |>
  mutate(log_plus_min_acc_train = log(avg_accuracy_train + abs(min(avg_accuracy_train) +1)), ## this is the addition by abs(min) and then natural log transformation
         log_plus_min_acc_test = log(avg_accuracy_train + abs(min(avg_accuracy_test) +1)))

## factorizing certain parameters
training_results_append$starting_model <- as.factor(training_results_append$starting_model)
training_results_append$cellprob_threshold <- as.factor(training_results_append$cellprob_threshold)
training_results_append$learning_rate <- as.factor(training_results_append$learning_rate)
training_results_append$epoch <- as.factor(training_results_append$epoch)
training_results_append$flow_threshold <- as.factor(training_results_append$flow_threshold)

## Creates a faceted scatter plot comparing accuracies of models by cell prob threshold and flow thresholds
## with seperate plots for each model and learning rate -- 6 plots total
low_res_scatter_plots <- map2(.x = c(rep("nuclei", times = 3), rep("cyto3", times = 3)), ## map of all model-LR combos
     .y = rep(c("0.001", "0.005", "0.01"), times = 2),
     .f = \(x, y, dat = training_results_append) {
       yrange <- range(dat$log_plus_min_acc_test)
       xrange <- range(dat$log_plus_min_acc_train)
       dat |>
         filter(starting_model == x,
                learning_rate == y) |>
         mutate(cellprob_threshold = paste0("cp_", cellprob_threshold)) |>
         mutate(flow_threshold = paste0("ft_", flow_threshold)) |>
         mutate(cellprob_threshold = fct_relevel(cellprob_threshold, c("cp_0", "cp_-1", "cp_-3"))) |>
         ggplot(aes(x = log_plus_min_acc_train, y = log_plus_min_acc_test, col = epoch)) +
         geom_point() +
         facet_grid(cellprob_threshold ~ flow_threshold, scales = "fixed") +
         labs(title = paste0("Starting model = ", x),
              subtitle = paste0("learning rate = ", y),
              x = "Ln(Average Train Accuracy + Min)",
              y = "Ln(Average Test Accuracy + Min") +
         lims(x = xrange,
              y = yrange) +
         theme_minimal()
     })
