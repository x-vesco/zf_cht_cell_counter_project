#purpose - make condensed R plot of dice and loss scores from validation and training data on chts

library(tidyverse)

df_comb_dcs_loss <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/unet_tail_seg/df_loss_dcs_tail_seg.csv")

df_by_type_dcs_loss <- df_comb_dcs_loss |>
  pivot_longer(cols = c(train_loss,test_loss,train_dc,test_dc),
               names_to = "metric",
               values_to = "value") |>
  mutate(
    metric_type = case_when(
      str_detect(metric, "loss") ~ "Loss",
      str_detect(metric, "dc") ~ "DICE Score"
    ),
    dataset = case_when(
      str_detect(metric, "train") ~ "Train",
      str_detect(metric, "test") ~ "Test"
    )
  )

loss_plot <- ggplot(df_by_type_dcs_loss %>% filter(metric_type == "Loss"),
                    aes(x = epochs_list, y = value, color = dataset)) +
  geom_line() +
  geom_point() +
  theme_minimal() +
  theme(
    legend.position = "none",
    axis.title.y = element_text(size = 12, face = "bold"),
    axis.title.x = element_text(size = 12, face = "bold")
  ) +
  labs(x = "",
       y = "Loss",
       color = "Dataset") +
  scale_color_manual(values = c("Train" = "blue", "Test" = "red"))

# Plot DICE Score (Train vs Test)
dcs_plot <- ggplot(df_by_type_dcs_loss %>% filter(metric_type == "DICE Score"),
                   aes(x = epochs_list, y = value, color = dataset)) +
  geom_line() +
  geom_point() +
  theme_minimal() +
  theme(
    legend.position.inside = c(0.85, 0.15),
    axis.title.y = element_text(size = 12, face = "bold"),
    axis.title.x = element_text(size = 12, face = "bold")
  ) +
  labs(x = "Epoch (Training Iterations)",
       y = "DICE Score",
       color = "Dataset") +
  scale_color_manual(values = c("Train" = "blue", "Test" = "red"))

# Display both plots
library(patchwork)
loss_plot / dcs_plot  # This stacks them vertically
