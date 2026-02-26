library(tidyverse)
library(patchwork)
library(cowplot)
library(ggpubr)
library(ggpattern)

source("~/xavier_workspace/cellpose_r_modeling/R/plot_helpers/hash.R")

base_dir <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/prelim_paper_viz/own_dataset_summary"

cell_df <- read_csv(file.path(base_dir, "cellwise_own_datasets_basic.csv"))
image_df <- read_csv(file.path(base_dir, "imagewise_own_datasets_basic.csv"))
CHOSEN_CUTOFF <- 2048

filter_image_df <- image_df |>
  filter(seg_and_json == TRUE) |>
  group_by(img_type) |>
  mutate(n_sets_type = n()) |>
  ungroup()

filter_cell_df <- cell_df |>
  group_by(img_type) |>
  mutate(n_cells_type = n()) |>
  ungroup()

key_label <- filter_image_df |>
  filter(img_type == "keyence") |>
  slice_head(n=1)

own_db_hw <- filter_image_df %>%
  filter(img_type != "uw") %>%
  ggplot(aes(x = height, y = width)) +
  geom_point(
    aes(fill = img_type),
    shape = 21,
    color = "black",
    alpha = 0.35,
    size = 3,
    stroke = 0.25
  ) +
  scale_fill_manual(values  = color_map, guide = "none") +
  scale_x_continuous(
    breaks = seq(0, max(filter_image_df$height, na.rm = TRUE), by = 500),
    minor_breaks = seq(0, max(filter_image_df$height, na.rm = TRUE), by = 250)
  ) +
  scale_y_continuous(
    breaks = seq(0, max(filter_image_df$width,  na.rm = TRUE), by = 500),
    minor_breaks = seq(0, max(filter_image_df$width,  na.rm = TRUE), by = 250)
  ) +
  theme_cowplot() +
  theme(
    panel.grid.major = element_line(linewidth = 0.3, colour = "darkgrey"),
    panel.grid.minor = element_line(linewidth = 0.2, colour = "lightgrey"),
    panel.grid.major.x = element_line(linewidth = 0.3, colour = "darkgrey"),
    panel.grid.major.y = element_line(linewidth = 0.3, colour = "darkgrey"),
    panel.grid.minor.x = element_line(linewidth = 0.2, colour = "lightgrey"),
    panel.grid.minor.y = element_line(linewidth = 0.2, colour = "lightgrey")
  ) +
  labs(x = "Height (px)", y = "Width (px)") +
  geom_segment(
    data = key_label,
    aes(x = height + 300, y = width + 300, xend = height, yend = width),
    inherit.aes = FALSE,
    linewidth = 0.4,
    color = "#E41A1C",
    alpha = 0.6,
    arrow = arrow(length = unit(0.05, "in"))
  ) +
  geom_label(
    data = key_label,
    aes(x = height + 400, y = width + 400,
        label = paste0("Keyence: fixed size\n(n=", n_sets_type, ")")),
    inherit.aes = FALSE,
    size = 4,
    alpha = 0.0,
    label.size = 0.1,
    label.padding = unit(0.15, "lines")
  ) +
  geom_segment(
    aes(x = CHOSEN_CUTOFF, xend = CHOSEN_CUTOFF, y = 0, yend = CHOSEN_CUTOFF),
    inherit.aes = FALSE,
    linewidth = 0.6, linetype = "dashed", colour = "black"
  ) +
  geom_segment(
    aes(x = 0, xend = CHOSEN_CUTOFF, y = CHOSEN_CUTOFF, yend = CHOSEN_CUTOFF),
    inherit.aes = FALSE,
    linewidth = 0.6, linetype = "dashed", colour = "black"
  ) +
  annotate(
    "text",
    x = 500, y = (CHOSEN_CUTOFF + 200),
    label = paste(CHOSEN_CUTOFF, "px cutoff"),
    vjust = 1.3, hjust = 0.5,
    size = 3.5
  )

own_db_cell_counts <- filter_image_df |>
  filter(img_type != "uw") |>
  ggplot(aes(x = img_type, y = n_cells)) +
  geom_violin(
    aes(color = img_type),
    trim = FALSE, fill = NA, alpha = 1, linewidth = 0.3
  ) +
  geom_boxplot(
    width = 0.18, outlier.shape = NA, alpha = 0.35, linewidth = 0.3
  ) +
  geom_point(
    aes(color = img_type),
    position = position_jitter(width = 0.2, height = 0),
    alpha = 0.3, size = 1.2
  ) +
  scale_color_manual(values = color_map, guide = "none") +
  labs(x = "Image Set", y = "Cell count (per image)") +
  scale_y_continuous(breaks = seq(0, max(filter_image_df$n_cells,  na.rm = TRUE), by = 50),
                     minor_breaks = seq(0, max(filter_image_df$n_cells,  na.rm = TRUE), by = 25)) +

  theme_cowplot() +
  theme(
    panel.grid.major = element_line(linewidth = 0.3, colour = "darkgrey"),
    panel.grid.minor = element_line(linewidth = 0.2, colour = "lightgrey"),
    panel.grid.major.y = element_line(linewidth = 0.3, colour = "darkgrey"),
    panel.grid.minor.y = element_line(linewidth = 0.2, colour = "lightgrey")
  ) +
  scale_x_discrete(labels = short_dataset_map)


own_db_cell_areas <- filter_cell_df |>
  filter(img_type != "uw") |>
  ggplot(aes(x = area, fill = img_type)) +
  geom_histogram(
    binwidth = 1,
    boundary = 0,
    color = "black",
    linewidth = 0.2,
    alpha = 0.7
  ) +
  facet_grid(img_type ~ ., scales = "free_y", labeller = as_labeller(short_dataset_map)) +
  scale_fill_manual(values = color_map, guide = "none") +
  labs(x = "Cell area (px²)", y = "Count") +
  theme_cowplot() +
  scale_x_continuous(
    breaks = seq(0, max(filter_cell_df$area, na.rm = TRUE), by = 10),
    minor_breaks = seq(0, max(filter_cell_df$area, na.rm = TRUE), by = 5)
  )
