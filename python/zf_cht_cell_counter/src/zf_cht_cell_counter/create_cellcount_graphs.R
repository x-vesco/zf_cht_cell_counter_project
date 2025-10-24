library(tidyverse)
library(cowplot)
library(pander)
library(ggpubr)

counts_df <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/out_of_bounds_validation/72hr_count_imgs/72hr_count_imgs__cellcounts_08_11_2025.csv") |>
  mutate(file = str_remove(file, "\\.png$")) %>%
  separate(file,
           into = c("hours", "drug", "treatment", "replicate"),
           sep = "_",
           remove = FALSE)

jitter_alpha_fill <- 0.2
jitter_shape <- 21
jitter_size <- 2
jitter_stroke <- 0.5
jitter_width <- 0.2
jitter_alpha_color <- 1
jitter_height <- 0.2
summarybox_color <- "black"
summarybox_size <- 0.5
summarybox_width <- 0.3
summarybox_alpha <- 0.3
summarybox_geom <- "crossbar"

counts_df_plot <- counts_df |>
  ggplot(aes(x = treatment, y = cell_count, fill = treatment, color = treatment)) +
  geom_jitter(
    shape = jitter_shape,
    width = jitter_width,
    size = jitter_size,
    stroke = jitter_stroke,
    height = 0
  ) +
  theme_cowplot() +
  stat_summary(
    fun.data = mean_se,
    color = summarybox_color,
    linewidth = summarybox_size,
    width = summarybox_width,
    alpha = summarybox_alpha,
    geom = summarybox_geom
  ) +
  stat_compare_means(method = "wilcox",
                     label = "p.signif",
                     label.x.npc = "center") +
  theme(legend.position = "none") +
  labs(x = NULL,
       y  = "HSPCs/CHT",
       fill = NULL,
       title = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0.1))) +
  theme(strip.background = element_blank()) +
  theme(strip.text = element_text(face = "italic"))

