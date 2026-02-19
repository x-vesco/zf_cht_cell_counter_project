library(tidyverse)
library(pheatmap)

df <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download/all_roi_metrics_ms.csv")
df_img <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download/all_image_metrics_ms.csv")

df_img_mean <- df_img |>
  separate(
    col = dataset_id,
    into = c("dataset", "subset"),
    sep = ":",
    remove = FALSE,
    fill = "right",   # if no ":", subset becomes NA
    extra = "merge"   # if multiple ":", keep rest in subset
  ) |>
  group_by(dataset) |>
  summarise(across(where(is.numeric), ~mean(.x, na.rm = TRUE)))

df_mean <- df |>
  mutate(
    density_index = nn1_dist_px / equiv_diam_px,
    density_k5 = nn5_dist_px / equiv_diam_px,
    edge_snr =  abs(edge_g-bg_g) / bg_g_mad
  ) |>
  separate(
    col = dataset_id,
    into = c("dataset", "subset"),
    sep = ":",
    remove = FALSE,
    fill = "right",   # if no ":", subset becomes NA
    extra = "merge"   # if multiple ":", keep rest in subset
  ) |>
  group_by(dataset) |>
  summarise(across(where(is.numeric), ~mean(.x, na.rm = TRUE)))

dataset_reorder = c("chem_screen", "keyence", "cellpose",  "dsb", "ctc",
                    "deepbacs", "embedseg",  "livecell",
                    "omnipose", "orgasegment", "plantseg", "tissuenet")

dataset_model_hash = c(
                    "keyence" = c("keyence"),
                    "chem_screen" = c("chem_screen"),
                    "cellpose_sam" = c("cellpose", "deepbacs", "livecell",
                                       "omnipose", "plantseg", "tissuenet"),
                    "stardist" = c("dsb"),
                    "micro_sam" = c("cellpose",  "ctc", "dsb", "deepbacs", "embedseg",
                                    "livecell", "omnipose", "orgasegment", "plantseg", "tissuenet")
                    )

df_long <- df_mean |>
  mutate(
    roi_vs_bg_z_log = log(abs(roi_vs_bg_z)),
    area_px_log = log(area_px),
    dataset = factor(dataset, levels = dataset_reorder)
  ) |>
  pivot_longer(
    cols = -c(dataset),
    names_to = "metric",
    values_to = "value"
  )

df_long |>
  filter(metric %in% c("area_px_log", "roi_vs_bg_z_log", "density_k5")) |>
  ggplot(aes(x = dataset, y = value)) +
  geom_bar(stat = "identity") +
  facet_wrap(~ metric, scales="free_y") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

