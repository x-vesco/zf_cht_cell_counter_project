library(tidyverse)
library(Rtsne)
library(colorspace)
library(gtools)
library(jsonlite)
library(magick)
library(ComplexHeatmap)

basedir <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/prelim_paper_viz/benchmark_comp"

cos_arr <- read_csv(file.path(basedir, "embedding_cosine_matrix.csv"))
cos_max <- cos_arr %>%
  tibble::column_to_rownames("path") %>%
  as.matrix()

## safe perplexity (must be < (n-1)/3)) --> not an issue with us
set.seed(42)
perp <- max(5, min(30, floor((nrow(cos_max) - 1) / 3)))

## run t-SNE
all_tsne <- Rtsne(cos_max, perplexity = perp, check_duplicates = FALSE)

## dataframe for all points
tsne_points <- data.frame(
  path   = rownames(cos_max),
  tsne_1 = all_tsne$Y[, 1],
  tsne_2 = all_tsne$Y[, 2],
  stringsAsFactors = FALSE
)

## so we can plot
tsne_labelled <- tsne_points |>
  left_join(all_embed[, 1:2], by = "path") |>
  ggplot(aes(x = tsne_1, y = tsne_2, col = key)) +
  geom_point() + labs("All Image Sets (Micro-SAM, Cellpose-SAM, Lab-Data)")


keys <- sort(unique(all_embed$key))
pairs_mat <- combinations(n = length(keys), r = 2, v = keys, repeats.allowed = TRUE)
out <- vector("list", ncol(pairs_mat))
for (r in seq_len(nrow(pairs_mat))) {
  pair  <- pairs_mat[r, ]
  first <- pair[1]
  sec   <- pair[2]

  f_vec <- all_embed %>% filter(key == first) %>% pull(path)
  s_vec <- all_embed %>% filter(key == sec)   %>% pull(path)

  subset <- cos_max[rownames(cos_max) %in% f_vec, colnames(cos_max) %in% s_vec]

  n_cells <- length(subset)
  out[[r]] <- tibble(
    key1   = first,
    key2   = sec,
    n      = n_cells,
    mean   = if (n_cells) mean(subset,   na.rm = TRUE) else NA_real_,
    median = if (n_cells) median(subset, na.rm = TRUE) else NA_real_
  )
}

pair_stats <- bind_rows(out)

# ensure all keys appear on both axes, even if some pairs are missing
keys <- sort(unique(c(pair_stats$key1, pair_stats$key2)))
plot_df <- pair_stats %>%
  complete(key1 = keys, key2 = keys) %>%
  mutate(
    key1 = factor(key1, levels = keys),
    key2 = factor(key2, levels = keys)
  )

# Option A: show MEAN; mask lower triangle if you only want upper

ggplot(plot_df, aes(key1, key2, fill = mean)) +
  geom_tile() +
  coord_fixed() +
  scale_fill_viridis_c(option = "C", na.value = "grey95", name = "Mean") +
  labs(x = NULL, y = NULL, title = "Group–Group Mean (upper triangle)") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 45, hjust = 1))

## reading in random images
blaser_img_idx <- fromJSON("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/blaser_lab_files_index.json")
img_idx <- fromJSON("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/dataset_files_index.json")

save_random_panel_per_index <- function(index_list,
                                        size = "512x512!",
                                        out_dir = "panels_random",
                                        seed = NULL,
                                        dpi = 300) {
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  if (!is.null(seed)) set.seed(seed)

  for (nm in names(index_list)) {
    paths <- index_list[[nm]]
    if (length(paths) < 4L) {
      message(sprintf("[%s] Skipped: needs ≥ 4 images, has %d.", nm, length(paths)))
      next
    }
    samp <- sample(paths, 4L)
    imgs <- lapply(samp, image_read) |>
      lapply(image_resize, geometry = size)

    top    <- image_append(c(imgs[[1]], imgs[[2]]))
    bottom <- image_append(c(imgs[[3]], imgs[[4]]))
    panel  <- image_append(c(top, bottom), stack = TRUE)
    panel <- image_annotate(panel, nm, size = 70, gravity = "south", color = "white")
    out_path <- file.path(out_dir, sprintf("%s_panel.png", nm))
    image_write(panel, path = out_path, format = "png", density = paste0(dpi, "x", dpi))
    message(sprintf("[%s] Saved: %s", nm, out_path))
  }
}
save_random_panel_per_index(blaser_img_idx, size = "512x512!", out_dir = "~/Downloads", seed = 212)
save_random_panel_per_index(img_idx, size = "512x512!", out_dir = "~/Downloads", seed = 123)


