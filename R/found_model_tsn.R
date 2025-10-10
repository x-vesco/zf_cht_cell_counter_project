library(tidyverse)
library(Rtsne)
library(colorspace)
library(gtools)
## NEED TO ADD TISSUE NET
## documentation for Rtsne function ->
## https://www.rdocumentation.org/packages/Rtsne/versions/0.17/topics/Rtsne

### reading in embeddings + cosine simularity of embeddings
basedir <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision"

blase_embed <- read_csv(file.path(basedir, "blaser_lab_embeddings.csv"))
found_embed <- read_csv(file.path(basedir, "embeddings.csv"))
cos_arr <- read_csv(file.path(basedir, "embedding_cosine_matrix.csv"))

## SETS
all_sets <- c("keyence",  "chem_screen_original", "chem_screen_noisy", "cyto2", "nuclei", "livecell", "yeaz",                 "omni_bact_phase",
              "omni_bact_fluor", "deepbacs", "dsb2018", "neur_ips", "ctc")

blaser <- c("keyence",  "chem_screen_original", "chem_screen_noisy")
## stardist set -- just dsb2018
stardist <- c("dsb2018")
cellpose <- c("tissuenet", "cyto2", "nuclei", "livecell", "yeaz", "omni_bact_phase",
              "omni_bact_fluor", "deepbacs", "dsb2018")
microsam <- c("tissuenet", "livecell", "yeaz", "deepbacs", "dsb2018", "neur_ips", "ctc")


## build + de-dup by path once
all_embed <- bind_rows(blase_embed, found_embed) |>
  distinct(path, .keep_all = TRUE) |>
  mutate(
    blaser   = key %in% blaser,
    stardist = key %in% stardist,
    cellpose = key %in% cellpose,
    microsam = key %in% microsam
  )

## rownames + matrix
found_groups <- c("blaser", "stardist", "cellpose", "microsam")
exclude <- c("key","path", found_groups)
embed_matrix <- all_embed %>%
  as.data.frame() %>%
  `rownames<-`(.$path) %>%
  select(-any_of(exclude)) %>%
  as.matrix()

## safe perplexity (must be < (n-1)/3)) --> not an issue with us
set.seed(42)
perp <- max(5, min(30, floor((nrow(embed_matrix) - 1) / 3)))

## run t-SNE
all_tsne <- Rtsne(embed_matrix, perplexity = perp, check_duplicates = FALSE)

## dataframe for all points
tsne_points <- data.frame(
  path   = rownames(embed_matrix),
  tsne_1 = all_tsne$Y[, 1],
  tsne_2 = all_tsne$Y[, 2],
  stringsAsFactors = FALSE
)

## so we can plot
tsne_labelled <- tsne_points |>
  left_join(all_embed[, 1:2], by = "path") |>
  ggplot(aes(x = tsne_1, y = tsne_2, col = key)) +
  geom_point() + labs("All Image Sets (Micro-SAM, Cellpose-SAM, Lab-Data)")

plot_by_grouping <- function(all_embed_df, groupings, comp_grouping, seed = 43210) {
    # 1) Build a named qualitative palette for all sets
    make_palette <- function(all_sets, comp_grouping, comp_color = "#444444", pal = "Dark 3") {
      p <- setNames(qualitative_hcl(length(all_sets), palette = pal), all_sets)
      if (comp_grouping %in% names(p)) p[comp_grouping] <- comp_color
      p
    }
    all_sets <- c("keyence","chem_screen_original","chem_screen_noisy","cyto2","nuclei",
                  "livecell","yeaz","omni_bact_phase","omni_bact_fluor","deepbacs",
                  "dsb2018","neur_ips","ctc")
    pal <- setNames(scales::hue_pal()(length(all_sets)), all_sets)

    set.seed(seed)
    ## exclude comp_grouping because already in comparision
    gs <- groupings[!groupings == comp_grouping]
    ## rownames + matrix
    found_groups <- c("blaser", "stardist", "cellpose", "microsam")
    exclude <- c("key","path", found_groups)

    plots <- c()
    for (g in gs) {

      filt_df <- all_embed_df |>
          filter(.data[[g]] == TRUE | .data[[comp_grouping]] == TRUE)

      ## create matrix
      embed_matrix <- filt_df %>%
        as.data.frame() %>%
        `rownames<-`(.$path) %>%
        select(-any_of(exclude)) %>%
        as.matrix()
      meta_df <- filt_df |>
        select(any_of(exclude))

      ## safe perplexity (must be < (n-1)/3)) --> not an issue with us
      perp <- max(5, min(30, floor((nrow(embed_matrix) - 1) / 3)))

      ## run t-SNE
      all_tsne <- Rtsne(embed_matrix, perplexity = perp, check_duplicates = FALSE)

      ## dataframe for all points
      tsne_points <- data.frame(
        path   = rownames(embed_matrix),
        tsne_1 = all_tsne$Y[, 1],
        tsne_2 = all_tsne$Y[, 2],
        stringsAsFactors = FALSE
      )
      tsne_labelled <- tsne_points |>
        left_join(meta_df, by = "path") |>
        filter(key %in% all_sets) |>
        mutate(key = factor(key, levels = all_sets)) |>
        ggplot(aes(x = tsne_1, y = tsne_2, col = key, shape = .data[[g]])) +
        geom_point() +
        scale_color_manual(values = pal, drop = FALSE) +
        scale_shape_manual(values = c(16, 17)) +
        labs(title = paste("Image Embedding Comparision", g, "vs", comp_grouping),
             shape = paste(g, "T/F"),
             color = "Image Set",
             x = "t-SNE 1",
             y = "t-SNE 2")

      plots[[g]] <- tsne_labelled
      }
    return(plots)
}

tsne_plots <- plot_by_grouping(all_embed_df = all_embed, groupings = found_groups, comp_grouping = "blaser")

## saving for a second to show dr. blaser
save(tsne_plots, file = file.path(basedir, "tsne_comp_plots.Rda"))
save(tsne_labelled, file = file.path(basedir, "tsne_all_plot.Rda"))



## now creating heat-maps
library(ComplexHeatmap)

## convert to matrix
cos_arr <- as.data.frame(cos_arr)
rownames(cos_arr) <- cos_arr$path
cos_mat <- as.matrix(cos_arr[, -1])
keys <- sort(unique(all_embed$key))
pairs_mat <- combinations(n = length(keys), r = 2, v = keys, repeats.allowed = TRUE)
out <- vector("list", ncol(pairs_mat))
for (r in seq_len(nrow(pairs_mat))) {
  pair  <- pairs_mat[r, ]
  first <- pair[1]
  sec   <- pair[2]

  f_vec <- all_embed %>% filter(key == first) %>% pull(path)
  s_vec <- all_embed %>% filter(key == sec)   %>% pull(path)

  subset <- cos_mat[rownames(cos_mat) %in% f_vec, colnames(cos_mat) %in% s_vec]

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
plot_df_mean <- plot_df %>%
  mutate(mean_mask = ifelse(as.integer(key1) <= as.integer(key2), mean, NA_real_))

ggplot(plot_df_mean, aes(key1, key2, fill = mean_mask)) +
  geom_tile() +
  coord_fixed() +
  scale_fill_viridis_c(option = "C", na.value = "grey95", name = "Mean") +
  labs(x = NULL, y = NULL, title = "Group–Group Mean (upper triangle)") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 45, hjust = 1))

library(jsonlite)
library(magick)
## reading in random images
blaser_img_idx <- fromJSON("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/blaser_lab_files_index.json")
img_idx <- fromJSON("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/dataset_files_index.json")

library(magick)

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


