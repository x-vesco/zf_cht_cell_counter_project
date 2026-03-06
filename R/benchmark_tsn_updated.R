library(tidyverse)
library(Rtsne)
library(gtools)
library(colorspace)
library(RColorBrewer)
library(ComplexHeatmap)
library(circlize)

basedir <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/prelim_paper_viz/benchmark_comp"

cos_arr   <- read_csv(file.path(basedir, "embedding_cosine_matrix.csv"))
all_embed <- read_csv(file.path(basedir, "embeddings.csv"))

pick_farthest <- function(candidates, anchors, k = 5) {
  cand_lab <- as(hex2RGB(candidates), "LAB")@coords
  anc_lab  <- as(hex2RGB(anchors), "LAB")@coords
  dist_to <- function(X, y)
    sqrt(rowSums((X - matrix(y, nrow(X), 3, byrow = TRUE))^2))

    d_to_anchor <- apply(cand_lab, 1, function(v) {
    min(sqrt(rowSums((anc_lab - matrix(v, nrow(anc_lab), 3, byrow=TRUE))^2)))
  })
  picked <- character(0)
  for (i in seq_len(k)) {
    if (length(picked) == 0) {
      idx <- which.max(d_to_anchor)
    } else {
      picked_lab <- as(hex2RGB(picked), "LAB")@coords

      d_to_picked <- apply(cand_lab, 1, function(v) {
        min(sqrt(rowSums((picked_lab - matrix(v, nrow(picked_lab), 3, byrow=TRUE))^2)))
      })

      idx <- which.max(pmin(d_to_anchor, d_to_picked))
    }

    picked <- c(picked, candidates[idx])

    candidates <- candidates[-idx]
    cand_lab   <- cand_lab[-idx, , drop=FALSE]
    d_to_anchor <- d_to_anchor[-idx]
  }

  picked
}

anchors <- c("#E41A1C", "#B8860B")
cands <- unique(unlist(lapply(rownames(brewer.pal.info),
                              \(p) brewer.pal(brewer.pal.info[p,"maxcolors"], p))))
pick_farthest(cands, anchors, k = 5)

# split key -> dataset/subdataset/name (fill missing with NA)
all_embed2 <- all_embed %>%
  separate(
    key,
    into  = c("dataset", "subdataset", "name"),
    sep   = ":",
    fill  = "right",
    extra = "merge"
  ) %>%
  mutate(across(c(dataset, subdataset, name), ~na_if(.x, "")))

trained_on <- list(
  chem_screen = c("chem_screen"),
  keyence     = c("keyence"),
  micro_sam   = c("ctc","tissuenet","deepbacs",
                  "plantseg","neurips","dsb", "cellpose",
                  "omnipose","orgasegment","livecell","embedseg"),
  cellpose_sam = c("tissuenet","deepbacs",
                   "neurips","dsb","cellpose",
                   "omnipose","livecell"),
  stardist    = c("dsb")
)

all_ds <- sort(unique(unlist(trained_on)))

# membership table: one row per dataset, columns = models (T/F)
membership <- tibble(dataset = all_ds) |>
  mutate(
    micro_sam    = dataset %in% trained_on$micro_sam,
    cellpose_sam = dataset %in% trained_on$cellpose_sam,
    stardist     = dataset %in% trained_on$stardist,
  ) |>
  mutate(
    membership_code = case_when(
      dataset %in% trained_on$keyence ~ "keyence",
      dataset %in% trained_on$chem_screen ~ "chem_screen",
      micro_sam & cellpose_sam & stardist ~ "micro+cellpose+stardist",
      micro_sam & cellpose_sam ~ "micro+cellpose",
      micro_sam & stardist ~ "micro+stardist",
      cellpose_sam & stardist ~ "cellpose+stardist",
      micro_sam ~ "micro_sam_only",
      cellpose_sam ~ "cellpose_sam_only",
      stardist ~ "stardist_only",
      TRUE ~ "none"
    )
  )

all_embed3 <- all_embed2 |>
  left_join(membership |> select(dataset, membership_code), by = "dataset") |>
  mutate(membership_code = replace_na(membership_code, "none"))

membership_levels <- sort(unique(all_embed3$membership_code))
membership_levels
anchors <- c("#E41A1C", "#B8860B")  # anchors
cands <- unique(unlist(lapply(rownames(brewer.pal.info),
                              \(p) brewer.pal(brewer.pal.info[p,"maxcolors"], p))))

k <- length(setdiff(membership_levels, c("chem_screen", "keyence")))

chosen <- pick_farthest(cands, anchors, k = k)

# build palette: keep lab datasets fixed, others from chosen
pal <- c(
  chem_screen = "#E41A1C",
  keyence     = "#B8860B",
  setNames(chosen, setdiff(membership_levels, c("chem_screen", "keyence")))
)


mat_df <- membership %>%
  transmute(
    dataset,
    micro_sam    = as.integer(micro_sam),
    cellpose_sam = as.integer(cellpose_sam),
    stardist     = as.integer(stardist),
    membership_code
  ) %>%
  pivot_longer(c(micro_sam, cellpose_sam, stardist),
               names_to = "model", values_to = "has") %>%
  mutate(
    model = factor(model, levels = c("micro_sam", "cellpose_sam", "stardist")),
    dataset = fct_reorder(dataset, has, .fun = sum, .desc = TRUE)
  )

ggplot(mat_df, aes(x = model, y = dataset, fill = factor(has))) +
  geom_tile(color = "grey70", linewidth = 0.2) +
  scale_fill_manual(values = c(`0` = "white", `1` = "black"), guide = "none") +
  labs(title = "Training membership matrix", x = NULL, y = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank())


# ensure order matches factor levels
pal <- pal[membership_levels]
# cosine matrix
cos_max <- cos_arr %>%
  tibble::column_to_rownames("path") %>%
  as.matrix()

# keep only embeddings that exist in cosine matrix
all_embed3 <- all_embed3 %>% filter(path %in% rownames(cos_max))

# sample max 200 per dataset
set.seed(42)

sampled_paths <- all_embed3 %>%
  filter(!is.na(dataset)) %>%
  group_by(dataset) %>%
  slice_sample(n = 200) %>%
  ungroup() %>%
  pull(path)

embed_sub <- all_embed3 %>% filter(path %in% sampled_paths)

X <- embed_sub %>%
  column_to_rownames(var = "path") |>
  select(where(is.numeric) & starts_with("e")) |>
  as.matrix()

set.seed(42)
perp <- max(5, min(30, floor((nrow(X) - 1) / 3)))

tsne_res <- Rtsne(
  X,
  perplexity = perp,
  pca = TRUE,
  check_duplicates = FALSE,
  verbose = TRUE
)

tsne_points <- tibble(
  path   = rownames(X),
  tsne_1 = tsne_res$Y[, 1],
  tsne_2 = tsne_res$Y[, 2]
) %>%
  left_join(embed_sub %>% select(path, dataset, subdataset, name, membership_code), by = "path")

p_tsne <- ggplot(tsne_points, aes(tsne_1, tsne_2, color = membership_code)) +
  geom_point(alpha = 0.7, size = 1.2) +
  labs(
    title = "t-SNE of sampled image embeddings",
    subtitle = "Up to 200 per dataset",
    x = NULL, y = NULL
  ) +
  scale_color_manual(values = pal, drop = FALSE) +
  theme_minimal()

print(p_tsne)

datasets <- sort(unique(embed_sub$dataset))

pairs_mat <- combinations(
  n = length(datasets),
  r = 2,
  v = datasets,
  repeats.allowed = TRUE
)

out <- vector("list", nrow(pairs_mat))

for (r in seq_len(nrow(pairs_mat))) {
  d1 <- pairs_mat[r, 1]
  d2 <- pairs_mat[r, 2]

  p1 <- embed_sub %>% filter(dataset == d1) %>% pull(path)
  p2 <- embed_sub %>% filter(dataset == d2) %>% pull(path)

  subm <- cos_sub[p1, p2, drop = FALSE]
  vals <- as.vector(subm)

  out[[r]] <- tibble(
    dataset1 = d1,
    dataset2 = d2,
    n        = length(vals),
    mean     = if (length(vals) > 0) mean(vals, na.rm = TRUE) else NA_real_,
    median   = if (length(vals) > 0) median(vals, na.rm = TRUE) else NA_real_
  )
}

pair_stats <- bind_rows(out)

# ensure full square grid
plot_df <- pair_stats %>%
  complete(dataset1 = datasets, dataset2 = datasets) %>%
  mutate(
    dataset1 = factor(dataset1, levels = datasets),
    dataset2 = factor(dataset2, levels = datasets)
  )

# mean heatmap
p_mean <- ggplot(plot_df, aes(dataset1, dataset2, fill = mean)) +
  geom_tile() +
  coord_fixed() +
  scale_fill_viridis_c(option = "C", na.value = "grey95", name = "Mean cosine") +
  labs(x = NULL, y = NULL, title = "Dataset–Dataset mean cosine") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank(),
        axis.text.x = element_text(angle = 45, hjust = 1))

print(p_mean)

# z-norm heatmaps
plot_df_global_z <- plot_df %>%
  mutate(mean_z_global = as.numeric(scale(mean)))

p_z_global <- ggplot(plot_df_global_z, aes(dataset1, dataset2, fill = mean_z_global)) +
  geom_tile() +
  coord_fixed() +
  scale_fill_viridis_c(option = "C", na.value = "grey95", name = "Z (global)") +
  labs(x = NULL, y = NULL, title = "Dataset–Dataset mean cosine (global z-score)") +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank(),
        axis.text.x = element_text(angle = 45, hjust = 1))

ds_levels <- sort(unique(c(plot_df$dataset1, plot_df$dataset2)))

ann_df <- membership %>%
  distinct(dataset, membership_code) %>%
  mutate(dataset = factor(dataset, levels = ds_levels)) %>%
  arrange(dataset)

row_ha <- rowAnnotation(
  membership = ann_df$membership_code,
  col = list(membership = pal)
)
mat_z <- plot_df_complete %>%
  select(dataset1, dataset2, mean_z_global) %>%
  pivot_wider(names_from = dataset2, values_from = mean_z_global) %>%
  tibble::column_to_rownames("dataset1") %>%
  as.matrix()

plot_df_complete <- plot_df %>%
  complete(dataset1 = ds_levels, dataset2 = ds_levels) %>%
  mutate(
    dataset1 = factor(dataset1, levels = ds_levels),
    dataset2 = factor(dataset2, levels = ds_levels)
  )

mat_z <- plot_df_complete %>%
  select(dataset1, dataset2, mean_z_global) %>%
  pivot_wider(names_from = dataset2, values_from = mean_z_global) %>%
  tibble::column_to_rownames("dataset1") %>%
  as.matrix()

ht <- Heatmap(mat_z, name="Z (global)", col=col_fun, na_col="grey95",
              cluster_rows=FALSE, cluster_columns=FALSE,
              column_names_rot=45) +
  row_ha

draw(ht)
