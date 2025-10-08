library(tidyverse)
library(Rtsne)
library(colorspace)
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
