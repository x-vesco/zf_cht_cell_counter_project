library(cowplot)
library(tidyverse)
source("~/xavier_workspace/cellpose_r_modeling/R/plot_helpers/hash.R")

clean_3c <- function(path, method, filter_FPS = FALSE) {
  df <- read_csv(path, show_col_types = FALSE)

  if (filter_FPS) df <- df |> filter(inst_seg_type == "fps")

  needed <- c("file","threshold","ap","tp","fp","fn")
  df |>
    select(all_of(needed)) |>
    mutate(method = method)
}

### 4a ap, f1, recall over validation images
plot_metrics_from_specs <- function(
    specs,                  # data.frame/tibble: method, path, filter_fps (optional)
    color_map,
    label_map,
    metric_hash,
    ref_df = ref_df,                 # tibble with columns: method, threshold, value (and/or metric if needed)
    key_ref = NULL          # optional extra reference lines (your earlier key_ref layer)
) {
  specs <- as_tibble(specs)

  # default filter flag
  if (!"filter_fps" %in% names(specs)) specs$filter_fps <- TRUE

  # load + standardize
  dfs <- lapply(seq_len(nrow(specs)), function(i) {
    clean_3c(
      path       = specs$path[i],
      method     = specs$method[i],
      filter_FPS = specs$filter_fps[i]
    )
  })

  dat <- bind_rows(dfs)

  pch_gen <- dat |>
    group_by(threshold, method) |>
    summarise(
      ap     = sum(tp) / (sum(tp) + sum(fp)),
      recall = sum(tp) / (sum(tp) + sum(fn)),
      f1     = (2 * (ap * recall) / (ap + recall)),
      .groups = "drop"
    ) |>
    pivot_longer(
      cols = c(ap, recall, f1),
      names_to = "metric",
      values_to = "value"
    ) |>
    mutate(metric = factor(metric, levels = c("ap", "recall", "f1"))) |>
    ggplot(aes(x = threshold, y = value, colour = method)) +
    facet_wrap(~ metric, labeller = as_labeller(metric_hash)) +
    geom_line() +
    theme_minimal_grid() +
    scale_color_manual(
      values = color_map,
      breaks = names(color_map),
      labels = label_map,
      name   = "Method"
    ) +
    xlab("I.O.U Threshold") + ylab("Value") +
    guides(colour = guide_legend(override.aes = list(linewidth = 2.5))) +
    theme(
      legend.position   = "right",
      legend.box = "vertical",
      legend.key.width  = grid::unit(1.2, "lines"),
      legend.key.height = grid::unit(1.0, "lines"),
      legend.text       = element_text(size = 10),
      legend.title      = element_text(size = 10, face = "bold")
    )

  if (!is.null(key_ref)) {
    pch_gen <- pch_gen +
      geom_hline(
        data = key_ref,
        aes(yintercept = yref),
        linetype = "dashed",
        colour = unname(color_map["keyence"]),
        linewidth = 0.6,
        inherit.aes = FALSE,
        show.legend = FALSE
      )
  }

  # Add interhuman agreement lines ONLY if those methods are present
  present_methods <- unique(dat$method)

  if (any(c("keyence", "own_method") %in% present_methods)) {
    pch_gen <- pch_gen +
      geom_hline(
        data = dplyr::filter(ref_df, method == "keyence"),
        aes(yintercept = value, linetype = "Keyence"),
        colour = unname(color_map["keyence"]),
        linewidth = 0.6,
        inherit.aes = FALSE
      )
  }

  if (any(c("chem_screen", "own_method") %in% present_methods)) {
    pch_gen <- pch_gen +
      geom_hline(
        data = dplyr::filter(ref_df, method == "chem_screen"),
        aes(yintercept = value, linetype = "Chem-Screen"),
        colour = unname(color_map["chem_screen"]),
        linewidth = 0.6,
        inherit.aes = FALSE
      )
  }

  # Only show linetype legend if we actually added any ref lines
  if (any(c("keyence", "chem_screen", "own_method") %in% present_methods)) {
    pch_gen <- pch_gen +
      scale_linetype_manual(
        values = c("Keyence" = "dashed", "Chem-Screen" = "dotted"),
        breaks = intersect(c("Keyence", "Chem-Screen"),
                           c(if (any(c("keyence", "chem_screen", "own_method") %in% present_methods)) "Keyence",
                             if (any(c("keyence", "chem_screen", "own_method") %in% present_methods)) "Chem-Screen")),
        name = "Interhuman\nAgreement"
      ) +
      guides(
        colour   = guide_legend(override.aes = list(linewidth = 2.5)),
        linetype = guide_legend(override.aes = list(linewidth = 2.5))
      )
  }

  pch_gen
}
