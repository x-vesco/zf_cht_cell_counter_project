plot_metrics_from_specs <- function(
    specs,
    color_map,
    label_map,
    metric_hash,
    ref_df,
    key_ref = NULL
) {

  specs <- as_tibble(specs)
  if (!"filter_fps" %in% names(specs)) specs$filter_fps <- TRUE

  dfs <- lapply(seq_len(nrow(specs)), function(i) {
    clean_3c(
      path       = specs$path[i],
      method     = specs$method[i],
      filter_FPS = specs$filter_fps[i]
    )
  })
  dat <- bind_rows(dfs)

    metric_levels <- c("ap", "recall", "f1")

  summ <- dat |>
    group_by(threshold, method) |>
    summarise(
      ap = sum(tp) / (sum(tp) + sum(fp)),
      recall    = sum(tp) / (sum(tp) + sum(fn)),
      f1        = dplyr::if_else(
        (ap + recall) > 0,
        2 * (ap * recall) / (ap + recall),
        0
      ),
      .groups = "drop"
    ) |>
    pivot_longer(
      cols = all_of(metric_levels),
      names_to = "metric",
      values_to = "value"
    ) |>
    mutate(metric = factor(metric, levels = metric_levels))

  p <- summ |>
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
      legend.key.width  = grid::unit(1.2, "lines"),
      legend.key.height = grid::unit(1.0, "lines"),
      legend.text       = element_text(size = 10),
      legend.title      = element_text(size = 10, face = "bold"),
    )

  # ---- Make sure ref_df is facet-aware
  # Expect ref_df columns: method, metric, value   (optional threshold)
  # metric values must match metric_levels
  if (!is.null(ref_df) && nrow(ref_df) > 0) {
    ref_df2 <- ref_df |>
      mutate(metric = factor(metric, levels = metric_levels))

    present_methods <- unique(dat$method)

    added_any_ref <- FALSE

    if (any(present_methods %in% c("keyence", "custom"))) {
      p <- p +
        geom_hline(
          data = dplyr::filter(ref_df2, method == "keyence"),
          aes(yintercept = value, linetype = "Keyence"),
          colour = unname(color_map["keyence"]),
          linewidth = 0.6,
          inherit.aes = FALSE
        )
      added_any_ref <- TRUE
    }

    if (any(present_methods %in% c("chem_screen", "custom"))) {
      p <- p +
        geom_hline(
          data = dplyr::filter(ref_df2, method == "chem_screen"),
          aes(yintercept = value, linetype = "Chem-Screen"),
          colour = unname(color_map["chem_screen"]),
          linewidth = 0.6,
          inherit.aes = FALSE
        )
      added_any_ref <- TRUE
    }

    # Only add the linetype scale if we actually added hlines
    if (added_any_ref) {
      p <- p +
        scale_linetype_manual(
          values = c("Keyence" = "dashed", "Chem-Screen" = "dashed"),
          breaks = intersect(
            c("Keyence", "Chem-Screen"),
            c(if (any(present_methods %in% c("keyence", "custom"))) "Keyence",
              if (any(present_methods %in% c("chem_screen", "custom"))) "Chem-Screen")
          ),
          name = "Interhuman\nAgreement"
        ) +
        guides(
          colour   = guide_legend(override.aes = list(linewidth = 2.5)),
          linetype = guide_legend(override.aes = list(linewidth = 2.5))
        )
    }
  }

  p
}
