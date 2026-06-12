library(tidyverse)
library(jsonlite)

dir_base <- "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/uw_images/full_sweep_upd"

summary_base <- file.path(dir_base, "shot_results_upd")
summary_dirs <- c(
  hspc = file.path(dir_base, "hspc")
  )

read_summary_dir <- function(summary_dir, mask_group) {
  list.files(
    path = summary_dir,
    pattern = "_summary\\.csv$",
    full.names = TRUE
  ) |>
    set_names(basename) |>
    map_dfr(
      ~ readr::read_csv(.x, show_col_types = FALSE),
      .id = "source_file"
    ) |>
    mutate(
      summary_dir = summary_dir,
      mask_group = mask_group
    ) |>
    tidyr::extract(
      col = exp_name,
      into = c("starting_model", "n_train_imgs", "lr_raw", "mask_type"),
      regex = "^(.+?)_(\\d+)_lr([^_]+)_([^_]+)$",
      remove = FALSE
    ) |>
    mutate(
      n_train_imgs = as.integer(n_train_imgs),
      lr = lr_raw |>
        str_replace("em", "e-") |>
        as.numeric()
    )
}

summary_df <- imap_dfr(
  summary_dirs,
  ~ read_summary_dir(summary_dir = .x, mask_group = .y)
)

summary_df |>
  filter(mask_type == "hspc") |>
  mutate(
    n_train_imgs = factor(n_train_imgs),
    lr = factor(lr)
  ) |>
  ggplot(aes(x = n_train_imgs, y = best_score)) +
  geom_point(size = 2, alpha = 0.8) +
  facet_grid(
    rows = vars(starting_model),
    cols = vars(lr)
  ) +
  labs(
    x = "Number of training images",
    y = "Best score",
    title = "HSPC few-shot performance"
  )


base_dir <- dir_base

starting_models <- c("none", "cb", "k")
n_train_imgs_vec <- c(2, 4, 6, 8, 10, 12)
lr_vec <- c(1e-05, 3e-05, 1e-04, 3e-04)

lr_to_key <- function(lr) {
  case_when(
    lr == 1e-05 ~ "1em05",
    lr == 3e-05 ~ "3em05",
    lr == 1e-04 ~ "1em04",
    lr == 3e-04 ~ "3em04",
    TRUE ~ NA_character_
  )
}

get_json_paths_for_exp <- function(starting_model, n_train_imgs, lr) {
  lr_key <- lr_to_key(lr)

  exp_name <- paste0(
    starting_model, "_",
    n_train_imgs, "_lr",
    lr_key
  )

  search_dir <- file.path(base_dir, exp_name, "tail")

  if (!dir.exists(search_dir)) {
    return(tibble(
      starting_model = starting_model,
      n_train_imgs = n_train_imgs,
      lr = lr,
      lr_key = lr_key,
      exp_name = exp_name,
      json_path = NA_character_,
      found = FALSE
    ))
  }

  json_paths <- list.files(
    path = search_dir,
    pattern = "^best_.*\\.json$",
    recursive = TRUE,
    full.names = TRUE
  )

  json_paths <- json_paths[
    str_detect(json_paths, "[/\\\\]full_img_split[/\\\\]best_.*\\.json$")
  ]

  if (length(json_paths) == 0) {
    return(tibble(
      starting_model = starting_model,
      n_train_imgs = n_train_imgs,
      lr = lr,
      lr_key = lr_key,
      exp_name = exp_name,
      json_path = NA_character_,
      found = FALSE
    ))
  }

  tibble(
    starting_model = starting_model,
    n_train_imgs = n_train_imgs,
    lr = lr,
    lr_key = lr_key,
    exp_name = exp_name,
    json_path = json_paths,
    found = TRUE
  )
}

json_index <- tidyr::expand_grid(
  starting_model = starting_models,
  n_train_imgs = n_train_imgs_vec,
  lr = lr_vec
) |>
  pmap_dfr(
    \(starting_model, n_train_imgs, lr) {
      get_json_paths_for_exp(starting_model, n_train_imgs, lr)
    }
  )

extract_best_score <- function(json_path) {
  if (is.na(json_path) || !file.exists(json_path)) {
    return(NA_real_)
  }

  json_obj <- jsonlite::fromJSON(json_path)

  if ("best_score" %in% names(json_obj)) {
    return(as.numeric(json_obj$best_score))
  }

  NA_real_
}

tail_summary_df <- json_index |>
  mutate(
    best_score = map_dbl(json_path, extract_best_score),
    n_train_imgs = factor(n_train_imgs),
    lr = factor(lr)
    ) |>
    ggplot(aes(x = n_train_imgs, y = best_score)) +
    geom_point(size = 2, alpha = 0.8) +
    facet_grid(
        rows = vars(starting_model),
        cols = vars(lr)
      ) +
      labs(
        x = "Number of training images",
        y = "Best score",
        title = "CHT PERFORM"
      )


