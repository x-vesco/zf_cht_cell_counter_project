# Build simple R data frames from the training metadata object produced by
# zf_cht_cell_counter.config.model_setup.collect_training_metadata_from_defaults().
#
# This script intentionally does not re-read the best_*.json files.  It expects
# the collected metadata object to already exist as `training_metadata_by_dataset`.
# If that object is not present, it will try to collect it from the Python
# model_setup module via reticulate.

model_training_source_labels <- c(
  model_hspc = "hspc",
  model_cht = "cht",
  model_cht_between = "cht_between",
  model_cht_large = "cht_large"
)

metadata_entry_to_list <- function(x) {
  if (is.null(x)) {
    return(list(
      dataset_characterization = list(),
      hyperparameters = list()
    ))
  }

  if (is.list(x) && all(c("dataset_characterization", "hyperparameters") %in% names(x))) {
    return(x)
  }

  if (requireNamespace("reticulate", quietly = TRUE)) {
    dataclasses <- reticulate::import("dataclasses", convert = FALSE)
    if (reticulate::py_to_r(dataclasses$is_dataclass(x))) {
      return(reticulate::py_to_r(dataclasses$asdict(x)))
    }
  }

  stop(
    "Each metadata entry must be a TrainingRunMeta-like list or Python dataclass.",
    call. = FALSE
  )
}

flatten_training_metadata_entry <- function(dataset_name, model_key, metadata_entry) {
  entry <- metadata_entry_to_list(metadata_entry)

  row <- c(
    list(
      dataset = dataset_name,
      model_key = model_key,
      model_family = unname(model_training_source_labels[[model_key]])
    ),
    entry$dataset_characterization,
    entry$hyperparameters
  )
  row <- lapply(row, function(value) {
    if (is.null(value)) {
      return(NA)
    }
    value
  })

  as.data.frame(
    row,
    stringsAsFactors = FALSE,
    check.names = FALSE,
    optional = TRUE
  )
}

build_training_hyperparams_df <- function(training_metadata_by_dataset, model_keys) {
  rows <- list()

  for (dataset_name in names(training_metadata_by_dataset)) {
    dataset_entry <- training_metadata_by_dataset[[dataset_name]]
    if (is.null(dataset_entry)) {
      next
    }

    keep_model_keys <- intersect(model_keys, names(dataset_entry))
    for (model_key in keep_model_keys) {
      rows[[length(rows) + 1]] <- flatten_training_metadata_entry(
        dataset_name = dataset_name,
        model_key = model_key,
        metadata_entry = dataset_entry[[model_key]]
      )
    }
  }

  if (length(rows) == 0) {
    return(data.frame())
  }

  row_cols <- unique(unlist(lapply(rows, names), use.names = FALSE))
  rows <- lapply(rows, function(row) {
    missing_cols <- setdiff(row_cols, names(row))
    for (col in missing_cols) {
      row[[col]] <- NA
    }
    row[row_cols]
  })

  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  utils::type.convert(out, as.is = TRUE)
}

collect_training_metadata_from_model_setup <- function() {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop(
      "reticulate is required to collect the Python model_setup object automatically. ",
      "Alternatively, create `training_metadata_by_dataset` first and source this script.",
      call. = FALSE
    )
  }

  if (!reticulate::py_module_available("zf_cht_cell_counter.config.model_setup")) {
    python_src <- file.path(
      getwd(),
      "python",
      "zf_cht_cell_counter",
      "src"
    )
    if (dir.exists(python_src)) {
      reticulate::py_run_string(paste0(
        "import sys\nsys.path.insert(0, ",
        shQuote(normalizePath(python_src, winslash = "/", mustWork = FALSE)),
        ")"
      ))
    }
  }

  model_setup <- reticulate::import("zf_cht_cell_counter.config.model_setup", convert = FALSE)
  reticulate::py_to_r(model_setup$collect_training_metadata_from_defaults())
}

if (!exists("training_metadata_by_dataset", inherits = TRUE)) {
  training_metadata_by_dataset <- collect_training_metadata_from_model_setup()
}

cht_training_hyperparams_df <- build_training_hyperparams_df(
  training_metadata_by_dataset = training_metadata_by_dataset,
  model_keys = c("model_cht", "model_cht_between", "model_cht_large")
)

hspc_training_hyperparams_df <- build_training_hyperparams_df(
  training_metadata_by_dataset = training_metadata_by_dataset,
  model_keys = "model_hspc"
)

pretty_dataset_name <- function(dataset) {
  dataset_names <- c(
    keyence = "Keyence",
    chem_screen = "Chem Screen",
    combined = "Combined"
  )
  out <- unname(dataset_names[dataset])
  ifelse(is.na(out), dataset, out)
}

format_yes_no <- function(x) {
  ifelse(is.na(x), NA, ifelse(x, "Yes", "No"))
}

contains_token <- function(x, token) {
  !is.na(x) & grepl(token, x, fixed = TRUE)
}

format_positive_class_weight <- function(x) {
  ifelse(is.na(x), NA, format(round(as.numeric(x), 2), nsmall = 2, trim = TRUE))
}

format_learning_rate_tex <- function(x) {
  out <- rep(NA_character_, length(x))
  ok <- !is.na(x)
  exponent <- floor(log10(as.numeric(x[ok])))
  coefficient <- as.numeric(x[ok]) / (10 ^ exponent)
  coefficient <- ifelse(abs(coefficient - round(coefficient)) < 1e-10,
                        as.character(round(coefficient)),
                        format(signif(coefficient, 3), trim = TRUE))
  out[ok] <- paste0("$", coefficient, " \\times 10^{", exponent, "}$")
  out
}

format_initialization <- function(starting_model, model_key = NULL) {
  out <- rep("Random", length(starting_model))
  has_starting_model <- !is.na(starting_model) &
    nzchar(as.character(starting_model)) &
    tolower(as.character(starting_model)) != "none"
  out[has_starting_model] <- "fine-tuned from Chem Screen CHT U-Net"
  if (!is.null(model_key)) {
    out[has_starting_model & model_key == "model_cht_large"] <- "Chem Screen CHT checkpoint"
  }
  out
}

make_cht_unet_settings_table_df <- function(cht_training_hyperparams_df) {
  keep <- cht_training_hyperparams_df$dataset %in% c("keyence", "chem_screen") &
    cht_training_hyperparams_df$model_key %in% c("model_cht", "model_cht_large")
  x <- cht_training_hyperparams_df[keep, , drop = FALSE]
  x$model_order <- match(
    paste(x$dataset, x$model_key, sep = ":"),
    c("keyence:model_cht", "chem_screen:model_cht", "chem_screen:model_cht_large")
  )
  x <- x[order(x$model_order), , drop = FALSE]

  data.frame(
    Dataset = pretty_dataset_name(x$dataset),
    Model = ifelse(x$model_key == "model_cht_large", "Large-image CHT fine-tune", "CHT"),
    `Input size` = x$train_dim,
    Initialization = format_initialization(x$starting_model, x$model_key),
    `Positive class weight` = format_positive_class_weight(x$pos_weight),
    `Percentile normalization` = format_yes_no(contains_token(x$aug_type, "normalize")),
    `Rotation (−30° to +30°)` = format_yes_no(contains_token(x$aug_type, "rotation")),
    `Batch size` = x$batch_size,
    `Learning rate` = format_learning_rate_tex(x$learning_rate),
    `Early stopping patience` = x$number_non_improve,
    check.names = FALSE
  )
}

make_hspc_unet_settings_table_df <- function(hspc_training_hyperparams_df) {
  x <- hspc_training_hyperparams_df[hspc_training_hyperparams_df$dataset %in% c("keyence", "chem_screen", "combined"), , drop = FALSE]
  x$dataset_order <- match(x$dataset, c("keyence", "chem_screen", "combined"))
  x <- x[order(x$dataset_order), , drop = FALSE]
  print(x$pos_weight)
  data.frame(
    Dataset = pretty_dataset_name(x$dataset),
    `Patch size` = x$train_dim,
    Initialization = format_initialization(x$starting_model),
    `Positive class weight` = format_positive_class_weight(x$pos_weight),
    `Percentile normalization` = format_yes_no(contains_token(x$aug_type, "normalize")),
    `Rotation (−30° to +30°)` = format_yes_no(contains_token(x$aug_type, "rotation")),
    `Batch size` = x$batch_size,
    `Learning rate` = format_learning_rate_tex(x$learning_rate),
    `Early stopping patience` = x$number_non_improve,
    check.names = FALSE
  )
}

escape_latex <- function(x) {
  x <- as.character(x)
  x <- gsub("\\\\", "\\\\textbackslash{}", x)
  x <- gsub("([#$%&_{}])", "\\\\\\1", x, perl = TRUE)
  x <- gsub("~", "\\\\textasciitilde{}", x, fixed = TRUE)
  x <- gsub("\\^", "\\\\textasciicircum{}", x)
  x
}

write_simple_latex_table <- function(table_df, path, caption, label, align = NULL, raw_latex_cols = character()) {
  if (is.null(align)) {
    align <- paste0("l", paste(rep("c", ncol(table_df) - 1), collapse = ""))
  }

  format_cell <- function(value, col_name) {
    if (is.na(value)) {
      return("")
    }
    if (col_name %in% raw_latex_cols) {
      return(as.character(value))
    }
    escape_latex(value)
  }

  format_header <- function(col_name) {
    if (col_name %in% raw_latex_cols) {
      return(col_name)
    }
    escape_latex(col_name)
  }
  header <- paste(vapply(names(table_df), format_header, character(1)), collapse = " & ")
  rows <- apply(table_df, 1, function(row) {
    paste(
      vapply(seq_along(row), function(i) format_cell(row[[i]], names(table_df)[[i]]), character(1)),
      collapse = " & "
    )
  })

  lines <- c(
    "\\begin{table}[htbp]",
    "\\centering",
    paste0("\\caption{", escape_latex(caption), "}"),
    paste0("\\label{", label, "}"),
    paste0("\\begin{tabular}{", align, "}"),
    "\\hline",
    paste0(header, " \\\\"),
    "\\hline",
    paste0(rows, " \\\\"),
    "\\hline",
    "\\end{tabular}",
    "\\end{table}"
  )

  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, path)
  invisible(path)
}

write_unet_training_settings_tables <- function(
    cht_training_hyperparams_df,
    hspc_training_hyperparams_df,
    output_dir = file.path("Rmd", "manuscript_figures", "tables")
) {
  cht_unet_settings_table_df <- make_cht_unet_settings_table_df(cht_training_hyperparams_df)
  hspc_unet_settings_table_df <- make_hspc_unet_settings_table_df(hspc_training_hyperparams_df)

  cht_path <- file.path(output_dir, "cht_unet_training_settings.tex")
  hspc_path <- file.path(output_dir, "hspc_unet_training_settings.tex")

  write_simple_latex_table(
    table_df = cht_unet_settings_table_df,
    path = cht_path,
    caption = "CHT U-Net training settings.",
    label = "tab:cht-unet-training-settings",
    align = "llcccccccccc",
    raw_latex_cols = c("Learning rate", "Rotation $-30^{\\circ}$ to $+30^{\\circ}$")
  )
  write_simple_latex_table(
    table_df = hspc_unet_settings_table_df,
    path = hspc_path,
    caption = "HSPC U-Net training settings.",
    label = "tab:hspc-unet-training-settings",
    align = "lccccccccc",
    raw_latex_cols = c("Learning rate", "Rotation $-30^{\\circ}$ to $+30^{\\circ}$")
  )

  invisible(list(
    cht = cht_path,
    hspc = hspc_path,
    cht_table = cht_unet_settings_table_df,
    hspc_table = hspc_unet_settings_table_df
  ))
}

cht_unet_settings_table_df <- make_cht_unet_settings_table_df(cht_training_hyperparams_df)
hspc_unet_settings_table_df <- make_hspc_unet_settings_table_df(hspc_training_hyperparams_df)

training_settings_table_paths <- write_unet_training_settings_tables(
  cht_training_hyperparams_df = cht_training_hyperparams_df,
  hspc_training_hyperparams_df = hspc_training_hyperparams_df
)

make_combined_unet_settings_table_df <- function(
    cht_unet_settings_table_df,
    hspc_unet_settings_table_df
) {
  cht_tbl <- cht_unet_settings_table_df |>
    dplyr::mutate(
      `Mask type` = "CHT",
      `Input / patch size` = `Input size`
    ) |>
    dplyr::select(
      `Mask type`,
      Dataset,
      Model,
      `Input / patch size`,
      Initialization,
      `Positive class weight`,
      `Percentile normalization`,
      `Rotation (−30° to +30°)`,
      `Batch size`,
      `Learning rate`,
      `Early stopping patience`
    )

  hspc_tbl <- hspc_unet_settings_table_df |>
    dplyr::mutate(
      `Mask type` = "HSPC",
      Model = "HSPC",
      `Input / patch size` = `Patch size`
    ) |>
    dplyr::select(
      `Mask type`,
      Dataset,
      Model,
      `Input / patch size`,
      Initialization,
      `Positive class weight`,
      `Percentile normalization`,
      `Rotation (−30° to +30°)`,
      `Batch size`,
      `Learning rate`,
      `Early stopping patience`
    )

  dplyr::bind_rows(cht_tbl, hspc_tbl)
}

make_combined_unet_gt_table <- function(combined_df) {
  combined_df |>
    gt::gt(
      rowname_col = "Dataset",
      groupname_col = "Mask type"
    ) |>
    gt::fmt_markdown(columns = gt::everything()) |>
    gt::sub_missing(
      columns = gt::everything(),
      missing_text = ""
    ) |>
    gt::tab_options(
      row_group.as_column = TRUE,
      table.font.size = gt::px(10)
      )
}

out_dir <- "~/network/X/Labs/Blaser/staff/xavier/manuscripts/zf_im/figs/r_table"


combined_unet_settings_table_df <- make_combined_unet_settings_table_df(
  cht_unet_settings_table_df = cht_unet_settings_table_df,
  hspc_unet_settings_table_df = hspc_unet_settings_table_df
)

combined_unet_settings_gt <- make_combined_unet_gt_table(
  combined_unet_settings_table_df
)

gt::gtsave(
  combined_unet_settings_gt,
  filename = file.path(path.expand(out_dir), "combined_unet_training_settings.png")
)

gt::gtsave(
  combined_unet_settings_gt,
  filename = file.path(path.expand(out_dir), "combined_unet_training_settings.pdf")
)
