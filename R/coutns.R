library(tidyverse)
library(fs)

treatments <- c(
  "ibrutinib",
  "gilteritinib",
  "dactinomycin",
  "crenolanib",
  "quizartinib"
)

metadata <- read_csv(path_expand(
  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/cs_drug_map.csv"
))

base_dir <- path_expand(
  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/inference/own_methods/full_pipeline/wo_treat_treatment"
)

find_cellcount_file <- function(base_dir, treatment) {
  treatment_dir <- path(base_dir, treatment)

  if (!dir_exists(treatment_dir)) {
    warning("Missing treatment directory: ", treatment_dir)
    return(NA_character_)
  }

  files <- dir_ls(
    treatment_dir,
    regexp = "_cellcounts_.*\\.csv$",
    type = "file",
    recurse = FALSE
  )

  if (length(files) == 0) {
    warning("No cellcounts CSV found for treatment: ", treatment)
    return(NA_character_)
  }

  if (length(files) > 1) {
    message("Multiple cellcounts files found for ", treatment, ". Using most recently modified.")
    files <- files[order(file_info(files)$modification_time, decreasing = TRUE)]
  }

  as.character(files[[1]])
}

cellcount_paths <- tibble(
  treatment = treatments
) %>%
  mutate(
    cellcount_path = map_chr(treatment, ~ find_cellcount_file(base_dir, .x))
  ) %>%
  filter(!is.na(cellcount_path))

cellcounts_all <- cellcount_paths %>%
  transmute(
    data = map2(cellcount_path, treatment, function(path, treatment_name) {
      read_csv(path, show_col_types = FALSE) %>%
        select(-any_of("treatment")) %>%
        mutate(
          model_run_treatment = treatment_name,
          source_cellcount_file = path,
          model_count = tp + fp
        ) %>%
        filter(
          inst_seg_type == "fps",
          abs(threshold - 0.5) < 1e-3
        )
    })
  ) %>%
  unnest(data)

