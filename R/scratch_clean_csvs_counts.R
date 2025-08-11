## PURPOSE -- MAKE SURE WE HAVE EASY TO ACCESS -- CLEAN FOLDER FOR HSPCs COUNT ACCESS

# dependencies
library(tidyverse)
library(janitor)
raw_gilt <- read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/Combined_Gilteritinib_HSPC_Counts.csv') |>
  mutate(drug = "gilteritinib")

raw_ibru <- read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/Combined_Ibrutinib_HSPC_Counts.csv') |>
  mutate(drug = "ibrutinib")


raw_comb <- rbind(raw_gilt, raw_ibru) %>%
  mutate(m_d_y_vec = str_split(dob, "_")) %>%
  mutate(mdy_clean = map_chr(m_d_y_vec, ~ paste0(.x[1], .x[2], .x[3]))) |>
  filter(path != "none") |>
  mutate(mdy_clean = case_when(
    mdy_clean == "10082024" ~ "10122024",
    mdy_clean == "11062024" ~ "11082024",
    TRUE ~ mdy_clean
  )) |>
  mutate(real_path = paste(well, paste0(treatment_uM,"uM"), drug, "20x", mdy_clean, "red.png", sep = "_")) |>
  distinct(real_path, .keep_all = TRUE) |>
  select(-path, useable, m_d_y_vec)

file_base_dir <- ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_all_label_images")

paths <- raw_comb$real_path

## all json files in base directory
my_paths <- (list.files(file_base_dir))
my_paths <- my_paths[endsWith(my_paths, "red.png")]


# missing two paths for original images that have jsons -- may not matter deeply atm
needed_paths <- my_paths[!my_paths %in% paths]

## saving csv for use in python train/test scripts
write_csv(raw_comb, "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/combined_all_treatment_counts_cleaned_hspcs.csv")
