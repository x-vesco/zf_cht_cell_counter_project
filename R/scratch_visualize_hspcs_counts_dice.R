library(tidyverse)

hspcs_count_by_drug_sdice_plot <- function(single_dice_csv_path) {

    hspcs_count <- read_csv(single_dice_csv_path) |>
      mutate(mcherry_interval = cut(mCherry_score, breaks=c(0, 15, 30, 45, 60, 75, 90)))



    avg_per_int <- hspcs_count |>
      group_by(mcherry_interval, epoch, drug, train_test_type) |>
      mutate(avg_dice = mean(single_dice),
             sd_dice = sd(single_dice)) |>
      distinct(mcherry_interval, epoch, drug, train_test_type, avg_dice, sd_dice, .keep_all = T)


    by_drug_int_plot <- ggplot(avg_per_int, aes(x = epoch, y = avg_dice, colour = mcherry_interval, shape = drug)) +
      geom_line() +
      geom_ribbon(aes(ymin = avg_dice - sd_dice, ymax = avg_dice + sd_dice, fill = mcherry_interval), alpha = 0.2, colour = NA) +
      facet_wrap(~ drug + train_test_type)
}


