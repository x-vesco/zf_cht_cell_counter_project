library(tidyverse)

hspcs_count <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_04_09_2025_chem_screen_test_images_hspcs_dice.csv") |>
  mutate(mcherry_interval = cut(mCherry_score, breaks=c(0, 15, 30, 45, 60, 75, 90)))


avg_per_int <- hspcs_count |>
  group_by(mcherry_interval, epoch, drug, train_test_type) |>
  mutate(avg_dice = mean(single_dice),
         sd_dice = sd(single_dice)) |>
  distinct(mcherry_interval, epoch, drug, train_test_type, avg_dice, sd_dice, .keep_all = T)


ggplot(avg_per_int, aes(x = epoch, y = avg_dice, colour = mcherry_interval, shape = drug)) +
  geom_line() +
  geom_ribbon(aes(ymin = avg_dice - sd_dice, ymax = avg_dice + sd_dice, fill = mcherry_interval), alpha = 0.2, colour = NA) +
  facet_wrap(~ drug + train_test_type)
