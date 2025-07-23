library(tidyverse)

interhum_agree <- read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/AC_annotated_06172024/inter_human_agreement_results/interagreement_johndoe_07232025_06172024.csv")

interhum_agree_no_sum <- interhum_agree[-50, ]

cor_bw <- cor(interhum_agree_no_sum$count_first_annotator, interhum_agree_no_sum$count_second_annotator)

ggplot(interhum_agree_no_sum, aes(x = count_first_annotator, y = count_second_annotator)) +
  geom_point() +
  geom_smooth(method = "lm", se = FALSE, color = "lightblue3") +
  annotate("text", x = Inf, y = -Inf, hjust = 1.1, vjust = -1,
           label = paste0("R² = ", round(cor_bw, 3)),
           size = 5) +
  labs(title = "Correlation between Two Annotators",
       subtitle = "50 10x Stitched runx-mCherry images",
       x = "Konur # of Cells (Single Image)",
       y = "Annika # of Cells (Single Image)"
  ) +
  coord_fixed(ratio = 1)

ggplot(interhum_agree_no_sum, aes(x = count_second_annotator, y = precision)) +
  geom_point()
