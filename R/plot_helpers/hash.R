library(tidyverse)

color_map <- c(
  "stardist"     = "#009E73",
  "micro_sam"    = "#56B4E9",
  "combined"   = "#CC79A7",
  "chem_screen"  = "#B8860B",
  "keyence"      = "#E41A1C",
  "cellpose_sam" = "#0072B2",
  "global"       = "black",
  "uw" = "#984EA3"
)

method_label_map <- c(
  "stardist"    = "StarDist",
  "micro_sam"   = "Micro-SAM",
  "combined"  = "Custom (Combined)",
  "chem_screen" = "In-Lab (Chem-Screen Only)",
  "keyence"     = "In-Lab (Keyence Only)",
  "cellpose_sam"= "Cellpose SAM",
  "uw"      = "Cross Genotype (Alt Micrscope, Reporter)"
)

method_label_map <- c(
  "stardist"    = "StarDist",
  "micro_sam"   = "Micro-SAM",
  "combined"  = "Custom (Combined)",
  "chem_screen" = "In-Lab (Chem-Screen Only)",
  "keyence"     = "In-Lab (Keyence Only)",
  "cellpose_sam"= "Cellpose SAM",
  "uw"      = "Cross Genotype (Alt Micrscope, Reporter)"
)

short_dataset_map <- c(
  "chem_screen" = "Chem-Screen",
  "keyence"     = "Keyence",
  "uw"          = "OOB: Cross Genotype"
)

inst_label_map <- c(
  "cc"    = "CC",
  "recop" = "Cellpose",
  "fps"   = "Marker\nWatershed"
)

inst_pattern_map <- c(
  "cc"    = "stripe",
  "recop" = "crosshatch",
  "fps"   = "none"
)

metric_hash <- c(
  'ap'="Precision",
  'tp'="True Positive",
  'fp'="False Positive",
  'fn'="False Negative",
  'recall'="Recall",
  'f1' = "F-1 Score",
  'dc'= "DICE coefficient",
  'loss' = "Weighted Loss",
  'f1_per_img'="Mean F1 per Image"
)



