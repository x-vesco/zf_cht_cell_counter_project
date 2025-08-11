## Purpose: To Make a Train and Test Directory for High-Res Images with 80/20 split -- ensure each image has mask

## file path for images and masks together
unsort_masks = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_edited_images"
clean_images = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_images"
new_direct = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks'

## creating new directory for training images -- lo Res
if (file.exists(new_direct)){ # first checking if it exists
  break
} else {
  # create a new sub directory for annotated images w/ masks
  dir.create(new_direct)
}

## this finds all the file paths with  mask (_seg.npy) that matches image name and saves to new directory
for (i in list.files(unsort_masks)) {
    mask_name = gsub(".tif$", "_seg.npy", i, ignore.case = FALSE)
  if (mask_name %in% list.files(unsort_masks)) {
    new_direct_mask <- file.path(new_direct,mask_name)
    old_mask <- file.path(unsort_masks, mask_name)
    print(paste0("Creating file for:",i))
    success <- file.copy(old_mask, new_direct_mask, overwrite = F, recursive = F,
              copy.mode = T, copy.date = F)
    print(success)
  }
}

## now just saving all images into new directory -- want to remove in unedited images
for (k in list.files(clean_images)) {
  if (endsWith(k, '.tif')) {
    new_direct_image <- file.path(new_direct,k)
    old_image <- file.path(clean_images,k)
    print(paste0("Creating file for:",k))
    success <- file.copy(old_image, new_direct_image, overwrite = F, recursive = F,
                         copy.mode = T, copy.date = F)
    print(success)
  }
}


## now need to subset 80/20 for analysis
# to find repo size
all_images <- list.files(new_direct, pattern = ".tif$")

## finding train size
train_size <- as.integer(.8*(length(all_images)))

## find the ##s for samples
last_two_before_tif <- sub(".*(..)\\.tif$", "\\1", all_images)

set.seed(43210) ## reproduce
## finds 80% of #s before file name
train_ns <- sample((last_two_before_tif), size = train_size, replace = F)
## remaining go to training
test_ns <- setdiff(last_two_before_tif, train_ns)

train_dir <- file.path(new_direct,"train")
test_dir <- file.path(new_direct,"test")

if (file.exists(train_dir)){ # first checking if it exists
  break
} else {
  # create a new sub directory for annotated images w/ masks
  dir.create(train_dir)
}

if (file.exists(test_dir)){ # first checking if it exists
  break
} else {
  # create a new sub directory for annotated images w/ masks
  dir.create(test_dir)
}

## base name for this set MAKE SURE TO CHANGE IF USING DIFF SET
base <- "runx_mcherry_40x_stitched_11132024_red_"

## takes all those with indexes of train and puts in train folder under new directory
for (i in train_ns) {
  f_image <- paste0(base,i,".tif")
  f_mask <- paste0(base,i,"_seg.npy")
  unsort_image <- file.path(new_direct,f_image)
  unsort_mask <- file.path(new_direct,f_mask)

  final_dict_image <- file.path(train_dir, f_image)
  final_dict_mask <- file.path(train_dir, f_mask)
  file.copy(unsort_image, final_dict_image, overwrite = F, recursive = F,
            copy.mode = T, copy.date = F)
  file.copy(unsort_mask, final_dict_mask, overwrite = F, recursive = F,
            copy.mode = T, copy.date = F)
}

## same code for test images
for (i in test_ns) {
  f_image <- paste0(base,i,".tif")
  f_mask <- paste0(base,i,"_seg.npy")
  unsort_image <- file.path(new_direct,f_image)
  unsort_mask <- file.path(new_direct,f_mask)

  final_dict_image <- file.path(test_dir, f_image)
  final_dict_mask <- file.path(test_dir, f_mask)
  file.copy(unsort_image, final_dict_image, overwrite = F, recursive = F,
            copy.mode = T, copy.date = F)
  file.copy(unsort_mask, final_dict_mask, overwrite = F, recursive = F,
            copy.mode = T, copy.date = F)
}

print(paste0("Total Number of Test Files:", as.character(length(test_ns)), "
             Number of Test Files + Masks",length(list.files(test_dir))))

## THIS SCRIPT HAS BEEN RAN AND TEST/TRAIN FILES ARE THERE
