## creating test and train partitions -- alongside pngs for custom dataset
from PIL import Image
import os 
import random
import shutil

# Root path for directory where jsons were created 
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')

# Collect unique root names
all_files = os.listdir(root_dir)
root_names = list(set(
    f.split("_mask.png")[0] if f.endswith("_mask.png") 
    else f.split(".json")[0] if f.endswith(".json") 
    else f.split(".tif")[0] if f.endswith(".tif") 
    else None
    for f in all_files
    if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
))
hspc_annot_names = list() 
hspc_no_annot_names = list()

for root_name in root_names:
    if os.path.exists(os.path.join(root_dir,root_name+'_seg.npy')): 
        hspc_annot_names.append(root_name)
    else:
        hspc_no_annot_names.append(root_name)

## 70% clean goes to train_data 
train_roots_w_hspcs = random.sample(hspc_annot_names, k = round(len(hspc_annot_names)*.7))
## 30% goes to test_data 
test_roots_w_hspcs = list(set(hspc_annot_names) - set(train_roots_w_hspcs))

## adding in all no hspcs annotation to training data
train_roots_all = train_roots_w_hspcs + hspc_no_annot_names

def convert_png_file_path_change(roots, root_dir, new_dir):
    
    ## expand path 
    new_dir = os.path.expanduser(new_dir)
    root_dir = os.path.expanduser(root_dir)

    ## create directory if does not exist
    if not os.path.exists(new_dir):
        os.makedirs(new_dir)
    
    for i in roots:
        tif_image = os.path.join(root_dir,i+'.tif')
        mask_image = os.path.join(root_dir,i+'_mask.png')
        png_path = os.path.join(root_dir,i+'.png')
        seg_npy_mask = os.path.join(root_dir,i+'_seg.npy')

        # Open the TIFF image
        tif_load_image = Image.open(tif_image)
        # Convert the image to JPEG format
        png_image = tif_load_image.convert("RGB")
        # Save the JPEG image
        png_image.save(png_path)
        # ensure all have masks 
        if os.path.exists(mask_image):
            shutil.copy(png_path, os.path.join(new_dir,i+'.png'))
            shutil.copy(mask_image, os.path.join(new_dir,i+'_mask.png'))
        if os.path.exists(seg_npy_mask):
            shutil.copy(seg_npy_mask, os.path.join(new_dir,i+'_seg.npy'))


## Train Data -- onverting images to pngs, moving to train dataset with mask

train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/pytorch_tail_raw_images/train'
convert_png_file_path_change(train_roots_all, root_dir, train_dir)

## Test Data -- converting images to pngs, moving to test dataset with mask

test_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/pytorch_tail_raw_images/test'
convert_png_file_path_change(test_roots_w_hspcs, root_dir, test_dir)