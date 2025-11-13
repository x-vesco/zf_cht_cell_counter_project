## NEED CELLPOSE CONDA ENV

train_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/train')
test_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/test')
model_path = ('/workspace/ai_imaging_models/models/models/high_res_cyto3_lr0.001_ft1.0_ct-2_ep38')


def images_test_1_image_idx_overlay(test_dir_path, model_path, idx):
    '''
    function to print three test and train images with corresponding masks for chosen indices
    train_dir_path: directory for training images
    test_dir_path: directory for testing images
    model_path: full path of model looking to visualize
    idx: the idx of the image you want to see 
    return:2 large images (12inx8in) with image, predicted, and true mask for 3 train (or) 3 test images
    '''
    # loading in necessary packages -- maybe this should go outside -- ask Dr. Blaser
    import os, shutil
    import numpy as np
    import matplotlib.pyplot as plt
    from cellpose import models, io
    from cellpose.io import imread
    import matplotlib.pyplot as plt
    import pandas as pd
    import re
    from glob import glob
    from PIL import Image 
    from natsort import natsorted
    import matplotlib.cm as cm

    # expand paths
    full_train_dir = os.path.expanduser(train_dir_path)
    full_test_dir = os.path.expanduser(test_dir_path)
    
    train_files = natsorted(glob(f'{full_train_dir}/*.tif'))
    train_seg = natsorted(glob(f'{full_train_dir}/*.npy'))

    test_files = natsorted(glob(f'{full_test_dir}/*.npy'))
    test_seg = natsorted(glob(f'{full_test_dir}/*.npy'))


    # get files
    output = io.load_train_test_data(full_train_dir, full_test_dir, mask_filter='_seg.npy')

    train_data, train_labels, train_image_names, test_data, test_labels, test_image_names = output
    
    print(f"Train data{len(train_data)}")
    print(f"Test data{len(test_data)}")

    # regex pattern of model names
    pattern = r"/workspace/ai_imaging_models/models/models/high_res_(?P<starting_model>[^_]+(?:_[^_]+)?)_lr(?P<learning_rate>[\d.]+)_ft(?P<flow_threshold>[\d.]+)_ct(?P<cellprob_threshold>-?[\d.]+)_ep(?P<epoch>\d+)"


    match = re.match(pattern, model_path)

    if match:
        # extract variables into a dictionary
        variables = match.groupdict()
        # create smaller dict with just values we need and correct type
        param_dict = {}
        param_dict['starting_model'] = str(variables['starting_model'])
        param_dict['learning_rate'] = float(variables['learning_rate'])
        param_dict['flow_threshold'] = float(variables['flow_threshold'])
        param_dict['cellprob_threshold'] = float(variables['cellprob_threshold'])
        param_dict['epoch'] = int(variables['epoch'])

    # loading named model 
    model = models.CellposeModel(gpu=True, pretrained_model=model_path)

    # run model on training images
    try:
        train_masks, train_flows, train_styles = model.eval(train_data, 
                                    channels=[0,0],
                                    min_size = 10,
                                    flow_threshold=param_dict['flow_threshold'],
                                    cellprob_threshold=param_dict['cellprob_threshold']
                                    )
    except Exception as error:
        print(f"Train: Did Not Run for:{model_path}")
    # run model on test images
    try:
        test_masks,  test_flows, test_styles = model.eval(test_data, 
                                    channels=[0,0],
                                    min_size = 10,
                                    flow_threshold=param_dict['flow_threshold'],
                                    cellprob_threshold=param_dict['cellprob_threshold']
                                    )
    except Exception as error:
        print(f"Test: Did Not Run for:{model_path}") 

    image = test_data[idx] # Original Image
    pred_mask_np = train_masks[idx]  # Predicted Mask
    gt_mask_np = test_labels[idx] # Ground Truth Mask

    # Create an RGB overlay mask
    overlay = np.zeros((pred_mask_np.shape[0], pred_mask_np.shape[1], 3), dtype=np.uint8)

    # Define colors
    color_pred = [0, 0, 255]      # Blue for prediction only
    color_gt = [0, 255, 0]        # Green for ground truth only
    color_overlap = [255, 255, 0] # Yellow for overlap (both masks)

    # Apply colors based on mask values
    overlay[(pred_mask_np != 0) & (gt_mask_np != 0)] = color_overlap  # Overlap → Yellow
    overlay[(pred_mask_np != 0) & (gt_mask_np == 0)] = color_pred     # Prediction only → Red
    overlay[(pred_mask_np == 0) & (gt_mask_np != 0)] = color_gt       # Ground truth only → Green

    # PLOT BOTH IMAGES IN ONE FIGURE (SUPER TIGHT)
    fig, axes = plt.subplots(1, 2, figsize=(6, 2))  # Reduce width for tight layout
    
    # Original Image (Left)
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Mask Overlay (Right)
    axes[1].imshow(image)  # Show original image underneath
    axes[1].imshow(overlay, alpha=0.5)  # Overlay the masks with transparency
    axes[1].set_title("Mask Overlap")
    axes[1].axis("off")

    # Adjust spacing for a **small gap** between images
    plt.subplots_adjust(wspace=0.02, hspace=0.01)  # Reduce space between subplots
    
    # Ensure tight layout without excessive padding
    plt.tight_layout(pad=0.1)  # Set a small padding value
    plt.show()

# 
# import sys
# import random
# import os
# import shutil
# 
# og_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images_original_size_masks')
# cht_train_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/delete_later_plz')
# 
# three_piece_dir = og_root_dir.replace("chem_screen_test_images_original_size_masks", "temp_show_img_proc_delete")
# 
# if not os.path.exists(three_piece_dir):
#     os.mkdir(three_piece_dir)
# if not os.path.exists(cht_train_dir):
#     os.mkdir(cht_train_dir)
# 
# og_files = os.listdir(og_root_dir)
# og_imgs = []
# for i in og_files:
#   if i.endswith(".png") and not i.endswith("_mask.png"):
#       og_imgs.append(i)
#   
# random.seed(44320)
# rn_list = random.sample(og_imgs, 3)
# 
# for img in rn_list:
#   mask = img.replace(".png", "_mask.png")
#   seg_npy = img.replace(".png", "_seg.npy")
#   shutil.copy(os.path.join(og_root_dir, img), os.path.join(three_piece_dir, img))
#   shutil.copy(os.path.join(og_root_dir, mask), os.path.join(three_piece_dir, mask))
#   shutil.copy(os.path.join(og_root_dir, seg_npy), os.path.join(three_piece_dir, seg_npy))
# 
# dir_image_proc_cht(three_piece_dir, cht_train_dir, print_img=True)
# 
