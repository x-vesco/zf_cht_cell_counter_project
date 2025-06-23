## NEED CELLPOSE CONDA ENV

train_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/train')
test_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/test')
model_path = ('/workspace/ai_imaging_models/models/models/high_res_cyto3_lr0.001_ft1.0_ct-2_ep38')

def load_images_and_masks_from_dir(image_dir, image_ext=".png", mask_suffix="_seg.npy"):
    """
    load all images and their corresponding mask arrays from a directory.
    args:
        image_dir (str): Path to directory containing images and *_seg.npy files.
        image_ext (str): Extension of the image files to look for.
        mask_suffix (str): Suffix pattern of mask files.
    returns:
        roots (list): List of base names (without extension or suffix).
        images (list): List of image arrays.
        masks (list): List of mask arrays.
    """
    from cellpose.io import imread

    image_dir = os.path.expanduser(image_dir)
    all_files = os.listdir(image_dir)

    # get base names of images that have both image and mask
    roots = []
    for f in all_files:
        if f.endswith(image_ext):
            root = f.replace(image_ext, "")
            mask_path = os.path.join(image_dir, root + mask_suffix)
            if os.path.exists(mask_path):
                roots.append(root)

    images = []
    masks = []
    for root in roots:
        img_path = os.path.join(image_dir, root + image_ext)
        mask_path = os.path.join(image_dir, root + mask_suffix)

        img = imread(img_path)
        if img.ndim == 3:
            img = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
        elif img.ndim == 2:
            img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0
        else:
            raise ValueError(f"Unexpected image shape: {img.shape}")

        mask = np.load(mask_path, allow_pickle=True)

        images.append(img)
        masks.append(mask)

    return roots, images, masks



def images_test_1_image_idx(
          image_dir_path, 
          model_path, 
          idx, 
          pattern=True,
          simp_npy=False,
          end_ext = "png", 
          flow_threshold = None,
          cellprob_threshold = None):
    '''
    function to print three test and train images with corresponding masks for chosen indices
    
    args:
      train_dir_path: directory for training images
      test_dir_path: directory for testing images
      model_path: full path of model looking to visualize
      idx: the idx of the image you want to see 
      pattern (bol): if positive, matches model path to high_res pattern: if not
          flow_threshold - must be declared 
          cellprob_threshold - must be declared
      simp_npy (bol): TRUE -- when working with recreated seg_npy files after image roations, cht seg, etc.
      end_ext (str): end file type for images "tif" or "png"
      
    return:
      2 large images (12inx8in) with image, predicted, and true mask for 3 train (or) 3 test images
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
    full_image_dir = os.path.expanduser(image_dir_path)
    img_files = [f for f in natsorted(glob(f'{full_image_dir}/*{end_ext}')) 
                 if not f.endswith(f'_mask{end_ext}')]
    img_seg = natsorted(glob(f'{full_train_dir}/*.npy'))
    print(f"Train data{len(full_image_dir)}")


    # get files
    if simp_npy:
          roots = [os.path.splitext(os.path.basename(f))[0] for f in img_files]
          valid_img_files = []
          img_data = []
          img_labels = []
          for img_file, root in zip(img_files, roots):
              mask_path = os.path.join(full_image_dir, root + mask_suffix)
              if os.path.exists(mask_path):
                  valid_img_files.append(img_file)
                  img = imread(img_file)
                  img = np.transpose(img, (2, 0, 1)) if img.ndim == 3
                  img = img.astype(np.float32) / 255.0
                  img_data.append(img)
                  img_labels.append(np.load(mask_path, allow_pickle=True))
        if not simp_npy:
            img_names, img_data, img_labels =  load_images_and_masks_from_dir(full_image_dir)

    # loading named model 
    model = models.CellposeModel(gpu=True, pretrained_model=model_path)

    # regex pattern of model names
    if pattern:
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
              try:
                  img_masks, img_flows, img_styles = model.eval(img_data, 
                                              channels=[0,0],
                                              min_size = 10,
                                              flow_threshold=param_dict['flow_threshold'],
                                              cellprob_threshold=param_dict['cellprob_threshold']
                                              )
              except Exception as error:
                  print(f"Did Not Run for:{model_path}")

    if not pattern:
        starting_model = starting_model 
        flow_threshold = flow_threshold

        try:
          ## this exception was created for SAM--does not have channels nor min_size
            img_masks, img_flows, img_styles = model.eval(img_data, 
                                  flow_threshold=flow_threshold,
                                  cellprob_threshold=cellprob_threshold
                                  )
        except Exception as error:
            print(f"Did Not Run for:{model_path}")

    for i in idx:
        ## back to original dimensions
        img = np.transpose(img_data[i], (1, 2, 0)) if img_data[i].shape[0] > 1 else img_data[i][0]

        # Plot the test image
        plt.subplot(1, 3, 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title('Test Image')
        
        # Plot the predicted label
        plt.subplot(1, 3, 2)
        plt.imshow(img_masks[i], cmap=cm.nipy_spectral)
        plt.axis('off')
        plt.title('Predicted Label')
        
        # Plot the true label
        plt.subplot(1, 3, 3)
        plt.imshow(img_labels[i], cmap=cm.nipy_spectral)
        plt.axis('off')
        plt.title('True Label')
        
        # Adjust layout and show the plot
        plt.tight_layout()
        plt.show()

