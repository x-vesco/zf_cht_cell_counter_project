## NEED CELLPOSE CONDA ENV

train_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/train')
test_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/test')
model_path = ('/workspace/ai_imaging_models/models/models/high_res_cyto3_lr0.001_ft1.0_ct-2_ep38')

def load_images_and_masks_from_dir(image_dir, image_ext=".png", mask_ext="_seg.npy"):
    """
    load all images and their corresponding mask arrays from a directory.
    args:
        image_dir (str): Path to directory containing images and *_seg.npy files.
        image_ext (str): Extension of the image files to look for.
        mask_ext (str): Suffix pattern of mask files.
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
            mask_path = os.path.join(image_dir, root + mask_ext)
            if os.path.exists(mask_path):
                roots.append(root)

    images = []
    masks = []
    for root in roots:
        img_path = os.path.join(image_dir, root + image_ext)
        mask_path = os.path.join(image_dir, root + mask_ext)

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
          model_type = "cellpose",
          pattern=True,
          simp_npy=False,
          img_ext = "png", 
          mask_ext = "_mask.png",
          flow_threshold = None,
          cellprob_threshold = None,
          overlay=False,
          rgb_to_grey = None):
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
      img_ext (str): end file type for images "tif" or "png"
      mask_ext (str): end file type for masks "_mask.png" or "_seg.npy"
      overlay (bol): create overlay of images predicted and true masks on top of image
      
    returns:
      2 large images (12inx8in) with image, predicted, and true mask for 3 train (or) 3 test images
    '''
    # loading in necessary packages -- maybe this should go outside -- ask Dr. Blaser
    import os, shutil
    import sys
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.pyplot as plt
    import pandas as pd
    import re
    from glob import glob
    from PIL import Image 
    from natsort import natsorted
    import matplotlib.cm as cm
    import torch
    from cellpose.io import imread

    ## realated to instance segmentation 
    if model_type == "own":
        from torchvision.transforms import Grayscale
        from scipy import ndimage as ndi
        from skimage.segmentation import watershed, relabel_sequential
        from skimage.feature import peak_local_max
        from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
        from skimage.measure import regionprops
    from skimage.morphology import remove_small_objects
    if model_type == "cellpose":
        from cellpose import io, metrics, dynamics
        from cellpose import models, io

    
    build_path = os.path.abspath(os.path.join(__file__, '..', '..', 'tail', 'build'))
    sys.path.append(build_path)

    import a03_unet_functions as unf

    if not os.path.exists(image_dir_path):
        image_dir_path = os.path.expanduser(image_dir_path)
    
    all_files = os.listdir(image_dir_path)
    # expand paths
    roots = []
    for f in all_files:
        if f.endswith(img_ext) and not f.endswith("_mask.png"):
            root = f.replace(img_ext, "")
            mask_path = os.path.join(image_dir_path, root + mask_ext)
            if os.path.exists(mask_path):
                roots.append(root)

    # get files
    if simp_npy:
          img_names = []
          img_data = []
          img_labels = []
          for root in (roots):
              mask_path = os.path.join(image_dir_path, root + mask_ext)
              img_path = os.path.join(image_dir_path, root + img_ext)
              if os.path.exists(mask_path):
                  img_names.append(img_path)
                  img = imread(img_path)
                  if img.ndim == 3 and model_type == "cellpose":
                      img = np.transpose(img, (2, 0, 1)) 
                      img = img.astype(np.float32) / 255.0
                  img_data.append(img)
                  img_labels.append(np.load(mask_path, allow_pickle=True))
    if not simp_npy:
        img_names, img_data, img_labels=load_images_and_masks_from_dir(image_dir_path)

    # loading named model 
    if model_type == "cellpose":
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
                  param_dict['epoch'] = variables['epoch']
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
            cellprob_threshold = cellprob_threshold 
            flow_threshold = flow_threshold
            try:
              ## this exception was created for SAM--does not have channels nor min_size
                img_masks, img_flows, img_styles = model.eval(img_data, 
                                      flow_threshold=flow_threshold,
                                      cellprob_threshold=cellprob_threshold)
            except Exception as error:
                print(f"Did Not Run for:{model_path}")
            
            print(f"# of images: {len(img_data)}")
            print(f"# of ground-truth labels: {len(img_labels)}")
            print(f"# of predicted masks: {len(img_masks)}")
            
    elif model_type == "own":
        # device should be cuda 
        device = "cuda" if torch.cuda.is_available() else "cpu"

        ## setting up what model is first
        model = unf.UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    
        ## loading in state dict -- this rn will be epoch 20
        model.load_state_dict(torch.load(model_path))

          
    for i in idx:
        ## back to original dimensions
        if model_type == "cellpose":
            img = np.transpose(img_data[i], (1, 2, 0)) if img_data[i].shape[0] > 1 else img_data[i][0]
        if model_type == "own":
            img = img_data[i]
        if overlay:
            if model_type == "cellpose":
                pred_mask_np = img_masks[i] # Predicted Mask
            if model_type == "own":
                ## transpose so shape fits
                img = np.transpose(img, (2, 0, 1))
                img_torch = torch.from_numpy(img).float().to(device).unsqueeze(0)  # add batch dim at first dim
  
                ## greyscale for watershed
                grayscale_transform = Grayscale(num_output_channels=1)
                img_grey = grayscale_transform(img_torch)
                img_np = img_grey.cpu().numpy()
                img_np = img_np.squeeze()

                with torch.no_grad():
                    y_pred = model(img_torch)  # forward pass 
                ## clone so safer
                y_pred_copy = y_pred.clone()
                
                y_pred_copy[y_pred_copy < 0] = 0
                y_pred_copy[y_pred_copy > 0] = 1
                
                ## binary mask
                binary_cells = y_pred_copy.cpu().detach().numpy()
                binary_cells = np.squeeze(binary_cells)
  
                ## baseline connected components 
                cc_label = label(binary_cells)
                cc_label_mask = cc_label[0]
                
                ## do not want cc_label_mask with many 1-pixel peaks
                cc_label_mask_no_smalls = remove_small_objects(cc_label_mask, min_size=4)
                cc_label_mask_seq, _, _ = relabel_sequential(cc_label_mask_no_smalls)
                

                # intensity-based peaks per component
                coords = peak_local_max(
                    img_np,
                    labels=cc_label_mask_seq, 
                    threshold_rel = 0.3,
                    min_distance=2, 
                    num_peaks_per_label=5)
                
                # coords to marker image
                local_max = np.zeros_like(img_np, dtype=bool)
                local_max[tuple(coords.T)] = True
                markers = ndi.label(local_max)[0]
                
                # apply watershed (only inside mask)
                watershed_mask = watershed(-img_np, markers=markers, mask=binary_cells)
                watershed_mask, _, _ = relabel_sequential(watershed_mask)
                
                pred_mask_np = watershed_mask  
                  
                img = np.transpose(img, (1, 2, 0))
                print(f"img np.max {np.max(img)}")


            gt_mask_np = img_labels[i] # Ground Truth Mask
            
            # Create an RGB overlay mask
            rgb_array = np.zeros((pred_mask_np.shape[0], pred_mask_np.shape[1], 3), dtype=np.uint8)
        
            # Define colors
            color_pred = [255, 0, 0]      # Red for prediction only
            color_gt = [0, 255, 0]        # Green for ground truth only
            color_overlap = [0, 0, 255]   # Blue for overlap (both masks)
        
            # Apply colors based on mask values
            rgb_array[(pred_mask_np != 0) & (gt_mask_np != 0)] = color_overlap  # Overlap → Blue
            rgb_array[(pred_mask_np != 0) & (gt_mask_np == 0)] = color_pred     # Prediction only → Red
            rgb_array[(pred_mask_np == 0) & (gt_mask_np != 0)] = color_gt       # Ground truth only → Green
        
            # PLOT BOTH IMAGES IN ONE FIGURE (SUPER TIGHT)
            fig = plt.figure(figsize=(8, 8), dpi=300)  # 0 tight layout
            plt.imshow(img)  #  original image 
            plt.imshow(rgb_array, alpha=0.5)   # mask
            plt.axis("off")
            plt.title("Mask Overlap")
            plt.tight_layout(pad=0.1)
            plt.show()
        else: 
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

        
