## NEED CELLPOSE CONDA ENV

train_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/train')
test_dir_path = ('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_training_images_masks/test')
model_path = ('/workspace/ai_imaging_models/models/models/high_res_cyto3_lr0.001_ft1.0_ct-2_ep38')


def images_test_1_image_idx(test_dir_path, model_path, idx):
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

    # Plot the test image
    plt.subplot(1, 3, 1)
    plt.imshow(test_data[idx])
    plt.axis('off')
    plt.title('Test Image')
    
    # Plot the predicted label
    plt.subplot(1, 3, 2)
    plt.imshow(train_masks[idx], cmap=cm.grey, vmin=0, vmax=1)
    plt.axis('off')
    plt.title('Predicted Label')
    
    # Plot the true label
    plt.subplot(1, 3, 3)
    plt.imshow(test_labels[idx], cmap=cm.grey, vmin=0, vmax=1)
    plt.axis('off')
    plt.title('True Label')
    
    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()

