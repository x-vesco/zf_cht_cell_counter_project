## PURPOSE: VISUALIZE THE ROIS OF THE MOST ACCURATE MODEL
## importing necessary packages 
import os 
import numpy as np
import matplotlib.pyplot as plt
from cellpose import models, io
from cellpose.io import imread
import matplotlib.pyplot as plt
from cellpose import train
import random 
import pandas as pd

# Define a function to replace ~ with the home directory
def resolve_path(path):
    return os.path.expanduser(path)
  
print("working directory:")
print(os.getcwd()) ## ensure in right wd 
print("The enviroment below should be cellpose:")
print(os.environ['CONDA_DEFAULT_ENV']) 

test_dir = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/test')

##data frame with training results
high_res_train_df = pd.read_csv("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/high_res_cellpose_opt_loop_results.csv")

#3 find maximum for average accuracy test
max_hyper_param = high_res_train_df.loc[high_res_train_df["avg_accuracy_test"].idxmax()]

## defining  hyperperameters for high perforing model
starting_model = max_hyper_param['starting_model']
flow_threshold = max_hyper_param['flow_threshold']
cellprob_threshold = max_hyper_param['cellprob_threshold']
learning_rate = max_hyper_param['learning_rate']
epoch = max_hyper_param['epoch']

## forming filepath to model
root_model_path = '/workspace/ai_imaging_models/models/models'
epoch_p = f"high_res_{starting_model}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}_ep{epoch}"
## full path for model
full_path = os.path.join(root_model_path, epoch_p)

print(f"Model exists: {os.path.exists(full_path)}")

print(f"Directory exists: {os.path.exists(test_dir)}")
print(f"Contents of the directory: {os.listdir(test_dir)}")

files = io.get_image_files(test_dir, '_seg.npy')

print(files)

# reading in images
images = [io.imread(f) for f in files]
 
 # declare model
model = models.CellposeModel(gpu=True, 
                              pretrained_model=full_path)

print("Code is still running after the warning")

## extracting masks, flows, and styles from model 
masks, flows, styles = model.eval(images, 
                                  channels=[0, 0],
                                  diameter=20, ## this was average diameter -.4
                                  flow_threshold=flow_threshold,
                                  cellprob_threshold=cellprob_threshold)

from cellpose import io


## saving masks in folders
io.save_masks(images, 
              masks, 
              flows, 
              files, 
              channels=[0, 0],
              png=True, # save masks as PNGs and save example image
              tif=True, # save masks as TIFFs
              save_txt=True, # save txt outlines for ImageJ
              save_flows=False, # save flows as TIFFs
              save_outlines=False, # save outlines as TIFFs 
              save_mpl=True # make matplotlib fig to view (WARNING: SLOW W/ LARGE IMAGES)
              )
              
f = files[0]
plt.figure(figsize=(12,4), dpi=300)
plt.imshow(io.imread(os.path.splitext(f)[0] + '_cp_output.png'))
plt.axis('off')
