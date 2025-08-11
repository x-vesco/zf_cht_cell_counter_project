## Purpose: To find which parameters described in cellpose are most suitable to create cellpose model of **high-res** data
## these images are much larger -- dim = 5076Wx2467H (pixels)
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

## Training/Testing Images were assigned in loading_high_res_annot_files_cellpose.R Training images created in loading_annot_files_cellpose.ipynb 
##  15 training images and 4 testing images

## file paths for train and test directories -- root directory is 11122024_training_images_masks
train_dir = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/train')
test_dir = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/test')

## where models will be saved 
save_path = resolve_path('/workspace/ai_imaging_models/models')
## where output csv is saved
output_path = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

## formula to calculate overall accuracy for each epoch
def calculate_overall_accuracy(exp, cal):
    if len(exp) != len(cal):
        raise ValueError("Lengths of experimental and calculated data do not match.")
    return sum(100 * (1 - abs((c - e) / e)) for e, c in zip(exp, cal)) / len(exp)

## this finds the ground truth for each ROI -- it calculates the max value of masks 
## since bg = 0 and each mask is unique integer -- this is how many ROIs for each image

## first the formula to do so 
def calc_orginal_n_masks(dir):
    org_vec = [] # vector with original masks values -- from Xavier's annotations in Cellpose GUI interface
    for f in os.listdir(dir):
        print(f)
        expanded_dir = os.path.expanduser(dir)
        print(f"Checking expanded path: {expanded_dir}")

        if f.endswith('_seg.npy'):  # Ensure only segmentation files are processed
            org_train_path = os.path.join(dir, f)
            data = np.load(org_train_path, allow_pickle=True) # Load the .npy file
            if isinstance(data, np.ndarray): # If `data` is an ndarray, convert to dictionary
                data = data.item()
            outlines = data['outlines']   # Extract 'outlines' 
            max_value = np.max(outlines) ## finds max mask value in image
            org_vec.append(max_value) ## appending onto vector to comp with calc masks 
    return org_vec

org_masks_train = calc_orginal_n_masks(train_dir) ## calculating for training set 
org_masks_test = calc_orginal_n_masks(test_dir) ## testing set

## TEST PARAMETERS -- these are what the loop is based off of 
## testing to see what best set of "conditions" for our starting models that represent diverse datasets
starting_models = ['nuclei', 'cyto3', 'tissuenet_cp3']
learning_rates = [0.001, 0.005, 0.01]  
n_epochs = [2, 6, 10, 14, 20] ## epoch 2-20, only even (2, 4, 6, etc.)
flow_thresholds = [0.4, 1] ## Took out 0 threshold range (.1-3) higher = more cells
cellprob_thresholds = [0, -2] ## range (-6 to 6) lower includes more cells

results = [] ## placeholder for results


weight_decay = .001 ### parameter not changed in loop 

## This is the nested loop to test for each parameter (4 in total listed above)
for starting_model in starting_models:
     for learning_rate in learning_rates:
          for flow_threshold in flow_thresholds:
               for cellprob_threshold in cellprob_thresholds:
                  print(f"Training with {starting_model}, LR = {learning_rate}, Flow Th={flow_threshold}, Cellprob Th={cellprob_threshold}")

                  # start logger (to see training across epochs)
                  logger = io.logger_setup()

                  # DEFINE CELLPOSE MODEL (without size model)
                  model = models.CellposeModel(gpu=True, model_type=starting_model)

                  # using greyscale -- as we have GFP and mCherry images
                  channels = [0, 0]

                  # get files R = 1 Gr = 2 B = 3 [cytoplasm, nuclei] 
                  output = io.load_train_test_data(train_dir, test_dir, mask_filter='_seg.npy')
                  train_data, train_labels, _, test_data, test_labels, _ = output

                  ## creating lists to store ROIS per each epoch in -- will be list of lists
                  tot_masks_test = []
                  tot_masks_train = []

                  for epoch in n_epochs:
                        epoch_p = f"high_res_{starting_model}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}_ep{epoch}"
                        new_model_path = train.train_seg(model.net, train_data=train_data, 
                                train_labels=train_labels, 
                                test_data=test_data,
                                test_labels=test_labels,
                                channels=channels, 
                                save_path=save_path, 
                                n_epochs=epoch,
                                learning_rate=learning_rate, 
                                weight_decay=weight_decay, 
                                SGD=True,
                                nimg_per_epoch=15,
                                model_name=epoch_p)
                        train_masks, train_flows, train_styles = model.eval(         # Update new_model_path to point to the latest saved model
                                    train_data,
                                    channels=channels,
                                    diameter=None,  # Use model's learned diameter
                                    min_size = 10, 
                                    flow_threshold=flow_threshold,
                                    cellprob_threshold=cellprob_threshold
                        )
                        n_masks_train = []
                        for k in train_masks:
                              max_value = np.max(k)  # Get the maximum value of the mask
                              n_masks_train.append(max_value)  # Append the max value to the list
                              print(f"Epoch {epoch + 1}: Train data - {len(train_masks)} masks generated")
                        output_test = io.load_train_test_data(test_dir, mask_filter='_seg.npy')         # get files (during training, test_data is transformed so we will load it again)
                        test_spec_data, test_spec_labels = output_test[:2]
                        test_masks, test_flows, test_styles = model.eval(         # Evaluate on test data
                              test_spec_data,
                              channels=channels,
                              min_size = 10,
                              diameter=None,  # Use model's learned diameter
                              flow_threshold=flow_threshold,
                              cellprob_threshold=cellprob_threshold
                        )
                        n_masks_test = [] 
                        for j in test_masks:
                              max_value = np.max(j)  # Get the maximum value of the mask
                              n_masks_test.append(max_value)  # Append the max value to the list
                        print(f"Epoch {epoch + 1}: Test data - {len(test_masks)} masks generated")
                        avg_accuracy_test = calculate_overall_accuracy(n_masks_test, org_masks_test)
                        avg_accuracy_train = calculate_overall_accuracy(n_masks_train, org_masks_train)
                        avg_calc_test = np.mean(n_masks_test)
                        avg_calc_train = np.mean(n_masks_train)

                          # Save results for the current configuration and epoch
                        results.append({
                            'starting_model': starting_model,
                            'learning_rate': learning_rate,
                            'flow_threshold': flow_threshold,
                            'cellprob_threshold': cellprob_threshold,
                            'epoch': epoch,
                            'avg_accuracy_train': avg_accuracy_train,
                            'avg_accuracy_test': avg_accuracy_test,
                            'avg_masks_train': avg_calc_train,
                            'avg_masks_test': avg_calc_test
                        })

# Convert results to a DataFrame
results_df = pd.DataFrame(results)

# Save results to a CSV file
results_df.to_csv(os.path.join(output_path, 'high_res_cellpose_opt_loop_results.csv'), index=False)
       
