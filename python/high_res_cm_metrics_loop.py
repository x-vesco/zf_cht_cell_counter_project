## Purpose: To get metrics and formulas that allow us to see confusion matrix statistics
import os 
import numpy as np
import matplotlib.pyplot as plt
from cellpose import core, utils, io, models, metrics
from cellpose.io import imread
import matplotlib.pyplot as plt
from cellpose import train
import random 
import pandas as pd
import re

print("working directory:")
print(os.getcwd()) ## ensure in right wd 
print("The enviroment below should be cellpose:")
print(os.environ['CONDA_DEFAULT_ENV']) 

## FUNCTIONS --- NOT PART OF IMAGES LOOP
def flatten_average_precision(masks_true, masks_pred, threshold):
    """
    wrapper function to find mean average precision (ap), true positives (tp), false positives (fn), and false negatives (fn)
    args:
        masks_true: list of np.darray(s) : ground true masks
        masks_pred: list of np.darray(s) : predicted masks
        thresholds (list): list of IOU thresholds for each evaluation
    returns:
        prec_results_dict (dict): a dictionary where each metrics, threshold pair is a name and values are metrics -- recall and f1 score are also calculated
    note: cellpose, metrics needs to be loaded
    """
    ap, tp, fp, fn = metrics.average_precision(masks_true, masks_pred, threshold)
    ap_mean = ap.mean(axis=0)
    tp_mean = tp.mean(axis=0)
    fp_mean = fp.mean(axis=0)
    fn_mean = fn.mean(axis=0)
    prec_results_dict = {}
    for i, th in enumerate(threshold):
        recall = tp_mean[i] / (tp_mean[i] + fn_mean[i]) if (tp_mean[i] + fn_mean[i]) > 0 else 0
        f1_score = (2 * ap_mean[i] * recall) / (ap_mean[i] + recall) if (ap_mean[i] + recall) > 0 else 0
        prec_results_dict[f"ap_{th}"] = ap_mean[i]
        prec_results_dict[f"tp_{th}"] = tp_mean[i]
        prec_results_dict[f"fp_{th}"] = fp_mean[i]
        prec_results_dict[f"fn_{th}"] = fn_mean[i]
        prec_results_dict[f"recall_{th}"] = recall
        prec_results_dict[f"f1_score_{th}"] = f1_score

    return(prec_results_dict)

# Define a function to replace ~ with the home directory
def resolve_path(path):

    return os.path.expanduser(path)

## save path for csvs with summary data of metrics
output_path = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

if os.path.exists(output_path):
  print(f"The file {output_path} exists")
else:
  print("Output path for csv does not exist ")

## Training/Testing Images were assigned in loading_high_res_annot_files_cellpose.R Training images created in loading_annot_files_cellpose.ipynb 
##  15 training images and 4 testing images
## file paths for metric directory -- root directory is 11122024_training_images_masks
train_dir = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/train')
test_dir = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024_training_images_masks/test')
## where models will be saved 
model_root_dir = resolve_path('/workspace/ai_imaging_models/models/models')
## where output csv is saved
output_path = resolve_path('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')


## the train and test directories -- images / masks loading in their formatting 
output = io.load_train_test_data(train_dir, test_dir, mask_filter='_seg.npy')
train_data, train_labels, train_image_names, test_data, test_labels, test_image_names = output

# regex pattern of model names
pattern = r"high_res_(?P<starting_model>[^_]+(?:_[^_]+)?)_lr(?P<learning_rate>[\d.]+)_ft(?P<flow_threshold>[\d.]+)_ct(?P<cellprob_threshold>-?[\d.]+)_ep(?P<epoch>\d+)"

# empty lists to add in dictionaries for each parameter combination 
train_dict_list = []
test_dict_list = []
# empty list to add all parameters that did not run 
did_not_run_list = []

## LOOP FOR ALL MODELS
# interates through all model directories -- only utilizes high_res models 
# matches parameters so can utilize when rereunning model 
for  model_name in os.listdir(model_root_dir):
    match = re.match(pattern, model_name)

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

    else:
        print(f"Pattern did not match for: {model_name}")

    full_model_path = os.path.join(model_root_dir,model_name)

    # loading named model 
    model = models.CellposeModel(gpu=True, pretrained_model=full_model_path)


    # run model on training images
    # try:
    #     train_masks = model.eval(train_data, 
    #                                 channels=[0,0],
    #                                 min_size = 5,
    #                                 flow_threshold=param_dict['flow_threshold'],
    #                                 cellprob_threshold=param_dict['cellprob_threshold']
    #                                 )
    # except Exception as error:
    #     print(f"Train: Did Not Run for:{model_name}")
    #     no_run_dict = {**param_dict, 'type': 'test', 'error': str(error)}
    #     did_not_run_list.append(no_run_dict)
    # run model on test images
    try:
        test_masks = model.eval(test_data, 
                                    channels=[0,0],
                                    min_size = 5,
                                    flow_threshold=param_dict['flow_threshold'],
                                    cellprob_threshold=param_dict['cellprob_threshold']
                                    )
    except Exception as error:
        print(f"Test: Did Not Run for:{model_name}") 
        no_run_dict = {**param_dict, 'type': 'test', 'error': str(error)}
        did_not_run_list.append(no_run_dict)

    ## summary statistics, average precision, recall, tp, tn, fp for  train and test
    # prec_dict_train = flatten_average_precision(train_labels, train_masks[0], threshold=[0.3, 0.5, 0.6, 0.7, 0.8, 0.9])
    prec_dict_test = flatten_average_precision(test_labels, test_masks[0], threshold=[0.3, 0.5, 0.6, 0.7, 0.8, 0.9])

    ## adding in param dictionaries for each 
    # train_dict_all_values = prec_dict_train | param_dict
    test_dict_all_values = prec_dict_test | param_dict
    ## appending to list of dictionaries -- each with metrics + paramaters 
    # train_dict_list.append(train_dict_all_values)
    test_dict_list.append(test_dict_all_values)

    print(f"Completed: {model_name}")

## coverting list of dictionaries of metrics + parameters to df 
# df_train_metrics = pd.DataFrame(train_dict_list)
df_test_metrics = pd.DataFrame(test_dict_list)
df_did_not_run = pd.DataFrame(did_not_run_list)

# save results  + errors to CSV files
# df_train_metrics.to_csv(os.path.join(output_path, 'high_res_confusion_metrics_train.csv'), index=False)
df_test_metrics.to_csv(os.path.join(output_path, 'high_res_confusion_metrics_test.csv'), index=False)
df_did_not_run.to_csv(os.path.join(output_path, 'high_res_confusion_metrics_did_not_run.csv'), index=False)

