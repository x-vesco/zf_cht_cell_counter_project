import json
import numpy as np
import pandas as pd
from datetime import datetime
import os 

mets_path = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_met.csv'
mets = pd.read_csv(mets_path)
train_losses = mets['train_loss'].to_list()
test_losses = mets['train_loss'].to_list()
epochs = mets['epochs_list'].to_list()
train_dcs = mets['train_dc'].to_list()
test_dcs = mets['test_dc'].to_list()
test_cell_percs = None
train_cell_percs = None

ap_metrics_output_path = None
date_mm_dd_yyyy = "08_13_2026"
user = "vesc06"
mask_suffix = "_seg.npy"
implementation = "Unet"
starting_model = None
pos_weight = None
aug_type = "original"
rgb_to_grey = "stdgreyconv"
learning_rate = 3e-4
fract_cell_threshold = 0.7
needs_interpol = False
mask_type = "hspc"
number_non_improve = 10
metric_output_path = mets_path
hspcs_count_csv = None
ap_metrics_csv = mets_path.replace("_met.csv", "_ap_metrics.csv") 
weighted_BCEWithLogitsLoss = True
json_path = mets_path.replace("_met.csv", ".json")
model_path = mets_path.replace("_met.csv", "_ckpt.pth")
hspcs_count_output_path = None
train_aug_multiply = 3
batch_size = 32

root_dir = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch"

save_dict = {
    # run info
    "date":  date_mm_dd_yyyy, 
    "time": datetime.now().strftime("%H:%M:%S"),
    "mach_date_time": datetime.now().isoformat(timespec="seconds"),
    "user": user,

    # dataset info
    "dataset_source": str(root_dir),
    "train_size": 63,
    "test_size": 8,
    "mask_suffix": mask_suffix,
    "train_imgs": sorted({f for f in os.listdir(os.path.join(root_dir, "train")) if f.lower().endswith(".png") and not f.lower().endswith("_mask.png")}),
    "test_imgs": sorted({f for f in os.listdir(os.path.join(root_dir, "test")) if f.lower().endswith(".png") and not f.lower().endswith("_mask.png")}),
    
    # model info
    "model_architecture": implementation,
    "pos_weight": None,

    # training params
    "aug_type": aug_type,
    "rgb_to_grey": rgb_to_grey,
    "train_aug_multiply": train_aug_multiply,
    "batch_size": batch_size,
    "learning_rate": learning_rate,
    "epochs": epochs,
    "epochs_completed": len(train_losses),
    "fract_cell_threshold": fract_cell_threshold,
    "needs_interpol": needs_interpol,
    "mask_type": mask_type,
    "weighted_BCEWithLogitsLoss": weighted_BCEWithLogitsLoss,
    "number_non_improve": number_non_improve,

    # results
    "final_train_loss": train_losses[-1],
    "final_test_loss": test_losses[-1],
    "final_train_dice": train_dcs[-1],
    "final_test_dice": test_dcs[-1],
    "best_test_loss": min(test_losses),
    "final_train_cell_perc": train_cell_percs[-1] if train_cell_percs else None,
    "final_test_cell_perc": test_cell_percs[-1] if test_cell_percs else None,

    # output paths
    "model_path": model_path,
    "metric_csv": metric_output_path,
    "hspcs_count_csv": hspcs_count_output_path,
    "ap_metrics_csv": ap_metrics_output_path
}

with open(json_path, "w") as f:
    json.dump(save_dict, f, indent=2)
print(f"Metadata saved to {json_path}")

