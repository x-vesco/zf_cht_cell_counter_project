import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from tqdm import tqdm
import polars as pl

## loading in the old functions
import dataset_transformations as dataset_transformations 
from dataset_transformations import TailDataset
import unet_functions as uf


# root directory
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/pytorch_tail_raw_images')

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# where model state directory will be saved
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

##---------------------TRAIN UNET FUNCTION START -------------------------------
def train_unet(root_dir, 
               aug_type,
               train_aug_multiply = 5, 
               batch_size = 16,
               learning_rate = 3e-4,
               epochs = 20):

    """
    Function to load in datasets created by Torchvision transformations,
    Run UNET model until a given number of Epochs and output metrics

    input:
    root_dir(str): file locations for images -- should have train + test folders inside
    aug_type (str): type of augmentation approach in Class of create_dataset_transformations.py
    train_aug_multiply(int): # of augmentations per given training image
    batch_size = # of training samples in one pass to update weights
    learning_rate = step size of moving towards loss function -- default taken from Carvana ex.
    ** note ** -- output_path + model_dir are global variables that needs to be defined

    output:
    saved_model(.pth): state dictionary of Pytorch model at diff checkpoints
    df_metrics(df, polar): polar df saved as csv that has loss, dcs for train test at each epoch
    *** also outputs two plots 1. dice over epcohs, 2. loss over epochs
    """
    # creating name, and filepaths for .pth(actual model), .csv(model metrics)
    save_name = (f"{aug_type}_03_06_25")
    save_pth = (f"{save_name}_checkpoint.pth")
    save_csv = (f"{save_name}_metrics.csv")

    # unique_model_path
    model_path = os.path.join(output_path,save_pth)
    # unique output path for csv 
    csv_output_path = os.path.join(output_path,save_csv)

    # init dataset for training
    train_dataset = TailDataset(
        root_path=root_dir,
        aug_type = aug_type,
        dataset_type="train",
        train_transform=True,  # Use training transformations
        train_aug_multiply=train_aug_multiply   # Multiply dataset size with augmentations
    )

    # init dataset for testing
    test_dataset = TailDataset(
        root_path=root_dir,
        aug_type = aug_type,
        dataset_type="test",
        train_transform=False  # No augmentations for test set
    )

    # Create DataLoaders for data loading -- using 8 workers 
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=8)

    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # using Adam optomizer 
    model = uf.UNet(in_channels=3, num_classes=1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    # emptying cache 
    torch.cuda.empty_cache()

    train_losses = []
    train_dcs = []
    train_cell_percs = []
    test_losses = []
    test_dcs = []
    test_cell_percs = []

    for epoch in tqdm(range(epochs)):
        model.train()
        
        train_running_loss = 0
        train_running_dc = 0
        train_running_cell_perc = 0

        for idx, (img, mask, image_path, aug_cushions) in enumerate(tqdm(train_loader, position=0, leave=True)):
            img = img.float().to(device)
            mask = mask.float().to(device)
            y_pred = model(img)
            optimizer.zero_grad()
            
            dc = uf.dice_coefficient(y_pred, mask)
            loss = criterion(y_pred, mask)

            # unbind 2 tensors to separate values and pair them together
            pair_cushions = list(zip(torch.unbind(aug_cushions[0]), torch.unbind(aug_cushions[1])))
            # convert to tuples of integers
            ab_cushions = [(int(a), int(b)) for a, b in pair_cushions]
            
            if aug_type == "original":
                # Compute cell detection percentage for each image in the batch
                for i in range(len(image_path)):                
                    train_all_cell_perc = list()  
                    single_image_path = image_path[i]  # Extract individual file path
                    single_mask = y_pred[i]  # Extract corresponding mask
                    one_pair_cushion = ab_cushions[i]# Ensure single_aug_cushion is a tensor and has the correct shape
                    ##DEBUG##print(f"{one_pair_cushion} one_pair_cushion")

                    cell_perc = uf.compute_detected_cell_percentage(mask=single_mask, image_path=single_image_path, aug_cushions=one_pair_cushion, perc_threshold=0.7)
                        ## Only those that are floats -- calculated % are used
                    if isinstance(cell_perc, float):
                        train_all_cell_perc.append(cell_perc)
            
            if aug_type == "original":
                train_avg_cell_perc = torch.tensor(sum(train_all_cell_perc) / len(train_all_cell_perc) if train_all_cell_perc else 0)                      

            train_running_loss += loss.item()
            train_running_dc += dc.item()
            if aug_type == "original":
                train_running_cell_perc += train_avg_cell_perc.item()

            loss.backward()
            optimizer.step()

        train_loss = train_running_loss / (idx + 1)
        train_dc = train_running_dc / (idx + 1)
        train_cell_perc = train_running_cell_perc / (idx + 1)

        train_losses.append(train_loss)
        train_dcs.append(train_dc)
        if aug_type == "original":
            train_cell_percs.append(train_cell_perc)

        model.eval()
        test_running_loss = 0
        test_running_dc = 0
        test_running_cell_perc = 0
        with torch.no_grad():
            for idx, (img, mask, image_path, aug_cushions) in enumerate(tqdm(test_loader, position=0, leave=True)):
                img = img.float().to(device)
                mask = mask.float().to(device)
                print(aug_cushions)
                y_pred = model(img)
                loss = criterion(y_pred, mask)
                dc = uf.dice_coefficient(y_pred, mask)

                # Compute cell detection percentage for each image in the batch
                for i in range(len(image_path)):
                    test_all_cell_perc = list()  
                    single_image_path = image_path[i]  # Extract individual file path
                    single_mask = y_pred[i]  # Extract corresponding mask

                    cell_perc = uf.compute_detected_cell_percentage(mask=single_mask, image_path=single_image_path, aug_cushions=(80,80), perc_threshold=0.7)
                    test_all_cell_perc.append(cell_perc)  
                
                test_avg_cell_perc = sum(test_all_cell_perc) / len(test_all_cell_perc) if test_all_cell_perc else 0                      
                        
                test_running_loss += loss.item()
                test_running_dc += dc.item()
                test_running_cell_perc += test_avg_cell_perc.item()

    
            test_loss = test_running_loss / (idx + 1)
            test_dc = test_running_dc / (idx + 1)
            test_cell_perc = test_running_cell_perc / (idx + 1)

        test_losses.append(test_loss)
        test_dcs.append(test_dc)
        test_cell_percs.append(test_cell_perc)

        print("-" * 30)
        print(f"Training Loss EPOCH {epoch + 1}: {train_loss:.4f}")
        print(f"Training DICE EPOCH {epoch + 1}: {train_dc:.4f}")
        print(f"Training Cell % Cover {epoch + 1}: {train_cell_perc:.4f}")
        print("\n")
        print(f"Validation Loss EPOCH {epoch + 1}: {test_loss:.4f}")
        print(f"Validation DICE EPOCH {epoch + 1}: {test_dc:.4f}")
        print(f"Validation Cell % Cover {epoch + 1}: {test_cell_perc:.4f}")
        print("-" * 30)

    # Saving the model
    torch.save(model.state_dict(), model_path)

    epochs_list = list(range(1, epochs + 1))
    
    # creating polar structure 
    df_loss_dc_export = pl.DataFrame({
        "epochs_list": epochs_list,
        "train_loss": train_losses,
        "test_loss": test_losses,
        "train_dc": train_dcs,
        "test_dc": test_dcs,
        "test_cell_perc": test_cell_percs,
    })


    if train_cell_percs :  # only add these columns if they exist
        df_loss_dc_export["train_cell_perc"] = train_cell_percs


    # save the polars df as a csv
    df_loss_dc_export.write_csv(csv_output_path)


    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_list, train_losses, label='Training Loss')
    plt.plot(epochs_list, test_losses, label='Validation Loss')
    plt.xticks(ticks=list(range(1, epochs + 1, 1))) 
    plt.title('Loss over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid()
    plt.tight_layout()

    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_list, train_dcs, label='Training DICE')
    plt.plot(epochs_list, test_dcs, label='Validation DICE')
    plt.xticks(ticks=list(range(1, epochs + 1, 1)))  
    plt.title('DICE Coefficient over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('DICE')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()

    if aug_type == "original":
        plt.subplot(1, 2, 2)
        plt.plot(epochs_list, train_cell_percs, label = "Training % Cover")
        plt.plot(epochs_list, test_cell_percs, label = "Validation % Cover")
        plt.xticks(ticks=list(range(1, epochs + 1, 1)))  
        plt.title('% HSPCS Cells in Predicted CHT')
        plt.xlabel('Epochs')
        plt.ylabel('DICE')
        plt.grid()
        plt.legend()

        plt.tight_layout()
        plt.show()

def random_images_inference(image_tensors, mask_tensors, image_paths, model_pth, device):
    model = UNet(in_channels=3, num_classes=1).to(device)
    model.load_state_dict(torch.load(model_pth, map_location=torch.device(device)))

    transform = transforms.Compose([
        transforms.Resize((512, 512))
    ])

    # Iterate for the images, masks and paths
    for image_pth, mask_pth, image_paths in zip(image_tensors, mask_tensors, image_paths):
        # Load the image
        img = transform(image_pth)
        
        # Predict the image with the model
        pred_mask = model(img.unsqueeze(0))
        pred_mask = pred_mask.squeeze(0).permute(1,2,0)
        
        # Load the mask to compare
        mask = transform(mask_pth).permute(1, 2, 0).to(device)
        
        print(f"Image: {os.path.basename(image_paths)}, DICE coefficient: {round(float(dice_coefficient(pred_mask, mask)),5)}")
        
        # Show the images
        img = img.cpu().detach().permute(1, 2, 0)
        pred_mask = pred_mask.cpu().detach()
        pred_mask[pred_mask < 0] = 0
        pred_mask[pred_mask > 0] = 1
        
        plt.figure(figsize=(15, 16))
        plt.subplot(131), plt.imshow(img), plt.title("original")
        plt.subplot(132), plt.imshow(pred_mask, cmap="gray"), plt.title("predicted")
        plt.subplot(133), plt.imshow(mask, cmap="gray"), plt.title("mask")
        plt.show()
## TRAIN UNET FUNCTION END --------------------------------------------

##--------------------RUNNING UNET ON EACH DATASET SETUP---------------
# train_unet(root_dir = root_dir, aug_type = "normalize_rotation")
## train_unet(root_dir = root_dir, aug_type = "just_rotation")
train_unet(root_dir = root_dir, aug_type = "original")


# import torch
# import matplotlib.pyplot as plt
# import numpy as np
# from torchvision import transforms

# def visualize_model_predictions(test_loader, model_pth, device="cpu", num_samples=5):
#     """
#     Visualize model predictions on test data.

#     Args:
#         test_loader (DataLoader): DataLoader for the test dataset.
#         model_pth (str): Path to the trained model checkpoint.
#         device (str): Device to run inference on ("cpu" or "cuda").
#         num_samples (int): Number of samples to visualize.
#     """
#     # Load the model
#     model = uf.UNet(in_channels=3, num_classes=1).to(device)  # Ensure UNet is imported
#     model.load_state_dict(torch.load(model_pth, map_location=device))
#     model.eval()  # Set to evaluation mode

#     count = 0  # Initialize count to track the number of samples

#     # Iterate over test_loader batches
#     for img_batch, mask_batch in test_loader:
#         batch_size = img_batch.size(0)  # Number of images in batch
#         img_batch = img_batch.to(device)
#         mask_batch = mask_batch.to(device)

#         # Predict mask without gradients
#         with torch.no_grad():
#             pred_mask_batch = model(img_batch)  # Forward pass
#             pred_mask_batch = torch.sigmoid(pred_mask_batch)  # Apply sigmoid activation
#             pred_mask_batch = (pred_mask_batch > 0.5).float()  # Binarize predictions

#         # Plot original image and mask overlay in the SAME figure
#         for j in range(batch_size):
#             if count >= num_samples:
#                 return  # Stop when num_samples images have been visualized
            
#             count += 1  # Increment count

#             # Convert tensors to numpy arrays
#             image = img_batch[j].cpu().permute(1, 2, 0).numpy()  # Original Image
#             pred_mask_np = pred_mask_batch[j].cpu().squeeze().numpy()  # Predicted Mask
#             gt_mask_np = mask_batch[j].cpu().squeeze().numpy()  # Ground Truth Mask

#             # Create an RGB overlay mask
#             overlay = np.zeros((pred_mask_np.shape[0], pred_mask_np.shape[1], 3), dtype=np.uint8)

#             # Define colors
#             color_pred = [0, 0, 255]      # Blue for prediction only
#             color_gt = [0, 255, 0]        # Green for ground truth only
#             color_overlap = [255, 255, 0] # Yellow for overlap (both masks)

#             # Apply colors based on mask values
#             overlay[(pred_mask_np == 1) & (gt_mask_np == 1)] = color_overlap  # Overlap → Yellow
#             overlay[(pred_mask_np == 1) & (gt_mask_np == 0)] = color_pred     # Prediction only → Red
#             overlay[(pred_mask_np == 0) & (gt_mask_np == 1)] = color_gt       # Ground truth only → Green

#             # PLOT BOTH IMAGES IN ONE FIGURE (SUPER TIGHT)
#             fig, axes = plt.subplots(1, 2, figsize=(4, 2))  # Reduce width for tight layout
            
#             # Original Image (Left)
#             axes[0].imshow(image)
#             axes[0].set_title("Original Image")
#             axes[0].axis("off")

#             # Mask Overlay (Right)
#             axes[1].imshow(image)  # Show original image underneath
#             axes[1].imshow(overlay, alpha=0.5)  # Overlay the masks with transparency
#             axes[1].set_title("Mask Overlap")
#             axes[1].axis("off")

#             # Reduce spacing for a tight layout
#             plt.subplots_adjust(wspace=0.01, hspace=0.01)  # Reduce space between subplots
#             plt.tight_layout(pad=0)  # Remove extra padding
#             plt.show()

# # Example usage
# visualize_model_predictions(test_loader, model_path, device="cpu", num_samples=5)
