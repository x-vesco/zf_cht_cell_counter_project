## Purpose: loading a DataSet and creating transformations for training data
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import random
import os
import math

## normalizing flouresence data to low = 0.01 high = 99.99
def normalize9999(Y, lower=0.01, upper=99.99, downsample=False):
    """
    Normalize the image so that 0.0 corresponds to the 0.01st percentile and 1.0 corresponds to the 99.99th percentile.

    Args:
        Y (ndarray): The input image (for downsample, use [Ly x Lx] or [Lz x Ly x Lx]).
        lower (int, optional): The lower percentile. Defaults to 1.
        upper (int, optional): The upper percentile. Defaults to 99.
        copy (bool, optional): Whether to create a copy of the input image. Defaults to True.
        downsample (bool, optional): Whether to downsample image to compute percentiles. Defaults to False.

    Returns:
        ndarray: The normalized image.
    """
    X = Y
    X = X.astype("float32") if X.dtype!="float64" and X.dtype!="float32" else X
    if downsample and X.size > 224**3:
        nskip = [max(1, X.shape[i] // 224) for i in range(X.ndim)]
        nskip[0] = max(1, X.shape[0] // 50) if X.ndim == 3 else nskip[0]
        slc = tuple([slice(0, X.shape[i], nskip[i]) for i in range(X.ndim)])
        x01 = np.percentile(X[slc], lower)
        x99 = np.percentile(X[slc], upper)
    else:
        x01 = np.percentile(X, lower)
        x99 = np.percentile(X, upper)
    if x99 - x01 > 1e-3:
        X -= x01 
        X /= (x99 - x01)
    else:
        X[:] = 0
    return X 

class TailDataset(Dataset):
    """ 
    ** THREE OPTIONS FOR AUGMENTATION (aug_type) **
    allows to read the input and target data, 
    combine them to a pair of tensors which then can be passed to specific dataloaders 
    and finally to the train / validate or test the model 
    Args:
        Dataset (object)
        
    """

    def __init__(self, root_path, aug_type = "original", dataset_type="train", train_transform=None, train_aug_multiply=5):
        """
        NEEDED: Constructor for dataset class for semantic segmentation.
        https://pytorch.org/tutorials/beginner/basics/data_tutorial.html
        
        Args:
            root_path (str): Path to the root directory containing train and test subdirectories.
            aug_type (str): Type of augmentations: 3 options:
                original(default): .20 chance of vertical and horizontal flip, no normalization
                just_rotation: random -30 - 30 degree rotation of training data, no normalization
                rotation_normalize: random -30 - 30 degree rotation of training data, normalization 
                                    of local min + max of training and test image flouresence 

            dataset_type (str): Type of dataset, either "train" or "test".
            train_transform (bool, optional): Applies the defined data transformations used in training
            train_aug_multiply (int): the number of augmented samples per train image 
        """ 
        super(TailDataset, self).__init__()
        
        self.root_path = root_path
        self.dataset_type = dataset_type  # "train" or "test"
        self.aug_type = aug_type ## adding in augmentation type 
        self.train_transform = train_transform
        self.train_aug_multiply = train_aug_multiply
        
        # proccess directory to find input and mask file pairs
        self.file_pairs = self._find_file_pairs()

        # ensuring that training data is as large as needs to be for many augmentations 
        if self.dataset_type == "train":
            self.dataset_size = len(self.file_pairs) * self.train_aug_multiply
        else:
            self.dataset_size = len(self.file_pairs)  # no augmentation for test set

        # set the directory based on the dataset type
        self.data_path = os.path.join(root_path, dataset_type)

    def _find_file_pairs(self):
        """
        Matches input files with their corresponding mask files based on filename.
        Assumes separate 'images' and 'masks' subdirectories within the root directory.
        Returns:
            list of tuples: Each tuple contains the paths to an input file and its corresponding mask file.
        """
        # define the paths for images and masks
        full_dir = os.path.join(self.root_path, self.dataset_type)

        # ensure both directories exist
        if not os.path.exists(full_dir):
            raise ValueError("Images directory does not exist")

        # list files in each directory
        input_files = {f for f in os.listdir(full_dir) if f.endswith(".png")}
        mask_files = {f for f in os.listdir(full_dir) if f.endswith("_mask.png")}

        file_pairs = []
        for input_file in input_files:
            base_name = input_file[:-4]  # remove ".png"
            mask_file = f"{base_name}_mask.png"
            if mask_file in mask_files:
                file_pairs.append((os.path.join(full_dir, input_file), os.path.join(full_dir, mask_file)))

        if not file_pairs:
            raise ValueError("No matching input and mask files found in the directory.")

        return file_pairs

    def __len__(self):
        """ Returns the adjusted dataset length for training. """
        return self.dataset_size
    
   def correcting_dimensions(image_patch, type_data):
        og_height,og_width = image_path.size
        ## get limiting height
        lim_dim = max(og_height,og_width)
        if lim_dim <= 640:
          add_height = 640-og_height
          add_width = 640-og_width
        else: 
          new_dim = math.ceil((lim_dim // 16)*16) # finding lowest factor of 16 2^4
          add_height = new_dim-og_height
          add_width = new_dim-og_width
        
        random.seed(44303) ## set to AKR area code - 44303
        if add_height != 0:
          if type_data = "train":
            rand_h = random.uniform(0.25,0.75) ## one cushion will represent 25%-75%
            top_cushion = int(rand_h*add_height)
            bottom_cushion = int(add_height - top_cushion) ## bottom cushion needs to get use to remaining
          elif type_data = "test":
            top_cushion = round(add_height/2)) ## bakers rounding
            bottom_cushion = int(add_height-top_cushion) ## bottom cushion needs to get use to remaining pixals
          else:
            print("type_data not defined or not train or test")
        else:
          top_cushion = int(0)
          bottom_cushion = int(0)
        
        random.seed(43210) ## set to OSU area code - 43210
        if add_width != 0:
          rand_w = random.uniform(0.25,0.75) ## one cushion will represent 25%-75%
          if type_data = "train":
            left_cushion = int(rand_w*add_height)
            right_cushion = int(add_width-left_cushion)  ## right cushion needs to get use to remaining pixals
          elif type_data = "test"
            left_cushion = round(add_width/2)) ## bakers rounding
            right_cushion = int(add_width-left_cushion) ## right cushion needs to get use to remaining pixals 
        else:
          left_cushion = int(0)
          right_cushion = int(0)
          
        return([left_cushion, top_cushion, right_cushion, bottom_cushion])

    def my_train_segmentation_transforms(self, aug_type, image_patch, mask_patch): 
        """
        Applies specific transformations to paired images/masks during training.
        """

        image_patch = TF.to_tensor(image_patch)
        mask_patch = TF.to_tensor(mask_patch)
        
        ## running function to find correct padding -- see above
        padding = correcting_dimensions(image_path, type = "train")

        ## adds necessary # of pixals -- # [left, top, right, bottom]
        image_patch = TF.pad(image_patch, padding=padding, fill=0)  
        mask_patch = TF.pad(image_patch, padding=padding, fill=0)  
      
        ##saving the left top bottom right cushion to line up with compute_detected_cell_percentage ((in unet_functions))
        aug_cushions = (padding[0], padding[1], padding[2], padding[3])


        if aug_type == "just_rotation":
                    ## adding in random rotations
            rot_angle = random.randint(-30, 30)
            image_patch = TF.rotate(image_patch, rot_angle)
            mask_patch = TF.rotate(mask_patch, rot_angle)
        elif aug_type == "normalize_rotation":
                    ## adding in random rotations
            rot_angle = random.randint(-30, 30)
            image_patch = TF.rotate(image_patch, rot_angle)
            mask_patch = TF.rotate(mask_patch, rot_angle)
            
            ## apply above rotation function -- taken from cellpose normalize99
            image_patch_np = image_patch.cpu().numpy()
            image_patch_np = normalize9999(image_patch_np)
            image_patch = torch.from_numpy(image_patch_np)
        else:
            # chose 1/5 of time as train data should reflect common data structure where there is a certain orientation
            if random.random() > 0.20:
                image_patch = TF.hflip(image_patch)
                mask_patch = TF.hflip(mask_patch)
            
            if random.random() > 0.20:
                image_patch = TF.vflip(image_patch)
                mask_patch = TF.vflip(mask_patch)
        
        # Random color jitter (applied only to input image)
        image_patch = TF.adjust_brightness(image_patch, brightness_factor=random.uniform(0.8, 1.2))
        image_patch = TF.adjust_contrast(image_patch, contrast_factor=random.uniform(0.8, 1.2))
        image_patch = TF.adjust_saturation(image_patch, saturation_factor=random.uniform(0.8, 1.2))

        ## if i go back in change the automatic cell counting paper used these ranges:
            # brightness (0.65, 1.35),  contrast (0.5, 1.5),  saturation factor: (0,2)

        return image_patch, mask_patch, aug_cushions
        

    def my_test_segmentation_transforms(self, aug_type, image_patch, mask_patch):
        """
        In testing, there is no specific need to transform the data, rotate or flip it. 
        Therefore, this function only creates a tensor object from the np.array input/target data
        and adds in a basic 
        Args:
            image_patch (np.array): input data array (image) 480x640 pixels
            mask_patch (np.array): target data array (image) 480x640 pixels
        Returns:
            set of float 32 tensors: input and target patch (each 640x640 pixels)
        """

        image_patch = TF.to_tensor(image_patch)
        mask_patch = TF.to_tensor(mask_patch)

        ## running function to find correct padding -- see above
        padding = correcting_dimensions(image_path, type = "test")

        ## adds even # of pixels (80 bottom + top for og images) on each test image + mask
        image_patch = TF.pad(image_patch, padding=padding, fill=0)  # [left, top, right, bottom]
        mask_patch = TF.pad(mask_patch, padding=padding, fill=0)  # masks are greyscale 

        ##saving the left top bottom right cushion to line up with compute_detected_cell_percentage ((in unet_functions))
        aug_cushions = (padding[0], padding[1], padding[2], padding[3])

        if aug_type == "normalize_rotation":
            image_patch_np = image_patch.cpu().numpy()
            image_patch_np = normalize9999(image_patch_np)
            image_patch = torch.from_numpy(image_patch_np)
        return image_patch, mask_patch, aug_cushions

    def __getitem__(self, idx):
        """
        Loads and returns a sample from the dataset.
        """
        # For training, map augmented index back to original file index
        if self.dataset_type == "train":
            original_idx = idx % len(self.file_pairs)
        else:
            original_idx = idx  # Test data is not augmented
        
        img_path, mask_path = self.file_pairs[original_idx]

        # Load images
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Apply transformations
        if self.dataset_type == "train":
            image, mask, aug_cushions = self.my_train_segmentation_transforms(self.aug_type, image, mask)
        elif self.dataset_type == "test":
            image, mask, aug_cushions = self.my_test_segmentation_transforms(self.aug_type, image, mask)
        
        type(img_path)
        return image, mask, img_path, aug_cushions


