## Purpose: loading a DataSet and creating transformations for training data
import torch
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import random
import os
import math
import cv2
import matplotlib.pyplot as plt
from torchvision.transforms import InterpolationMode, GaussianBlur
from typing import Optional

from . import a04_utils as utils

def normalize9999(
    X,
    lower=0.01,
    upper=99.99,
    bg_eps=1,          # in DN; for 0–1 images interpreted as bg_eps/255
    channel_axis=-1,   # -1 for HWC, 0 for CHW
):
    """
    Percentile normalization on foreground to [0,1].
    Supports numpy arrays (H,W) or (H,W,C)/(C,H,W) and torch tensors (same shapes).
    Returns the same type and shape as input, float32 for numeric values.
    """
    # np or torch approach
    is_torch = torch.is_tensor(X)
    device = X.device if is_torch else None
    arr = X.detach().cpu().numpy() if is_torch else np.asarray(X)

    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D/3D array, got ndim={arr.ndim}")

    # move largest channels to last if needed
    need_move = (arr.ndim == 3 and channel_axis != -1)
    if need_move:
        arr = np.moveaxis(arr, channel_axis, -1) 

    # Determine scale regime
    xmin = float(np.nanmin(arr))
    xmax = float(np.nanmax(arr))
    is_unit = (xmax <= 1.1) and (xmin >= -0.1)
    bg_thr = float(bg_eps) / 255.0 if is_unit else float(bg_eps)

    # Foreground mask over spatial dims
    if arr.ndim == 2:
        fg_mask = arr > bg_thr                      # (H,W)
    else:  # HWC
        if arr.shape[-1] == 1:
            fg_mask = arr[..., 0] > bg_thr          # (H,W)
        else:
            fg_mask = np.any(arr > bg_thr, axis=-1) # (H,W)

    # Fallback if empty foreground
    if not np.any(fg_mask):
        loose = arr > (xmin + 1e-6)
        if not np.any(loose):
            out = np.zeros_like(arr, dtype=np.float32)
        else:
            fg_mask = loose
            out = np.zeros_like(arr, dtype=np.float32)
    else:
        out = np.zeros_like(arr, dtype=np.float32)

    # Compute percentiles on foreground
    if arr.ndim == 2:
        vals = arr[fg_mask]  # (N,)
        if vals.size:
            if not (0.0 <= lower < upper <= 100.0):
                raise ValueError("0 <= lower < upper <= 100 required")
            lo = np.nanpercentile(vals, lower)   # scalars
            hi = np.nanpercentile(vals, upper)
            denom = hi - lo
            denom_safe = denom if denom > 1e-8 else 1.0
            v = (arr[fg_mask] - lo) / denom_safe
            out[fg_mask] = np.clip(v, 0.0, 1.0)

    else:  # HWC multi-channel
        vals = arr[fg_mask]  # (N, C)
        if vals.size:
            if not (0.0 <= lower < upper <= 100.0):
                raise ValueError("0 <= lower < upper <= 100 required")
            lo = np.nanpercentile(vals, lower, axis=0)  # (C,)
            hi = np.nanpercentile(vals, upper, axis=0)  # (C,)
            denom = hi - lo
            # SAFE for scalar or vector:
            denom_safe = np.where(denom <= 1e-8, 1.0, denom)
            v = (arr[fg_mask] - lo) / denom_safe        # (N, C)
            out[fg_mask] = np.clip(v, 0.0, 1.0)

    # Move channels back if we moved them
    if need_move:
        out = np.moveaxis(out, -1, channel_axis)

    # Return same type/shape
    if is_torch:
        return torch.from_numpy(out).to(device=device, dtype=torch.float32)
    else:
        return out.astype(np.float32, copy=False)

   
def size_filter(path, cutoff_small, cutoff_large, direction):
    """
    bol for if image matches requested cutoff dimensions
    - cutoff_small (int): lower cutoff for small images
    - cutoff_large (int or None): upper cutoff for medium images, or None if only two categories
    - direction (str): "below", "between", or "above"
    """
    
    path_str = str(path)
    
    if path_str.lower().endswith(".nd2"):
        nd2 = utils._require_nd2()
        arr = nd2.imread(path_str)  # (Z, C, Y, X) needed
        md = max(arr.shape[-2:])    # max(width, height)
    else:
        with Image.open(path_str) as im:
            md = max(im.size)       # max(width, height)

    if direction == "below":
        return md <= cutoff_small

    elif direction == "between":
        if cutoff_large is None:
            raise ValueError("'between' is not valid when cutoff_large is None")
        return cutoff_small < md <= cutoff_large

    elif direction == "above":
        if cutoff_large is not None:
            return md > cutoff_large
        else:
            return md > cutoff_small

    else:
        raise ValueError(f"Unknown direction: {direction}")
      
class InferenceDataset(Dataset):
    def __init__(self, 
                image_dir, 
                aug_type, 
                cutoff_small, 
                cutoff_large, 
                direction = "below",
                nd2_chan: Optional[int] = None,
                nd2_chan_color: Optional[str] = None):
      
        self.image_dir = image_dir
        self.nd2_chan = nd2_chan
        self.nd2_chan_color = nd2_chan_color
        
        if nd2_chan is not None: ## load in nd2 if needed 
            nd2 = utils._require_nd2() ## fail fast if needed
            
        self.aug_type = aug_type ## adding in augmentation type 
        
        self.image_paths = self._collect_image_paths()
        
        if cutoff_small is not None:
            self.image_paths = [p for p in self.image_paths if size_filter(p, 
                                                                           cutoff_small = cutoff_small, 
                                                                           cutoff_large = cutoff_large, 
                                                                           direction = direction)]

        # finding max value -- will be used to run through segmentation model!!
        self.max_height = 0
        self.max_width = 0
        for path in self.image_paths:
            path_str = str(path)
            if self.nd2_chan is not None and path_str.lower().endswith(".nd2"):
                nd2 = utils._require_nd2()
                arr = nd2.imread(path_str)   
                h, w = arr.shape[-2:]     
            else:
                with Image.open(path_str) as img:
                    w, h = img.size
            self.max_width  = max(self.max_width,  w)
            self.max_height = max(self.max_height, h)

        # pad up to nearest multiple of 16
        max_dim = max(self.max_height, self.max_width)
        self.limiting_dim_16 = math.ceil(max_dim / 16) * 16
        print(f"Inference images will be padded to: {self.limiting_dim_16}x{self.limiting_dim_16}")
    
    def correcting_dimensions(self, image):
        # either input np.ndarray or PIL.Image
        if isinstance(image, Image.Image):
            width, height = image.size
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                height, width = arr.shape
            elif arr.ndim == 3:
                height, width = arr.shape[:2]
            else:
                raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    
        add_height = self.limiting_dim_16 - height
        add_width  = self.limiting_dim_16 - width
        top    = add_height // 2
        left   = add_width  // 2
        bottom = add_height - top if add_height > 0 else 0
        right  = add_width  - left if add_width  > 0 else 0
        return (left, top, right, bottom)

    def segmentation_transform(self, image_patch):
        """
        creates uniform shape and size for these images 
        args:
            image_patch (np.ndarray): input data array (image) keyence::480x640 pixels
        returns:
            set of float 32 tensors: input patch (each keyence::640x640 pixels)
        """
        ## running function to find correct padding -- see above
        arr = np.asarray(image_patch)
        if arr.ndim == 2:
            height, width = arr.shape
        elif arr.ndim == 3:
            height, width = arr.shape[:2] ## last two dimensions
        else:
            raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
          
        hw_og_dim = (width, height)
        padding   = self.correcting_dimensions(arr)
        
        image_tensor = TF.to_tensor(image_patch)
        ## adds even # of pixels on each test image + mask
        ## saving padding later to use compute_cell_percentage function
        image_tensor = TF.pad(image_tensor, padding=padding, fill=0)  # [L, T, R, B]

        if self.limiting_dim_16 >= 1056:
            #  compute the new height/width
            target = min(1056, math.ceil(self.limiting_dim_16 / 32) * 16)
            # defining  resize transforms:
            resize_img  = T.Resize((target, target), interpolation=InterpolationMode.BILINEAR)
            # image_tensor is already a Tensor (C,H,W) in [0..1]:
            image_tensor = resize_img(image_tensor)
        if self.aug_type in ("normalize_rotation", "normalize_original"):
            image_tensor = normalize9999(image_tensor, channel_axis=0) # CHW tensor in, CHW tensor out
        return image_tensor, padding, hw_og_dim

    def _collect_image_paths(self):
        nd2_chan  = self.nd2_chan
        files = os.listdir(self.image_dir)
        base_to_ext = {}

        ## sorting for .nd2 files
        if nd2_chan is not None:

            image_paths = sorted(
                os.path.join(self.image_dir, fname)
                for fname in os.listdir(self.image_dir)
                if fname.lower().endswith(".nd2")
            )
            return image_paths
        ## sorting for all other file types    
        for fname in files:
            if fname.endswith("_mask.png"):
                continue
            base, ext = os.path.splitext(fname)
            ext = ext.lower()
            if ext not in ['.png', '.tif', '.tiff', '.jpeg']:
                continue
            if base not in base_to_ext or ext == '.png':
                base_to_ext[base] = ext

        image_paths = [
            os.path.join(self.image_dir, base + ext)
            for base, ext in base_to_ext.items()
        ]
        return image_paths
    
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = str(self.image_paths[idx])

        if self.nd2_chan is not None and path.lower().endswith(".nd2"):
            img_arr = utils.one_channel_mip_nd2(file=path, 
                                                channel=self.nd2_chan,
                                                normalize = False,
                                                channel_color = self.nd2_chan_color)
        else:    
            image = Image.open(path)
            img_arr = np.array(image)
            
        img, padding, hw_og_dim = self.segmentation_transform(img_arr)
        padding   = torch.tensor(padding,   dtype=torch.int64)  # shape (4,)
        hw_og_dim = torch.tensor(hw_og_dim, dtype=torch.int64)  # shape (2,)
        return img, path, padding, hw_og_dim
      
class TailDataset(Dataset):
    """ 
    ** OPTIONS FOR AUGMENTATION (aug_type) **
    allows to read the input and target data, 
    combine them to a pair of tensors which then can be passed to specific dataloaders 
    and finally to the train / validate or test the model 
    Args:
        Dataset (object)
        
    """

    def __init__(self, 
                root_path: str,
                aug_type: str,
                dataset_type: str, 
                train_transform = None, 
                mask_type: str ="tail", 
                train_aug_multiply=5,
                nd2_chan: Optional[int] = None,
                nd2_chan_color: Optional[str] = None,
                ):
        """
        NEEDED: Constructor for dataset class for semantic segmentation.
        https://pytorch.org/tutorials/beginner/basics/data_tutorial.html
        
        Args:
            root_path (str): Path to the root directory containing train and test subdirectories.
            aug_type (str): Type of augmentations: 3 options:
                original(default): 50% chance of vertical and horizontal flip, no normalization
                just_rotation: random -30 - 30 degree rotation of training data, no normalization
                normalize_rotation: random -30 - 30 degree rotation of training data, normalization 
                                    of local min + max of training and test image flouresence 

            dataset_type (str): Type of dataset, either "train" or "test".
            train_transform (bool, optional): Applies the defined data transformations used in training
            mask_type(str) : either "tail" or "hspc" -- different ground truths depending on model
            train_aug_multiply (int): the number of augmented samples per train image 
        """ 
        super(TailDataset, self).__init__()
        
        self.root_path = root_path
        self.dataset_type = dataset_type  # "train" or "test"
        self.aug_type = aug_type ## adding in augmentation type 
        self.train_transform = train_transform
        self.mask_type = mask_type
        self.train_aug_multiply = train_aug_multiply
        self.nd2_chan = nd2_chan
        self.nd2_chan_color = nd2_chan_color
        
        if self.nd2_chan is not None: ## load in nd2 if needed 
            nd2 = utils._require_nd2() ## fail fast if needed

        # proccess directory to find input and mask file pairs
        self.file_pairs = self._find_file_pairs()

        self.max_height = 0
        self.max_width = 0
        for img_path, _ in self.file_pairs:
            img_path = str(img_path)
            if self.nd2_chan is not None and img_path.lower().endswith(".nd2"):
                nd2 = utils._require_nd2()
                arr = nd2.imread(img_path)   
                h, w = arr.shape[-2:]     
            else:
                with Image.open(img_path) as img:
                    w, h = img.size
              
            self.max_width  = max(self.max_width,  w)
            self.max_height = max(self.max_height, h)

        # get the limiting square dimension rounded up to nearest multiple of 16
        max_dim = max(self.max_height, self.max_width)
        self.limiting_dim_16 = math.ceil(max_dim / 16) * 16
        print(f"All images will be padded/cropped to: {self.limiting_dim_16}x{self.limiting_dim_16}")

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
        Assumes files live in `root_path/dataset_type`.
    
        Returns:
            list of tuples: (input_path, mask_path)
        """
        nd2_chan  = self.nd2_chan          # should be None if not using ND2
        full_dir  = os.path.join(self.root_path, self.dataset_type)
        mask_type = self.mask_type
    
        if not os.path.exists(full_dir):
            raise ValueError(f"Images directory does not exist: {full_dir}")
    
        all_files = os.listdir(full_dir)
    
        # find ND2s (if any)
        nd2_files = sorted(
            f for f in all_files
            if f.lower().endswith(".nd2")
        )
    
        if nd2_chan is not None and nd2_files:
            input_files = nd2_files
        else:
            input_files = sorted(
                f for f in all_files
                if f.lower().endswith(".png")
                and not f.lower().endswith(("_mask.png", "_full.png", "_cellseg.png"))
            )
    
        if mask_type == "tail":
            mask_files = {
                f for f in all_files
                if f.lower().endswith("_mask.png")
            }
        elif mask_type == "hspc":
            mask_files = {
                f for f in all_files
                if f.lower().endswith("_seg.npy")
            }
        else:
            raise NameError(
                f'mask_type must be "tail" or "hspc", got {mask_type!r}'
            )
    
        file_pairs = []
        for input_file in input_files:
            base, ext = os.path.splitext(input_file)
            if mask_type == "tail":
                mask_file = f"{base}_mask.png"
            else:  # mask_type == "hspc"
                mask_file = f"{base}_seg.npy"
    
            if mask_file in mask_files:
                file_pairs.append(
                    (os.path.join(full_dir, input_file),
                     os.path.join(full_dir, mask_file))
                )
    
        if not file_pairs:
            raise ValueError(
                f"No matching input and mask files found in {full_dir}. "
                f"Found {len(input_files)} input candidates and {len(mask_files)} masks."
            )
    
        return file_pairs

    def __len__(self):
        """ Returns the adjusted dataset length for training. """
        return self.dataset_size


    def correcting_dimensions(self, image, type_data):
      # either input np.ndarray or PIL.Image
      if isinstance(image, Image.Image):
          width, height = image.size
      else:
          arr = np.asarray(image)
          if arr.ndim == 2:
            height, width = arr.shape
          elif arr.ndim == 3:
            height, width = arr.shape[:2]
          else:
            raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
  
      add_height = self.limiting_dim_16 - height
      add_width  = self.limiting_dim_16 - width
  
      if type_data == "train":
          top = int(random.uniform(0.25, 0.75) * add_height) if add_height > 0 else 0
          left = int(random.uniform(0.25, 0.75) * add_width) if add_width > 0 else 0
      elif type_data == "test":
          top = add_height // 2
          left = add_width // 2
      else:
          raise ValueError("type_data must be 'train' or 'test'")
  
      bottom = add_height - top if add_height > 0 else 0
      right = add_width - left if add_width > 0 else 0
  
      return (left, top, right, bottom)
    
    
    def my_train_segmentation_transforms(self, aug_type, image_patch, mask_patch, cht_binary, wgt_map): 
        """
        Applies specific transformations to paired images/masks during training.
        """
 
        ## running function to find correct padding -- see above
        padding = self.correcting_dimensions(image_patch, type_data = "train")
        
        ## finding (HeightxWidth for previous )
        H, W = image_patch.shape[:2]
        hw_og_dim = (H, W)
        
        ## converting to tensor
        image_patch = TF.to_tensor(image_patch).float()
        mask_patch = TF.to_tensor(mask_patch)
        wgt_patch = torch.tensor(wgt_map, dtype=torch.float32)
        
        if wgt_patch.ndim == 2:
            wgt_patch = wgt_patch.unsqueeze(0)

        ## adds necessary # of pixels -- # [left, top, right, bottom]
        image_patch = TF.pad(image_patch, padding=padding, fill=0)  
        mask_patch = TF.pad(mask_patch, padding=padding, fill=0)
        cht_binary = TF.pad(cht_binary, padding=padding, fill=0)
        wgt_patch = TF.pad(wgt_patch, padding=padding, fill=1)

        if self.limiting_dim_16 > 1024:
            # 1) compute the new height/width
            target = min(1024, math.ceil(self.limiting_dim_16 / 32) * 16)
            
            # at top‐level, define your resize transforms:
            resize_img  = T.Resize((target, target), interpolation=InterpolationMode.BILINEAR)
            resize_mask = T.Resize((target, target), interpolation=InterpolationMode.NEAREST)

            # if image_patch is already a Tensor (C,H,W) in [0..1]:
            image_patch = resize_img(image_patch)
            mask_patch  = resize_mask(mask_patch)
            cht_binary = resize_mask(cht_binary)
            wgt_patch = resize_mask(wgt_patch)
            # print("  image:", image_patch.shape, 
            #       "  mask:", mask_patch.shape)
        

        if aug_type == "just_rotation":
                    ## adding in random rotations
            rot_angle = random.randint(-30, 30)
            image_patch = TF.rotate(image_patch, rot_angle)
            mask_patch = TF.rotate(mask_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            wgt_patch = TF.rotate(wgt_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            if torch.any(cht_binary > 0):
                cht_binary = TF.rotate(cht_binary, rot_angle, interpolation=InterpolationMode.NEAREST)
        elif aug_type == "normalize_rotation":
                    ## adding in random rotations
            rot_angle = random.randint(-30, 30)
            image_patch = TF.rotate(image_patch, rot_angle)
            mask_patch = TF.rotate(mask_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            wgt_patch = TF.rotate(wgt_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            if torch.any(cht_binary > 0):
                  cht_binary = TF.rotate(cht_binary, rot_angle, interpolation=InterpolationMode.NEAREST)
            ## apply above rotation function -- taken from cellpose normalize99
            image_patch = normalize9999(image_patch, channel_axis=0)  # CHW tensor in, CHW tensor out
        elif aug_type == "normalize_original":
            # chose 1/2 of time as train data should reflect common data structure where there is a certain orientation
            if random.random() > 0.50:
                image_patch = TF.hflip(image_patch)
                mask_patch = TF.hflip(mask_patch)
                wgt_patch = TF.hflip(wgt_patch)
                if torch.any(cht_binary > 0):
                  cht_binary = TF.hflip(cht_binary)
            if random.random() > 0.50:
                image_patch = TF.vflip(image_patch)
                mask_patch = TF.vflip(mask_patch)
                wgt_patch = TF.vflip(wgt_patch)
                if torch.any(cht_binary > 0):
                    cht_binary = TF.vflip(cht_binary)                
            ## apply above rotation function -- taken from cellpose normalize99
            image_patch = normalize9999(image_patch, channel_axis=0)  # CHW tensor in, CHW tensor out
        elif aug_type == "original":
            # chose 1/2 of time as train data should reflect common data structure where there is a certain orientation
            if random.random() > 0.50:
                image_patch = TF.hflip(image_patch)
                mask_patch = TF.hflip(mask_patch)
                wgt_patch = TF.hflip(wgt_patch)
                if torch.any(cht_binary > 0):
                    cht_binary = TF.hflip(cht_binary)                
            if random.random() > 0.50:
                image_patch = TF.vflip(image_patch)
                mask_patch = TF.vflip(mask_patch)
                wgt_patch = TF.vflip(wgt_patch)
                if torch.any(cht_binary > 0):
                    cht_binary = TF.vflip(cht_binary)
        elif aug_type == "flip_rotate":
            # chose 1/2 of time as train data should reflect common data structure where there is a certain orientation
            if random.random() > 0.50:
                image_patch = TF.hflip(image_patch)
                mask_patch = TF.hflip(mask_patch)
                wgt_patch = TF.hflip(wgt_patch)
                if torch.any(cht_binary > 0):
                    cht_binary = TF.hflip(cht_binary)                
            if random.random() > 0.50:
                image_patch = TF.vflip(image_patch)
                mask_patch = TF.vflip(mask_patch)
                wgt_patch = TF.vflip(wgt_patch)
                if torch.any(cht_binary > 0):
                    cht_binary = TF.vflip(cht_binary)  
            rot_angle = random.randint(-45, 45)
            image_patch = TF.rotate(image_patch, rot_angle)
            mask_patch = TF.rotate(mask_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            wgt_patch = TF.rotate(wgt_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            if torch.any(cht_binary > 0):
                cht_binary = TF.rotate(cht_binary, rot_angle, interpolation=InterpolationMode.NEAREST)
            if random.random() > 0.5:
                image_patch = GaussianBlur(kernel_size=3, sigma=(0.3, 1.5))(image_patch)
        elif aug_type == "original_hspcs":
            # chose 1/2 of time as train data should reflect common data structure where there is a certain orientation
            if random.random() > 0.50:
                image_patch = TF.vflip(image_patch)
                mask_patch = TF.vflip(mask_patch)
                wgt_patch = TF.vflip(wgt_patch)
                if torch.any(cht_binary > 0):
                    cht_binary = TF.vflip(cht_binary)                
        else: 
            print("No rotations of horizontal / vertical flips chosen: only brightness/contrast/sat variation on training images")

        # Random color jitter (applied only to input image)
        image_patch = TF.adjust_brightness(image_patch, brightness_factor=random.uniform(0.8, 1.2))
        image_patch = TF.adjust_contrast(image_patch, contrast_factor=random.uniform(0.8, 1.2))
        image_patch = TF.adjust_saturation(image_patch, saturation_factor=random.uniform(0.8, 1.2))

        ## if i go back in change the automatic cell counting paper used these ranges:
            # brightness (0.65, 1.35),  contrast (0.5, 1.5),  saturation factor: (0,2)

        return image_patch, mask_patch, padding, hw_og_dim, cht_binary, wgt_patch
        

    def my_test_segmentation_transforms(self, aug_type, image_patch, mask_patch, cht_binary, wgt_map):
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

        ## running function to find correct padding -- see above
        padding = self.correcting_dimensions(image_patch, type_data = "test")
        
        ## finding (HeightxWidth for previous )
        H, W = image_patch.shape[:2]
        hw_og_dim = (H, W)

        image_patch = TF.to_tensor(image_patch).float()
        mask_patch = TF.to_tensor(mask_patch)
        wgt_patch = torch.tensor(wgt_map, dtype=torch.float32)
        
        if wgt_patch.ndim == 2:
            wgt_patch = wgt_patch.unsqueeze(0)
            
        ## adds even # of pixels  on each test image + mask
        ## saving padding later to use compute_cell_percentage function
        image_patch = TF.pad(image_patch, padding=padding, fill=0)  # [left, top, right, bottom]
        mask_patch = TF.pad(mask_patch, padding=padding, fill=0)  # masks are greyscale 
        cht_binary = TF.pad(cht_binary, padding=padding, fill=0)
        wgt_patch  = TF.pad(wgt_patch, padding=padding, fill=1)

        if self.limiting_dim_16 >= 1024:
            # 1) compute the new height/width
            target = min(1024, math.ceil(self.limiting_dim_16 / 32) * 16)
            
            # at top‐level, define your resize transforms:
            resize_img  = T.Resize((target, target), interpolation=InterpolationMode.BILINEAR)
            resize_mask = T.Resize((target, target), interpolation=InterpolationMode.NEAREST)
          
            # if image_patch is already a Tensor (C,H,W) in [0..1]:
            image_patch = resize_img(image_patch)
            mask_patch  = resize_mask(mask_patch)
            wgt_patch  = resize_mask(wgt_patch)
            cht_binary  = resize_mask(cht_binary)
            
            # print("  image:", image_patch.shape, 
            #       "  mask:", mask_patch.shape)

        if aug_type in ("normalize_rotation", "normalize_original"):
            image_patch = normalize9999(image_patch, channel_axis=0)  # CHW tensor in, CHW tensor out
        return image_patch, mask_patch, padding, hw_og_dim, cht_binary, wgt_patch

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
        mask_type = self.mask_type ## getting mask_type from class
        
        if self.nd2_chan is not None and img_path.lower().endswith(".nd2"):
            img_arr = utils.one_channel_mip_nd2(file=img_path, 
                                                channel=self.nd2_chan,
                                                normalize = False,
                                                channel_color = self.nd2_chan_color)
            ref_ext = ".nd2"
        else:    
            image = Image.open(img_path)
            img_arr = np.array(image)
            ref_ext = ".png"
        
        if mask_type == "tail":
            mask_pil = Image.open(mask_path).convert("L")
            mask = np.array(mask_pil)
            cht_binary = torch.zeros((1, mask.shape[0], mask.shape[1]), dtype=torch.int8)
        elif mask_type == "hspc":
            mask = np.load(mask_path, allow_pickle=True).astype(np.int32)
            cht_path = img_path.replace(".png", "_mask.png")
            cht_pil = Image.open(cht_path).convert("L")
            cht_np = np.array(cht_pil)
            cht_binary = torch.from_numpy((cht_np > 0).astype(int))
        else:
            raise NameError(f'mask_files variable must either be "tail" or "hspc" but is {mask_type}')
        
        wgt_npy_path = img_path.replace(ref_ext, "_weight.npy")
        if os.path.exists(wgt_npy_path):
            wgt_map = np.load(wgt_npy_path, allow_pickle=True)
        else:
            wgt_map = np.ones_like(mask, dtype=np.float32)

        # Apply transformations
        if self.dataset_type == "train":
            image, mask, padding_values, hw_og_dim, cht_binary, wgt_patch = self.my_train_segmentation_transforms(self.aug_type, img_arr, mask, cht_binary, wgt_map)
        elif self.dataset_type == "test":
            image, mask, padding_values, hw_og_dim, cht_binary, wgt_patch = self.my_test_segmentation_transforms(self.aug_type, img_arr, mask, cht_binary, wgt_map)
        elif self.dataset_type == "validation":
            image, mask, padding_values, hw_og_dim, cht_binary, wgt_patch = self.my_test_segmentation_transforms(self.aug_type, img_arr, mask, cht_binary, wgt_map)
        return image, mask, img_path, padding_values, hw_og_dim, cht_binary, wgt_patch


