## Purpose: loading a DataSet and creating transformations for training data
import torch
import torchvision.transforms.functional as TF
import torchvision.transforms as T
from torchvision.io import decode_image, ImageReadMode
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
from typing import Optional, Union, Literal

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

    if is_torch:
        return torch.from_numpy(out).to(device=device, dtype=torch.float32)
    else:
        return out.astype(np.float32, copy=False)

## to get rgb conversion before augmentations      
def rgb_to_one_channel(x: torch.Tensor, rgb_to_grey: str) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected CxHxW, got {tuple(x.shape)}")

    if x.shape[0] == 4:
        x = x[:3, ...] ## drop presumed alpha if there
        
    if x.shape[0] == 1:
        return x  # already 1-channel
    if x.shape[0] != 3:
        max_t = x[0].max().item()  
        print(f"Not 3 channels (C={x.shape[0]}). Returning 1st chan: max={max_t:.4f}")
        return x[:1]

    if rgb_to_grey == "stdgreyconv":
        r, g, b = x[0], x[1], x[2]
        y = 0.2989*r + 0.5870*g + 0.1140*b
        return y.unsqueeze(0)

    if rgb_to_grey == "pick_red":
        return x[0:1]
    if rgb_to_grey == "pick_green":
        return x[1:2]
    if rgb_to_grey == "pick_blue":
        return x[2:3]

    if rgb_to_grey == "auto": ## from CHAT-GPT
        v = x.flatten(1).var(dim=1)
        k = int(torch.argmax(v))
        return x[k:k+1]
      
    raise ValueError(f"Unknown rgb_to_grey for 1ch conversion: {rgb_to_grey}")

  ## in-loop way of converting to correct channel -> dtype -> normalization (if applicable)

def path_to_np_rgbconv(
    path: str,
    rgb_to_grey: str = "stdgreyconv",
    aug_type: str = "original",
) -> np.ndarray:

    img_tensor = decode_image(str(path), mode=ImageReadMode.RGB) # CHW, uint8
    img_tensor = TF.convert_image_dtype(img_tensor, torch.float32) # CHW, float32 in [0,1]

    if rgb_to_grey not in ("none", "rgb"):
        img_tensor = rgb_to_one_channel(img_tensor, rgb_to_grey) # likely 1HW

    if "normalize" in aug_type:
        img_tensor = normalize9999(img_tensor, channel_axis=0) # CHW in/out

    img_np = img_tensor.detach().cpu().numpy()
    if img_np.ndim == 3 and img_np.shape[0] == 1:
        img_np = img_np.squeeze(0) # drop channel only

    return img_np

def resolve_nd2_rgb_to_grey(
    nd2_chan: Optional[Literal["R", "G", "B", "GREY"]],
    current_rgb_to_grey: str,
) -> str:
    """
    Map an ND2 channel-mode to your aug_type/rgb_to_grey flag.
    If nd2_chan is None, returns  rgb_to_grey unchanged.
    """
    if nd2_chan is None:
        return current_rgb_to_grey
      
    mapping = {
        "R": "pick_red",
        "G": "pick_green",
        "B": "pick_blue",
        "GREY": "stdgreyconv",
    }
    try:
        return mapping[nd2_chan]
    except KeyError:
        raise ValueError(f"nd2_chan must be one of {list(mapping)}, got {nd2_chan!r}")

   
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
                nd2_chan: Optional[Literal["R", "G", "B", "GREY"]] = None,
                nd2_rgb_index: Optional[str] = "GR",
                rgb_to_grey: str = "rgb"):
      
        self.image_dir = image_dir
        self.nd2_chan = nd2_chan
        self.nd2_rgb_index = nd2_rgb_index
        self.rgb_to_grey = rgb_to_grey
        self.aug_type = aug_type ## adding in augmentation type 
        self.adj_rgb_to_grey = resolve_nd2_rgb_to_grey(self.nd2_chan, self.rgb_to_grey)
        
        if self.nd2_chan is not None and self.nd2_rgb_index is not None: ## load in nd2 if needed 
            nd2 = utils._require_nd2() ## fail fast if needed
            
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
            if self.nd2_chan is not None and self.nd2_rgb_index is not None and path_str.lower().endswith(".nd2"):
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
          ## either input np.ndarray, tensor, or PIL.Image
        if torch.is_tensor(image):
            if image.ndim == 3:
                _, height, width = image.shape # assume CxHxW
            elif image.ndim == 2:
                height, width = image.shape
            else:
                raise ValueError(f"Expected torch tensor 2D/3D, got shape {tuple(image.shape)}")
    
        elif isinstance(image, Image.Image):
            width, height = image.size
    
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                height, width = arr.shape
            elif arr.ndim == 3:
                height, width = arr.shape[:2]  # HWC
            else:
                raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    
        # --- compute padding ---
        add_height = self.limiting_dim_16 - height
        add_width  = self.limiting_dim_16 - width
    
        top  = add_height // 2
        left = add_width  // 2
        bottom = add_height - top if add_height > 0 else 0
        right  = add_width  - left if add_width  > 0 else 0
    
        return (left, top, right, bottom)

    def segmentation_transform(self, img_tens):
        """
        creates uniform shape and size for these images 
        args:
            image_patch (np.ndarray): input data array (image) keyence::480x640 pixels
        returns:
            set of float 32 tensors: input patch (each keyence::640x640 pixels)
        """
        ## running function to find correct padding -- see above
        if img_tens.ndim == 3:
            _, height, width = img_tens.shape # assume CxHxW
        elif img_tens.ndim == 2:
            height, width = img_tens.shape
        else:
            raise ValueError(f"Expected torch tensor 2D/3D, got shape {tuple(img_tens.shape)}")
          
        wh_og_dim = (width, height)
        padding   = self.correcting_dimensions(img_tens)
        
        ## adds even # of pixels on each test image + mask
        ## saving padding later to use compute_cell_percentage function
        ## image patch channel conversion
        if self.adj_rgb_to_grey not in ("none", "rgb"):
            img_tens = rgb_to_one_channel(img_tens, self.adj_rgb_to_grey)
      
        img_tensor = TF.pad(img_tens, padding=padding, fill=0)  # [L, T, R, B]

        if self.limiting_dim_16 >= 1056:
            #  compute the new height/width
            target = min(1056, math.ceil(self.limiting_dim_16 / 32) * 16)
            # defining  resize transforms:
            resize_img  = T.Resize((target, target), interpolation=InterpolationMode.BILINEAR)
            # image_tensor is already a Tensor (C,H,W) in [0..1]:
            img_tensor = resize_img(img_tensor)
            
        if "normalize" in self.aug_type:
            img_tensor = normalize9999(img_tensor, channel_axis=0) # CHW tensor in, CHW tensor out
        
        return img_tensor, padding, wh_og_dim

    def _collect_image_paths(self):
        nd2_chan  = self.nd2_chan
        files = os.listdir(self.image_dir)
        base_to_ext = {}

        ## sorting for .nd2 files
        if self.nd2_chan is not None and self.nd2_rgb_index is not None:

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

        if self.nd2_rgb_index is not None and path.lower().endswith(".nd2"):
            ## comes out as float32
            img_arr = utils.one_channel_mip_nd2(file=path,
                                                nd2_rgb_index=self.nd2_rgb_index, #GR means: nd2 channel0->G, channel1->R
                                                out_mode="float01")
            img_tensor = TF.to_tensor(img_arr)                                    
                                                
        else:    
            img_tensor = decode_image(path, mode=ImageReadMode.RGB)
            img_tensor = TF.convert_image_dtype(img_tensor, torch.float32)

        img, padding, wh_og_dim = self.segmentation_transform(img_tensor)
        padding   = torch.tensor(padding,   dtype=torch.int64)  # shape (4,)
        wh_og_dim = torch.tensor(wh_og_dim, dtype=torch.int64)  # shape (2,)
        return img, path, padding, wh_og_dim
      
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
                mask_type:str="tail", 
                rgb_to_grey:str="rgb",
                train_aug_multiply=5,
                nd2_chan: Optional[Literal["R", "G", "B", "GREY"]] = None,
                nd2_rgb_index: Optional[str] = "GB",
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
        self.nd2_rgb_index = nd2_rgb_index
        self.rgb_to_grey = rgb_to_grey
        self.adj_rgb_to_grey = resolve_nd2_rgb_to_grey(self.nd2_chan, self.rgb_to_grey)
        
        if self.nd2_chan is not None and self.nd2_rgb_index is not None: ## load in nd2 if needed 
            nd2 = utils._require_nd2() ## fail fast if needed

        # proccess directory to find input and mask file pairs
        self.file_pairs = self._find_file_pairs()

        self.max_height = 0
        self.max_width = 0
        for img_path, _ in self.file_pairs:
            img_path = str(img_path)
            if self.nd2_chan is not None and self.nd2_rgb_index is not None and img_path.lower().endswith(".nd2"):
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
    
        if self.nd2_chan is not None and self.nd2_rgb_index is not None and nd2_files:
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
          ## either input np.ndarray, tensor, or PIL.Image
        if torch.is_tensor(image):
            if image.ndim == 3:
                _, height, width = image.shape # assume CxHxW
            elif image.ndim == 2:
                height, width = image.shape
            else:
                raise ValueError(f"Expected torch tensor 2D/3D, got shape {tuple(image.shape)}")
        elif isinstance(image, Image.Image):
            width, height = image.size
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                height, width = arr.shape
            elif arr.ndim == 3:
                height, width = arr.shape[:2]  # HWC
            else:
                raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    
        # --- compute padding ---
        add_height = self.limiting_dim_16 - height
        add_width  = self.limiting_dim_16 - width
    
        if type_data == "train":
            top  = int(random.uniform(0.25, 0.75) * add_height) if add_height > 0 else 0
            left = int(random.uniform(0.25, 0.75) * add_width)  if add_width  > 0 else 0
        elif type_data == "test":
            top  = add_height // 2
            left = add_width  // 2
        else:
            raise ValueError("type_data must be 'train' or 'test'")
    
        bottom = add_height - top if add_height > 0 else 0
        right  = add_width  - left if add_width  > 0 else 0
    
        return (left, top, right, bottom)

    def my_train_segmentation_transforms(self, aug_type, image_patch, mask_patch, cht_binary, wgt_map):
        """
        Applies specific transformations to paired images/masks during training.
        """
        padding = self.correcting_dimensions(image_patch, type_data="train")

        if image_patch.ndim == 3:
            _, H,W = image_patch.shape # assume CxHxW
        elif image_patch.ndim == 2:
            H,W = image_patch.shape
        else:
            raise ValueError(f"Expected torch tensor 2D/3D, got shape {tuple(image.shape)}")
    
        wh_og_dim = (W, H)
    
        ## image patch channel conversion
        if self.adj_rgb_to_grey not in ("none", "rgb"):
            image_patch = rgb_to_one_channel(image_patch, self.adj_rgb_to_grey)

        ## needs to be CxHxW
        if mask_patch.ndim == 2:
            mask_patch = mask_patch.unsqueeze(0)
        if wgt_map.ndim == 2:
            wgt_map = wgt_map.unsqueeze(0)
    
        # ensure cht_binary is tensor and has channel dim
        if not torch.is_tensor(cht_binary):
            cht_binary = torch.as_tensor(cht_binary)
        if cht_binary.ndim == 2:
            cht_binary = cht_binary.unsqueeze(0)
    
        # ---- pad ----
        image_patch = TF.pad(image_patch, padding=padding, fill=0)
        mask_patch  = TF.pad(mask_patch,  padding=padding, fill=0)
        cht_binary  = TF.pad(cht_binary,  padding=padding, fill=0)
        wgt_patch   = TF.pad(wgt_map,   padding=padding, fill=1)
    
        # ---- optional resize down ----
        if self.limiting_dim_16 > 1024:
            target = min(1024, math.ceil(self.limiting_dim_16 / 32) * 16)
            resize_img  = T.Resize((target, target), interpolation=InterpolationMode.BILINEAR)
            resize_mask = T.Resize((target, target), interpolation=InterpolationMode.NEAREST)
    
            image_patch = resize_img(image_patch)
            mask_patch  = resize_mask(mask_patch)
            cht_binary  = resize_mask(cht_binary)
            wgt_patch   = resize_mask(wgt_patch)
    
        # ---- augmentation flags ----
        do_norm   = "normalize" in aug_type
        do_v_flip = "original" in aug_type
        do_h_flip = ("hspcs" in aug_type) or ("original" in aug_type)
        do_rot30  = "rotation" in aug_type
        is_fliprot= (aug_type == "flip_rotate")
    
        did_geom = False
    
        # ---- special mode: flip_rotate (handled exclusively to avoid double-applying) ----
        if is_fliprot:
            # flips
            if random.random() > 0.50:
                image_patch = TF.hflip(image_patch)
                mask_patch  = TF.hflip(mask_patch)
                wgt_patch   = TF.hflip(wgt_patch)
                cht_binary  = TF.hflip(cht_binary)
                did_geom = True
    
            if random.random() > 0.50:
                image_patch = TF.vflip(image_patch)
                mask_patch  = TF.vflip(mask_patch)
                wgt_patch   = TF.vflip(wgt_patch)
                cht_binary  = TF.vflip(cht_binary)
                did_geom = True
    
            # rotation
            rot_angle  = random.randint(-45, 45)
            image_patch = TF.rotate(image_patch, rot_angle, interpolation=InterpolationMode.BILINEAR)
            mask_patch  = TF.rotate(mask_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
            wgt_patch   = TF.rotate(wgt_patch,  rot_angle, interpolation=InterpolationMode.NEAREST)
            cht_binary  = TF.rotate(cht_binary, rot_angle, interpolation=InterpolationMode.NEAREST)
            did_geom = True
    
            # blur
            if random.random() > 0.5:
                image_patch = GaussianBlur(kernel_size=3, sigma=(0.3, 1.5))(image_patch)
    
        else:
            # ---- rotation (±30) ----
            if do_rot30:
                rot_angle  = random.randint(-30, 30)
                image_patch = TF.rotate(image_patch, rot_angle, interpolation=InterpolationMode.BILINEAR)
                mask_patch  = TF.rotate(mask_patch, rot_angle, interpolation=InterpolationMode.NEAREST)
                wgt_patch   = TF.rotate(wgt_patch,  rot_angle, interpolation=InterpolationMode.NEAREST)
                cht_binary  = TF.rotate(cht_binary, rot_angle, interpolation=InterpolationMode.NEAREST)
                did_geom = True
    
            # ---- flips ----
            if do_h_flip:
                if random.random() > 0.50:
                    image_patch = TF.hflip(image_patch)
                    mask_patch  = TF.hflip(mask_patch)
                    wgt_patch   = TF.hflip(wgt_patch)
                    cht_binary  = TF.hflip(cht_binary)
                    did_geom = True
    
            if do_v_flip:
                if random.random() > 0.50:
                    image_patch = TF.vflip(image_patch)
                    mask_patch  = TF.vflip(mask_patch)
                    wgt_patch   = TF.vflip(wgt_patch)
                    cht_binary  = TF.vflip(cht_binary)
                    did_geom = True
    
        if random.random() < 0.8:
            image_patch = TF.adjust_brightness(image_patch, random.uniform(0.8, 1.2))
        if random.random() < 0.8:
            image_patch = TF.adjust_contrast(image_patch, random.uniform(0.8, 1.2))
        if image_patch.shape[0] == 3 and random.random() < 0.3:
            image_patch = TF.adjust_saturation(image_patch, random.uniform(0.95, 1.05))
        
        ## normalize
        if do_norm:
            image_patch = normalize9999(image_patch, channel_axis=0)
        
        if not any([do_norm, do_h_flip, do_v_flip, do_rot30, is_fliprot]):
            print("No rotations of horizontal / vertical flips or normalization: only brightness/contrast/sat variation on training images")    
        
        return image_patch, mask_patch, padding, wh_og_dim, cht_binary, wgt_patch
        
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
        padding = self.correcting_dimensions(image_patch, type_data="train")

        ## running function to find correct padding -- see above
        if image_patch.ndim == 3:
            _, H,W = image_patch.shape # assume CxHxW
        elif image_patch.ndim == 2:
            H,W = image_patch.shape
        else:
            raise ValueError(f"Expected torch tensor 2D/3D, got shape {tuple(image.shape)}")
    
        wh_og_dim = (W, H)
    
        ## image patch channel conversion
        if self.adj_rgb_to_grey not in ("none", "rgb"):
            image_patch = rgb_to_one_channel(image_patch, self.adj_rgb_to_grey)
        
        ## needs to be CxHxW
        if mask_patch.ndim == 2:
            mask_patch = mask_patch.unsqueeze(0)
        if wgt_map.ndim == 2:
            wgt_map = wgt_map.unsqueeze(0)
    
        # ensure cht_binary is tensor and has channel dim
        if not torch.is_tensor(cht_binary):
            cht_binary = torch.as_tensor(cht_binary)
        if cht_binary.ndim == 2:
            cht_binary = cht_binary.unsqueeze(0)

        ## adds even # of pixels  on each test image + mask
        ## saving padding later to use compute_cell_percentage function
        image_patch = TF.pad(image_patch, padding=padding, fill=0)  # [left, top, right, bottom]
        mask_patch = TF.pad(mask_patch, padding=padding, fill=0)  # masks are greyscale 
        cht_binary = TF.pad(cht_binary, padding=padding, fill=0)
        wgt_patch  = TF.pad(wgt_map, padding=padding, fill=1)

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

        if aug_type in ("normalize_rotation", "normalize_original"):
            image_patch = normalize9999(image_patch, channel_axis=0)  # CHW tensor in, CHW tensor out
            
        return image_patch, mask_patch, padding, wh_og_dim, cht_binary, wgt_patch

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
        
        if self.nd2_chan is not None and self.nd2_rgb_index is not None and img_path.lower().endswith(".nd2"):
            ref_ext = ".nd2"
            img_arr = utils.one_channel_mip_nd2(file=path,
                                                nd2_rgb_index=self.nd2_rgb_index, #GR means: nd2 channel0->G, channel1->R
                                                out_mode="float01")
            img_tensor = TF.to_tensor(img_arr)                                    
            ## ensure that it is CHW
            if img_t.ndim == 2:
                img_t = img_t.unsqueeze(0) # 1xHxW
          
            if img_t.ndim == 3 and img_t.shape[-1] in (1, 3):
                img_t = img_t.permute(2, 0, 1)  # HWC -> CHW
            elif img_t.ndim != 3:
                raise ValueError(f"Unexpected ND2 image shape: {tuple(img_t.shape)}")
        else:    
            ref_ext = ".png"
            img_t = decode_image(img_path, mode=ImageReadMode.RGB)
            img_t = TF.convert_image_dtype(img_t, torch.float32)
        
        if mask_type == "tail":
            mask = decode_image(mask_path, mode=ImageReadMode.GRAY)
            mask = (mask > 0).long()
            cht_binary = torch.zeros_like(mask, dtype=torch.int8)
        elif mask_type == "hspc":
            mask_np = np.load(mask_path, allow_pickle=True).astype(np.int32)
            mask = torch.from_numpy(mask_np)
            cht_tensor = decode_image(img_path.replace(".png", "_mask.png"), mode=ImageReadMode.GRAY) 
            cht_binary = (cht_tensor > 0).to(torch.float32)
        else:
            raise NameError(f'mask_files variable must either be "tail" or "hspc" but is {mask_type}')
        
        wgt_npy_path = str(img_path).replace(ref_ext, "_weight.npy")
        if os.path.exists(wgt_npy_path):
            wgt_np = np.load(wgt_npy_path, allow_pickle=True).astype(np.float32)
            wgt_t = torch.from_numpy(wgt_np).to(torch.float32)  # HxW (or 1xHxW depending on file)
        else:
            if mask_type == "tail":
                wgt_t = torch.ones((mask.shape[-2], mask.shape[-1]), dtype=torch.float32)
            else:  # hspc mask is HxW
                wgt_t = torch.ones_like(mask, dtype=torch.float32)

        # Apply transformations
        if self.dataset_type == "train":
            image, mask, padding_values, wh_og_dim, cht_binary, wgt_patch = self.my_train_segmentation_transforms(self.aug_type, img_t, mask, cht_binary, wgt_t)
        elif self.dataset_type == "test" or self.dataset_type == "validation":
            image, mask, padding_values, wh_og_dim, cht_binary, wgt_patch = self.my_test_segmentation_transforms(self.aug_type, img_t, mask, cht_binary, wgt_t)
        else:
            raise ValueError(f'self.dataset_type must be "train","test", or "validation": {self.dataset_type}')
        return image, mask, img_path, padding_values, wh_og_dim, cht_binary, wgt_patch

