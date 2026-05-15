import os
import re
import math
import random
from pathlib import Path
from typing import Optional, Literal, Sequence
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode, GaussianBlur
from torchvision.io import decode_image, ImageReadMode

from zf_cht_cell_counter.utils.image_io import (
  _load_seg_mask, 
  load_image_tensor,
  rgb_to_one_channel,
  normalize9999,
  apply_photometric_jitter
)
                                               
from zf_cht_cell_counter.utils.nd2 import _require_nd2, resolve_nd2_rgb_to_grey
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name

_PATCH_SUFFIX_RE = re.compile(r"_p\d+$", flags=re.IGNORECASE)

def _canonical_rootname(path_like: str) -> str:
    """
    Normalize a filename/root/path to a canonical exclusion key.
    Examples:
      root_name -> root_name
      root_name.png -> root_name
      /x/y/root_name_p12.png -> root_name
      root_name_p03_seg.npy -> root_name
    """
    stem = Path(str(path_like)).stem
    for suffix in ("_mask", "_seg", "_weight", "_norm", "_probs", "_inst"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    stem = _PATCH_SUFFIX_RE.sub("", stem)
    return stem

def size_filter(path, cutoff_small, cutoff_large, direction):
    """
    bol for if image matches requested cutoff dimensions
    - cutoff_small (int): lower cutoff for small images
    - cutoff_large (int or None): upper cutoff for medium images, or None if only two categories
    - direction (str): "below", "between", or "above"
    """
    path_str = str(path)
    
    if path_str.lower().endswith(".nd2"):
        nd2 = _require_nd2()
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
                output_mode: str = "png",                
                rgb_to_grey: str = "rgb",
                exclude_rootnames: Optional[Sequence[str]] = None):
      
        self.image_dir = image_dir
        self.nd2_chan = nd2_chan
        self.nd2_rgb_index = nd2_rgb_index
        self.rgb_to_grey = rgb_to_grey
        self.exclude_root_names = {
            _canonical_rootname(n) for n in (exclude_rootnames or []) if n is not None
        }
        self.output_mode = output_mode    
        self.aug_type = aug_type ## adding in augmentation type 
        if self.nd2_chan is not None and self.nd2_rgb_index is not None:
            self.output_mode = "npy"
            if self.rgb_to_grey == "rgb":
                self.rgb_to_grey = "none"
        self.adj_rgb_to_grey = resolve_nd2_rgb_to_grey(nd2_chan = self.nd2_chan, 
                                                       current_rgb_to_grey = self.rgb_to_grey)

        if self.nd2_chan is not None and self.nd2_rgb_index is not None: ## load in nd2 if needed 
            nd2 = _require_nd2() ## fail fast if needed
            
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
                nd2 = _require_nd2()
                arr = nd2.imread(path_str)   
                h, w = arr.shape[-2:]     
            elif path_str.lower().endswith(".npy"):
                arr = np.load(path_str, mmap_mode="r")
                if arr.ndim == 2:
                    h, w = arr.shape
                elif arr.ndim == 3:
                    h, w = arr.shape[:2] if arr.shape[-1] in (1, 3) else arr.shape[-2:]
                else:
                    raise ValueError(f"Unsupported NPY inference image shape for {path_str}: {arr.shape}")                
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
        if self.adj_rgb_to_grey not in ("none", "rgb") and "global" not in self.aug_type:
            img_tens = rgb_to_one_channel(img_tens, self.adj_rgb_to_grey)
      
        img_tensor = TF.pad(img_tens, padding=padding, fill=0)  # [L, T, R, B]

        if self.limiting_dim_16 >= 1024:
            #  compute the new height/width
            target = min(1024, math.ceil(self.limiting_dim_16 / 32) * 16)
            # defining  resize transforms:
            resize_img  = T.Resize((target, target), interpolation=InterpolationMode.BILINEAR)
            # image_tensor is already a Tensor (C,H,W) in [0..1]:
            img_tensor = resize_img(img_tensor)
            
        if "normalize" in self.aug_type:
            img_tensor = normalize9999(img_tensor, channel_axis=0) # CHW tensor in, CHW tensor out
        
        return img_tensor, padding, wh_og_dim

    def _collect_image_paths(self):
        files = os.listdir(self.image_dir)
        base_to_ext = {}

        blocked_npy_suffixes = (
            "_mask.npy",
            "_seg.npy",
            "_weight.npy",
            "_norm.npy",
            "_probs.npy",
            "_inst.npy",
        )        
        if self.output_mode == "png":
            allowed_exts = (".png", ".tif", ".tiff", ".jpeg", ".jpg")
        elif self.output_mode == "npy":
            # Keep inference mixed-dir support aligned with TailDataset behavior.
            allowed_exts = (".npy", ".png", ".tif", ".tiff", ".jpeg", ".jpg")
        else:
            raise ValueError(f"Unsupported output_mode: {self.output_mode}")        
        for fname in files:
            low = fname.lower()          
            if (
                fname.endswith("_mask.png")
                or low.endswith(blocked_npy_suffixes)
                or is_blocked_model_input_name(fname)
            ):
                continue
            if _canonical_rootname(fname) in self.exclude_root_names:
                continue
            base, ext = os.path.splitext(fname)
            ext = ext.lower()
            if ext == ".nd2":
                if self.nd2_chan is None or self.nd2_rgb_index is None:
                    continue
            elif ext not in allowed_exts:
                continue            
            if ext not in ['.png', '.tif', '.tiff', '.jpeg', '.npy']:
                continue
            if base not in base_to_ext or ext == '.png':
                base_to_ext[base] = ext
        image_paths = [
            os.path.join(self.image_dir, base + ext)
            for base, ext in base_to_ext.items()
        ]
        return sorted(image_paths)
      
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
  
      img_path = str(self.image_paths[idx])

      if img_path.lower().endswith(".npy"):
          img_np = np.load(img_path, allow_pickle=False).astype(np.float32)
          if img_np.ndim == 2:
              img_t = torch.from_numpy(img_np).unsqueeze(0)
          elif img_np.ndim == 3:
              if img_np.shape[-1] in (1, 3):
                  img_t = torch.from_numpy(np.transpose(img_np, (2, 0, 1)))
              else:
                  img_t = torch.from_numpy(img_np)
          else:
              raise ValueError(f"Unsupported NPY inference image shape: {img_np.shape}")
          if float(img_t.max().item()) > 1.0:
              img_t = img_t / 255.0
      else:
          img_t, _ = load_image_tensor(path=img_path, nd2_rgb_index=self.nd2_rgb_index, out_mode="float01")
          
      img_base = str(Path(img_path).with_suffix(""))
        
      img, padding, wh_og_dim = self.segmentation_transform(img_t)
      padding   = torch.tensor(padding,   dtype=torch.int64)  # shape (4,)
      wh_og_dim = torch.tensor(wh_og_dim, dtype=torch.int64)  # shape (2,)
      return img, img_path, padding, wh_og_dim
      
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
                nd2_rgb_index: Optional[str] = "GR",
                output_mode: str = "png",
                exclude_rootnames: Optional[Sequence[str]] = None,                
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
        self.output_mode = output_mode
        if self.nd2_chan is not None and self.nd2_rgb_index is not None:
            self.output_mode = "npy"   
            print(f"NEW OUTPUT MODE {self.output_mode}")
        self.exclude_root_names = {
            _canonical_rootname(n) for n in (exclude_rootnames or []) if n is not None
        }
        self.rgb_to_grey = rgb_to_grey
        if self.mask_type == "hspc" and self.rgb_to_grey == "rgb":
            self.rgb_to_grey = "none"        
        self.adj_rgb_to_grey = resolve_nd2_rgb_to_grey(nd2_chan = self.nd2_chan, 
                                                       current_rgb_to_grey = self.rgb_to_grey)
        self.debug_weightmap = os.getenv("ZF_DEBUG_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}
        self._debug_weightmap_seen = 0
        self._debug_weightmap_max = int(os.getenv("ZF_DEBUG_WEIGHTMAP_MAX", "8"))
        self.require_hspc_weightmap = os.getenv("ZF_REQUIRE_HSPC_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}
        
        if self.nd2_chan is not None and self.nd2_rgb_index is not None: ## load in nd2 if needed 
            nd2 = _require_nd2() ## fail fast if needed

        # proccess directory to find input and mask file pairs
        self.file_pairs = self._find_file_pairs()

        self.max_height = 0
        self.max_width = 0
        for img_path, _ in self.file_pairs:
            img_path = str(img_path)
            if self.nd2_chan is not None and self.nd2_rgb_index is not None and img_path.lower().endswith(".nd2"):
                nd2 = _require_nd2()
                arr = nd2.imread(img_path)   
                h, w = arr.shape[-2:] 
            elif img_path.lower().endswith(".npy"):
                arr = np.load(img_path, mmap_mode="r")
                if arr.ndim == 2:
                    h, w = arr.shape
                elif arr.ndim == 3:
                    h, w = arr.shape[:2] if arr.shape[-1] in (1, 3) else arr.shape[-2:]
                else:
                    raise ValueError(f"Unsupported NPY image shape for {img_path}: {arr.shape}")                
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
        nd2_chan  = self.nd2_chan  # should be None if not using ND2
        full_dir  = os.path.join(self.root_path, self.dataset_type)
        mask_type = self.mask_type
    
        if not os.path.exists(full_dir):
            raise ValueError(f"Images directory does not exist: {full_dir}")
    
        all_files = os.listdir(full_dir)
        # find ND2s + standard image files so mixed directories can be trained.
        nd2_files = sorted(
            f for f in all_files
            if f.lower().endswith(".nd2")
            and _canonical_rootname(f) not in self.exclude_root_names
        )
        print(f"output_mode: {self.output_mode}")    
        if self.output_mode == "png":
            allowed_exts = (".png", ".tif", ".tiff", ".jpeg", ".jpg")
        elif self.output_mode == "npy":
            # Support mixed training dirs when output_mode is npy too.
            allowed_exts = (".npy", ".png", ".tif", ".tiff", ".jpeg", ".jpg")        
        else:
            raise ValueError(f"Unsupported output_mode: {self.output_mode}")

        std_input_files = sorted(
            f for f in all_files
            if f.lower().endswith(allowed_exts)
            and not f.lower().endswith(("_mask.npy", "_mask.png", "_seg.npy", "_weight.npy", "_norm.npy", "_probs.npy"))
            and not is_blocked_model_input_name(f)
            and _canonical_rootname(f) not in self.exclude_root_names
            )

        if self.nd2_chan is not None and self.nd2_rgb_index is not None:
            # ND2 files are decoded through the ND2 path; all other files use regular image loading.
            input_files = sorted(set(nd2_files + std_input_files))
        else:
            input_files = std_input_files
            
        if mask_type == "tail":
            mask_files = {
                f for f in all_files
                if f.lower().endswith("_mask.png") or f.lower().endswith("_mask.npy")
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
                candidates = (
                    [f"{base}_mask.png", f"{base}_mask.npy"]
                    if self.output_mode == "png"
                    else [f"{base}_mask.npy", f"{base}_mask.png"]
                )
            else:  # mask_type == "hspc"
                candidates = [f"{base}_seg.npy"]
            mask_file = next((m for m in candidates if m in mask_files), None)
            if mask_file is not None:
                file_pairs.append(
                    (
                        os.path.join(full_dir, input_file),
                        os.path.join(full_dir, mask_file),
                    )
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

    def my_train_segmentation_transforms(self, image_patch, mask_patch, cht_binary, wgt_map):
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
        if self.adj_rgb_to_grey not in ("none", "rgb") and "global" not in self.aug_type:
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
        do_norm =  ("normalize" in self.aug_type) and ("global" not in self.aug_type)
        do_v_flip = ("hspcs" in self.aug_type) or ("original" in self.aug_type)
        do_h_flip = ("hspcs" in self.aug_type) or ("original" in self.aug_type)
        do_rot30  = "rotation" in self.aug_type
        is_fliprot= (self.aug_type == "flip_rotate")
    
        did_geom = False
        
        if self.aug_type == "none":
              return image_patch, mask_patch, padding, wh_og_dim, cht_binary, wgt_patch
    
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
                if random.random() > 0.25:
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
        
        if "global" not in self.aug_type:
            image_patch = apply_photometric_jitter(
                image_patch,
                mask_patch,
                is_hspcs=("hspcs" in self.aug_type),
            )
        
        ## normalize
        if do_norm:
            image_patch = normalize9999(image_patch, channel_axis=0)
        
        if not any([do_norm, do_h_flip, do_v_flip, do_rot30, is_fliprot]):
            print("No rotations of horizontal / vertical flips or normalization: only brightness/contrast/sat variation on training images")    
        
        return image_patch, mask_patch, padding, wh_og_dim, cht_binary, wgt_patch
        
    def my_test_segmentation_transforms(self, image_patch, mask_patch, cht_binary, wgt_map):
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
        padding = self.correcting_dimensions(image_patch, type_data="test")

        ## running function to find correct padding -- see above
        if image_patch.ndim == 3:
            _, H,W = image_patch.shape # assume CxHxW
        elif image_patch.ndim == 2:
            H,W = image_patch.shape
        else:
            raise ValueError(f"Expected torch tensor 2D/3D, got shape {tuple(image.shape)}")
    
        wh_og_dim = (W, H)
    
        ## image patch channel conversion
        if self.adj_rgb_to_grey not in ("none", "rgb") and "global" not in self.aug_type:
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

        if "normalize" in self.aug_type:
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
        
        img_base = str(Path(img_path).with_suffix(""))
        if self.output_mode == "npy" and img_path.lower().endswith(".npy"):
            img_np = np.load(img_path).astype(np.float32)
            if img_np.ndim == 2:
                img_t = torch.from_numpy(img_np).unsqueeze(0)
            elif img_np.ndim == 3:
                if img_np.shape[-1] in (1, 3):
                    img_t = torch.from_numpy(np.transpose(img_np, (2, 0, 1)))
                else:
                    img_t = torch.from_numpy(img_np)
            else:
                raise ValueError(f"Unsupported NPY image shape: {img_np.shape}")
            if img_t.max() > 1.0:
                img_t = img_t / 255.0
        else:
            img_t, _ = load_image_tensor(path=img_path, nd2_rgb_index=self.nd2_rgb_index, out_mode="float01")
            
        if mask_type == "tail":
            if self.output_mode == "npy" and mask_path.lower().endswith(".npy"):
                mask_np = np.load(mask_path)
                mask = torch.from_numpy(mask_np).unsqueeze(0) if mask_np.ndim == 2 else torch.from_numpy(mask_np)
                mask = (mask > 0).long()
            else:
                mask = decode_image(mask_path, mode=ImageReadMode.GRAY)
                mask = (mask > 0).long()          
            cht_binary = torch.zeros_like(mask, dtype=torch.float32)
        elif mask_type == "hspc":
            mask_np = _load_seg_mask(mask_path)
            mask_np = np.ascontiguousarray(mask_np, dtype=np.int32)
            mask = torch.from_numpy(mask_np.copy())
            cht_mask_png = Path(f"{img_base}_mask.png")
            cht_mask_npy = Path(f"{img_base}_mask.npy")
            if cht_mask_png.exists():
                cht_tensor = decode_image(str(cht_mask_png), mode=ImageReadMode.GRAY)
                cht_binary = (cht_tensor > 0).to(torch.float32)
            elif cht_mask_npy.exists():
                cht_arr = np.load(cht_mask_npy)
                if cht_arr.ndim == 2:
                    cht_tensor = torch.from_numpy(cht_arr).unsqueeze(0)
                elif cht_arr.ndim == 3 and cht_arr.shape[0] == 1:
                    cht_tensor = torch.from_numpy(cht_arr)
                elif cht_arr.ndim == 3 and cht_arr.shape[-1] == 1:
                    cht_tensor = torch.from_numpy(cht_arr).permute(2, 0, 1)
                else:
                    raise ValueError(
                        f"Unsupported CHT mask shape for {cht_mask_npy}: {cht_arr.shape}"
                    )
                cht_binary = (cht_tensor > 0).to(torch.float32)
        else:
            raise NameError(f'mask_files variable must either be "tail" or "hspc" but is {mask_type}')
        
        wgt_npy_path = f"{img_base}_weight.npy"
        loaded_weightmap = os.path.exists(wgt_npy_path)
        if os.path.exists(wgt_npy_path):
            wgt_np = np.load(wgt_npy_path, allow_pickle=True).astype(np.float32)
            wgt_np = np.ascontiguousarray(wgt_np, dtype=np.float32)
            wgt_t = torch.from_numpy(wgt_np.copy()) # HxW (or 1xHxW depending on file)
        else:
            has_hspc_annotations = bool(torch.any(mask > 0).item()) if mask_type == "hspc" else False
            if mask_type == "hspc" and self.require_hspc_weightmap and has_hspc_annotations:
                raise FileNotFoundError(
                    f"Expected HSPC weight map not found for patch {img_path}. "
                    f"Missing file: {wgt_npy_path}"
                )          
            if mask_type == "tail":
                wgt_t = torch.ones((mask.shape[-2], mask.shape[-1]), dtype=torch.float32)
            else:  # hspc mask is HxW
                wgt_t = torch.ones_like(mask, dtype=torch.float32)

        # Apply transformations
        if self.dataset_type == "train":
            image, mask, padding_values, wh_og_dim, cht_binary, wgt_patch = self.my_train_segmentation_transforms(img_t, mask, cht_binary, wgt_t)
        elif self.dataset_type in ("test", "validation"):
            image, mask, padding_values, wh_og_dim, cht_binary, wgt_patch = self.my_test_segmentation_transforms(img_t, mask, cht_binary, wgt_t)
        else:
            raise ValueError(f'self.dataset_type must be "train","test", or "validation": {self.dataset_type}')

        if self.debug_weightmap and self._debug_weightmap_seen < self._debug_weightmap_max:
            wmin = float(wgt_patch.min().item())
            wmax = float(wgt_patch.max().item())
            wmean = float(wgt_patch.mean().item())
            print(
                f"[WMAP][{self.dataset_type}] img={Path(img_path).name} "
                f"loaded_file={loaded_weightmap} path={Path(wgt_npy_path).name} "
                f"shape={tuple(wgt_patch.shape)} min={wmin:.4f} max={wmax:.4f} mean={wmean:.4f}"
            )
            self._debug_weightmap_seen += 1
          
        return image, mask, img_path, padding_values, wh_og_dim, cht_binary, wgt_patch
