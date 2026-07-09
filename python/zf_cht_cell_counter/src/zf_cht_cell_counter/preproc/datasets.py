import os
import math
import re
import random
from pathlib import Path
from typing import Optional, Literal, Iterator, Union
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from PIL import Image

import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode, GaussianBlur
from torchvision.io import decode_image, ImageReadMode

from zf_cht_cell_counter.utils.image_io import (
  _load_seg_mask, 
  load_image_dynamic,
  normalize9999,
  apply_photometric_jitter,
  find_cht_path,
  load_binary_cht,
  MASK_EXTS,
  TAIL_MASK_SUFFIXES,
)
                                               
from zf_cht_cell_counter.utils.nd2_io import _require_nd2, resolve_nd2_rgb_to_grey
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name, _collect_model_input_paths

_PATCH_ROOT_RE = re.compile(r"^(?P<root>.+)_p\d+$", re.IGNORECASE)

def patch_root_name(path: Union[str, Path]) -> str:
    """Return the shared root for patch filenames like ``root_pXX.<ext>``.

    Files that do not match the patch suffix convention fall back to their stem,
    so enabling root grouping is safe for mixed inputs while still only grouping
    true sibling patches together.
    """
    stem = Path(path).stem
    match = _PATCH_ROOT_RE.match(stem)
    return match.group("root") if match else stem


class RootGroupedBatchSampler(Sampler[list[int]]):
    """Yield batches that never mix patch roots.

    This preserves normal high-throughput batching within each root: if a root has
    40 patches and ``batch_size=16``, the sampler yields 16, 16, and 8 patches.
    It only starts a new batch when the root changes, avoiding cross-root HSPC
    stitching/counting side effects without forcing global ``batch_size=1``.
    """

    def __init__(self, dataset: "InferenceDataset", batch_size: int):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.batches = dataset.root_grouped_batches(self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def _get_spatial_hw(path: str) -> tuple[int, int]:
    """Return image height/width across nd2, npy, tif/tiff, and raster images."""
    path_str = str(path)
    lower = path_str.lower()
    if lower.endswith(".nd2"):
        nd2 = _require_nd2()
        arr = nd2.imread(path_str)
        return int(arr.shape[-2]), int(arr.shape[-1])
    if lower.endswith(".npy"):
        arr = np.load(path_str, allow_pickle=False)
        arr = np.asarray(arr)
        if arr.ndim == 2:
            return int(arr.shape[0]), int(arr.shape[1])
        if arr.ndim == 3:
            # H, W, C
            if arr.shape[-1] in (1, 3, 4):
                return int(arr.shape[0]), int(arr.shape[1])
            # C, H, W
            if arr.shape[0] in (1, 3, 4):
                return int(arr.shape[1]), int(arr.shape[2])
            # Z, H, W or T, H, W
            return int(arr.shape[-2]), int(arr.shape[-1])
        if arr.ndim >= 4:
            # Assume spatial axes are last two
            return int(arr.shape[-2]), int(arr.shape[-1])
        raise ValueError(f"Unsupported NPY image shape: {arr.shape} for {path_str}")
    if lower.endswith((".tif", ".tiff")):
        import tifffile
        arr = tifffile.imread(path_str)
        arr = np.asarray(arr)
        if arr.ndim == 2:
            return int(arr.shape[0]), int(arr.shape[1])
        if arr.ndim == 3:
            # H, W, C
            if arr.shape[-1] in (1, 3, 4):
                return int(arr.shape[0]), int(arr.shape[1])
            # C, H, W
            if arr.shape[0] in (1, 3, 4):
                return int(arr.shape[1]), int(arr.shape[2])
            # Z, H, W / T, H, W
            return int(arr.shape[-2]), int(arr.shape[-1])
        if arr.ndim >= 4:
            # Common microscopy convention after reading:
            # T/Z/C/H/W or similar, with H/W last
            return int(arr.shape[-2]), int(arr.shape[-1])
        raise ValueError(f"Unsupported TIFF image shape: {arr.shape} for {path_str}")
    with Image.open(path_str) as im:
        w, h = im.size
    return int(h), int(w)

def _compute_max_hw(paths: list[str]) -> tuple[int, int]:
    max_height, max_width = 0, 0
    for path in paths:
        h, w = _get_spatial_hw(path)
        max_height = max(max_height, h)
        max_width = max(max_width, w)
    return max_height, max_width
  

def size_filter(path, cutoff_small, cutoff_large, direction, verbose=True):
    """
    bool for if image matches requested cutoff dimensions
    """
    h, w = _get_spatial_hw(path)
    md = max(h, w)
    if direction == "below":
        keep = md < cutoff_small
    elif direction == "between":
        if cutoff_large is None:
            raise ValueError("cutoff_large must not be None when direction='between'")
        keep = cutoff_small <= md < cutoff_large
    elif direction == "above":
        if cutoff_large is not None:
            keep = md >= cutoff_large
        else:
            keep = md >= cutoff_small
    else:
        raise ValueError(f"Unsupported direction: {direction}")
    if verbose:
        print(
            f"[size_filter] "
            f"path={Path(path).name} | "
            f"h={h}, w={w}, max_dim={md} | "
            f"direction={direction}, "
            f"cutoff_small={cutoff_small}, cutoff_large={cutoff_large} | "
            f"keep={keep}"
        )

    return keep    
class InferenceDataset(Dataset):
    def __init__(self, 
                image_dir, 
                aug_type, 
                cutoff_small, 
                cutoff_large, 
                direction = "below",
                nd2_chan: Optional[Literal["R", "G", "B", "GREY"]] = None,
                nd2_rgb_index: Optional[str] = "GR",
                rgb_to_grey: str = "rgb",
                exclude_rootnames: Optional[list[str]] = None,
                ):
      
        self.image_dir = image_dir
        self.nd2_chan = nd2_chan
        self.nd2_rgb_index = nd2_rgb_index
        self.rgb_to_grey = rgb_to_grey
        self.aug_type = aug_type ## adding in augmentation type 
        self.adj_rgb_to_grey = resolve_nd2_rgb_to_grey(nd2_chan = self.nd2_chan, 
                                                       current_rgb_to_grey = self.rgb_to_grey)

        self.exclude_rootnames = exclude_rootnames
        
        if self.nd2_chan is not None and self.nd2_rgb_index is not None: ## load in nd2 if needed 
            nd2 = _require_nd2() ## fail fast if needed
            
        self.image_paths = self._collect_image_paths()
        if not self.image_paths:
            raise ValueError(
                f"No model input images found in '{self.image_dir}'. "
                "Expected base images (e.g., .png/.tif/.nd2/.npy) and excluded derived outputs like _mask/_seg/_probs."
            )
        
        if cutoff_small is not None:
            self.image_paths = [p for p in self.image_paths if size_filter(p, 
                                                                           cutoff_small = cutoff_small, 
                                                                           cutoff_large = cutoff_large, 
                                                                           direction = direction)]
            
        self.max_height, self.max_width = _compute_max_hw(self.image_paths)
        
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
        return _collect_model_input_paths(
            self.image_dir,
            exclude_rootnames=self.exclude_rootnames,
        )

    def patch_root_for_index(self, idx: int) -> str:
        return patch_root_name(self.image_paths[idx])

    def root_grouped_batches(self, batch_size: int) -> list[list[int]]:
        """Build index batches that contain only one ``root_pXX`` patch root."""
        grouped: dict[str, list[int]] = {}
        for idx, image_path in enumerate(self.image_paths):
            grouped.setdefault(patch_root_name(image_path), []).append(idx)

        batches: list[list[int]] = []
        for indices in grouped.values():
            for start in range(0, len(indices), batch_size):
                batches.append(indices[start:start + batch_size])
        return batches
        
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
  
      img_path = str(self.image_paths[idx])
      
      img_t, ext = load_image_dynamic(
          path = img_path,
          nd2_rgb_index=self.nd2_rgb_index,
          dtype=torch.float32,
          prefer_norm_npy=False,
          nd2_channel=self.nd2_chan,
          rgb_to_grey=self.rgb_to_grey,
      )
  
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
                nd2_rgb_index: Optional[str] = "GB",
                exclude_rootnames: Optional[list[str]] = None,                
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
        self.adj_rgb_to_grey = resolve_nd2_rgb_to_grey(nd2_chan = self.nd2_chan, 
                                                       current_rgb_to_grey = self.rgb_to_grey)
        self.exclude_rootnames = exclude_rootnames                                                       
        self.debug_weightmap = os.getenv("ZF_DEBUG_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}
        self._debug_weightmap_seen = 0
        self._debug_weightmap_max = int(os.getenv("ZF_DEBUG_WEIGHTMAP_MAX", "8"))
        self.require_hspc_weightmap = os.getenv("ZF_REQUIRE_HSPC_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}
        
        if self.nd2_chan is not None and self.nd2_rgb_index is not None: ## load in nd2 if needed 
            nd2 = _require_nd2() ## fail fast if needed

        # proccess directory to find input and mask file pairs
        self.file_pairs = self._find_file_pairs()

        train_input_paths = [img_path for img_path, _ in self.file_pairs]
        self.max_height, self.max_width = _compute_max_hw(train_input_paths)
        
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
        full_dir  = os.path.join(self.root_path, self.dataset_type)
        mask_type = self.mask_type
    
        if not os.path.exists(full_dir):
            raise ValueError(f"Images directory does not exist: {full_dir}")

        file_pairs = []    
        input_paths = _collect_model_input_paths(
            full_dir,
            exclude_rootnames=self.exclude_rootnames,
        )    

        for input_path in input_paths:
            input_path_obj = Path(input_path)
            base = input_path_obj.stem
            base_path = str(input_path_obj.with_suffix(""))

            if mask_type == "tail":
                mask_path = find_cht_path(base_path, suffixes=TAIL_MASK_SUFFIXES)
                if mask_path is None:
                    continue
            elif mask_type == "hspc":
                mask_path = f"{base_path}_seg.npy"
                if not os.path.exists(mask_path):
                    continue
            else:
                raise NameError(
                    f'mask_type must be "tail" or "hspc", got {mask_type!r}'
                )

            file_pairs.append((str(input_path_obj), str(mask_path)))
        
        if not file_pairs:
            raise ValueError(
                f"No matching input and mask files found in {full_dir}"
                f"Found {len(input_paths)} input candidates after filtering."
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
        
        img_t, ext = load_image_dynamic(
            path = img_path,
            nd2_rgb_index=self.nd2_rgb_index,
            dtype=torch.float32,
            prefer_norm_npy=False,
            nd2_channel=self.nd2_chan,
            rgb_to_grey=self.rgb_to_grey
        )
        
        img_base = str(Path(img_path).with_suffix(""))
        mask_type = self.mask_type ## getting mask_type from class

        if mask_type == "tail":
            mask, mask_path = load_binary_cht(
                img_base,
                suffixes=TAIL_MASK_SUFFIXES,
                dtype=torch.long,
            )
            cht_binary = torch.zeros_like(mask, dtype=torch.float32)
        elif mask_type == "hspc":
            mask_np = _load_seg_mask(mask_path)
            mask_np = np.ascontiguousarray(mask_np, dtype=np.int32)
            mask = torch.from_numpy(mask_np.copy())
            cht_binary, cht_binary_path = load_binary_cht(
              img_base,
              suffixes=TAIL_MASK_SUFFIXES,
              dtype=torch.float32,
          )          
        else:
            raise NameError(
                f'mask_files variable must either be "tail" or "hspc" but is {mask_type}'
            )        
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
