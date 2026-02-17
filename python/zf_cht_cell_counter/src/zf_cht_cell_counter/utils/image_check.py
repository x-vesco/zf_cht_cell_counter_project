import numpy as np
import torch

def is_instance_labeled(arr: np.ndarray, sample_cap: int = 1000) -> bool:
    """
    returns True if `arr` looks like an instance label image (0, 1,...N)
    accepts:
      - all zeros (empty label image)
      - binary {0,1}
      - multi-instance {0..N, N >= 2}
    """
    if arr is None:
        return False
    # integer or boolean arrays
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return True  
    # float arrays that might hold integer-like labels
    if np.issubdtype(arr.dtype, np.floating):
        return False
    
    ## deafult is not instance
    return False  

def check_sigmoid(x, threshold: float = 0.95):
    """
    Apply sigmoid only if x does NOT already look like probabilities.

    - If x is integer/bool: return as-is.
    - If x is float and all finite and in [0,1]:
        - If it looks like a *mask* (mostly exactly 0/1), return as-is.
        - Else if enough values are strictly inside (0.01,0.99), assume already sigmoid and return.
    - Otherwise apply sigmoid.
    """
    if isinstance(x, torch.Tensor):
        if x.dtype in (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return x

        # sigmoid for all non-finite
        if not torch.isfinite(x).all():
            return torch.sigmoid(x)

        in_range = (x >= 0) & (x <= 1)
        if torch.all(in_range):
            # checking if binary mask
            prop_binary = ((x == 0) | (x == 1)).float().mean()
            if prop_binary > 0.98:
                return x

            prop_midrange = ((x > 0.01) & (x < 0.99)).float().mean()
            if prop_midrange > threshold:
                return x

        return torch.sigmoid(x)

    elif isinstance(x, np.ndarray):
        # integer/bool arrays: leave alone
        if np.issubdtype(x.dtype, np.integer) or x.dtype == np.bool_:
            return x

        # only should be float arrays if need transformation
        if not np.issubdtype(x.dtype, np.floating):
            return x

        if not np.isfinite(x).all():
            return 1.0 / (1.0 + np.exp(-x))

        in_range = (x >= 0) & (x <= 1)
        if np.all(in_range):
            prop_binary = np.mean((x == 0) | (x == 1))
            if prop_binary > 0.98:
                return x

            prop_midrange = np.mean((x > 0.01) & (x < 0.99))
            if prop_midrange > threshold:
                return x

        # sigmoid (simple; can swap for stable sigmoid if needed)
        return 1.0 / (1.0 + np.exp(-x))
