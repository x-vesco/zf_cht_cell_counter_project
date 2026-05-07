import torch
import torch.nn as nn
from typing import Optional, Union
import os
from zf_cht_cell_counter.training.weight_adj_area import compute_pos_weight

weight_mode = os.getenv("ALT_VAL_WEIGHTMAP", "sqrt_ratio").strip().lower()

try:
    from monai.losses import DiceLoss, TverskyLoss, DiceCELoss
    _HAS_MONAI = True
except Exception:
    _HAS_MONAI = False

def apply_cht(loss_map: torch.Tensor, cht_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    # loss_map: (N,1,H,W) or (N,H,W)
    if cht_mask is None:
        return loss_map
    if cht_mask.dim() == loss_map.dim() - 1:
        cht_mask = cht_mask.unsqueeze(1)
    cht_mask = cht_mask.to(dtype=loss_map.dtype, device=loss_map.device)

    # Fallback behavior for empty CHT masks:
    # if a sample has no CHT-positive pixels, use unmasked loss for that sample
    # instead of producing an all-zero loss map.
    sample_has_cht = (cht_mask > 0).flatten(1).any(dim=1)  # [N]
    if bool(sample_has_cht.all().item()):
        return loss_map * cht_mask
    if bool((~sample_has_cht).all().item()):
        return loss_map

    masked_loss = loss_map * cht_mask
    view_shape = [loss_map.shape[0]] + [1] * (loss_map.dim() - 1)
    use_mask = sample_has_cht.view(*view_shape)
    return torch.where(use_mask, masked_loss, loss_map)
  
def reduce_with_weightmap(loss_map: torch.Tensor, weightmap: Optional[torch.Tensor] = None) -> torch.Tensor:

    if weightmap is None:
        return loss_map.mean()

    if weightmap.dim() == loss_map.dim() - 1: ## ensure no broadband issues
        weightmap = weightmap.unsqueeze(1)
    
    ## no dtype issues
    w = weightmap.to(dtype=loss_map.dtype, device=loss_map.device)
    
    ## added weights for areas of more importance
    return torch.mean(loss_map * w)

class LossWrapper(nn.Module):
    """
    Wraps a base loss and optionally applies:
      - cht-only masking (ROI restriction)
      - weightmap weighting

    If base_returns_map=True, base_loss must return per-pixel map (reduction='none').
    If base_returns_map=False, base_loss returns scalar; we can still optionally apply
    cht-only + weightmap for HSPC cells
    (Below we only apply ROI/weightmap to map losses.)
    """
    def __init__(
        self,
        base_loss: nn.Module,
        *,
        base_returns_map: bool,
        allow_cht_mask: bool,
        allow_weightmap: bool,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.base_returns_map = base_returns_map
        self.allow_cht_mask = allow_cht_mask
        self.allow_weightmap = allow_weightmap

    def forward(self, logits, target, weightmap=None, cht_mask=None):
        if not self.allow_cht_mask:
            cht_mask = None
        if not self.allow_weightmap:
            weightmap = None

        out = self.base_loss(logits, target)

        if not self.base_returns_map: ## if false 
            return out

        # if CHT, optimize only inside CHT and normalize
        # by CHT area - if no ROI, use full-image loss.
        if cht_mask is not None:
            if cht_mask.dim() == out.dim() - 1:
                cht_mask = cht_mask.unsqueeze(1)
            cm = cht_mask.to(dtype=out.dtype, device=out.device)
            if bool(torch.any(cm > 0).item()):
                loss_map = out * cm
                if weightmap is not None:
                    if weightmap.dim() == loss_map.dim() - 1:
                        weightmap = weightmap.unsqueeze(1)
                    w = weightmap.to(dtype=loss_map.dtype, device=loss_map.device)
                    loss_map = loss_map * w
                denom = cm.sum().clamp_min(1.0)
                return loss_map.sum() / denom
              
        # map loss: apply ROI + weightmap reduction
        loss_map = apply_cht(out, cht_mask)
        return reduce_with_weightmap(loss_map, weightmap)

def custom_criterion_loader(
    *,
    mask_type: str,
    loss_function: str,
    loss_cht_only: bool,
    loss_weightmap_use: bool,
    device: Optional[torch.device] = None,
    loader=None,          
    compute_pos_weight=None,
    dice_smooth: float = 1e-5,
    tversky_alpha: float = 0.3,
    tversky_beta: float = 0.7,
    dice_bce_lambda_dice: float = 1.0,
    dice_bce_lambda_bce: float = 1.0,
):
    # ----  adjustments for tail ----
    if mask_type == "tail":
        if loss_weightmap_use:
            loss_weightmap_use = False
            print("mask_type='tail': disabling weightmap weighting.")
        if loss_cht_only:
            loss_cht_only = False
            print("mask_type='tail': disabling cht-only ROI restriction.")

    supported = {"bce", "weighted_bce", "soft_dice", "tversky", "dice_bce"}
    if loss_function not in supported:
        raise ValueError(f"Unsupported loss_function={loss_function!r}. Supported: {sorted(supported)}")

    # These flags control whether wrapper will accepts cht_mask/weightmap
    allow_cht_mask = bool(loss_cht_only)
    allow_weightmap = bool(loss_weightmap_use)

    if os.getenv("ZF_DEBUG_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}:
        print(
            f"[WMAP][criterion] mask_type={mask_type} loss_function={loss_function} "
            f"allow_cht_mask={allow_cht_mask} allow_weightmap={allow_weightmap}"
        )
        
    # ---- straight bce ----
    if loss_function == "bce":
        if loss_cht_only or loss_weightmap_use:
            base = nn.BCEWithLogitsLoss(reduction="none")
            return LossWrapper(base_loss=base, base_returns_map=True, allow_cht_mask=loss_cht_only, allow_weightmap=loss_weightmap_use)
        else:
            base = nn.BCEWithLogitsLoss()
            return LossWrapper(base_loss=base, base_returns_map=False, allow_cht_mask=False, allow_weightmap=False)

    if loss_function == "weighted_bce":
        if mask_type == "tail":
            if compute_pos_weight is None or loader is None:
                raise ValueError("tail + BCE requires compute_pos_weight and loader to build pos_weight") 
            if device is None: 
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
            pos_w = compute_pos_weight(loader=loader, 
                                       weight_mode=weight_mode, 
                                       device=device
                                       )
            base = nn.BCEWithLogitsLoss(pos_weight=pos_w) # scalar 
            return LossWrapper(
                    base_loss=base, 
                    base_returns_map=False, 
                    allow_cht_mask=allow_cht_mask, 
                    allow_weightmap=allow_weightmap
                    )
        else: ## this is for hspcs
            # per-pixel map so we can cht + weightmap
            base = nn.BCEWithLogitsLoss(reduction="none")
            return LossWrapper(
                base_loss=base,
                base_returns_map=True,
                allow_cht_mask=allow_cht_mask,
                allow_weightmap=allow_weightmap,
            )

    # ---- MONAI losses (all are scalar) ----
    if not _HAS_MONAI:
        raise RuntimeError(f"{loss_function!r} requires MONAI (pip install monai).")

    if loss_function == "soft_dice":
        base = DiceLoss(sigmoid=True, smooth_nr=dice_smooth, smooth_dr=dice_smooth, reduction="mean")
        return LossWrapper(base_loss=base, base_returns_map=False, allow_cht_mask=False, allow_weightmap=False)

    if loss_function == "tversky":
        base = TverskyLoss(sigmoid=True, alpha=tversky_alpha, beta=tversky_beta,
                           smooth_nr=dice_smooth, smooth_dr=dice_smooth, reduction="mean")
        return LossWrapper(base_loss=base, base_returns_map=False, allow_cht_mask=False, allow_weightmap=False)

    if loss_function == "dice_bce":
        base = DiceCELoss(sigmoid=True, lambda_dice=dice_bce_lambda_dice, lambda_ce=dice_bce_lambda_bce)
        return LossWrapper(base_loss=base, base_returns_map=False, allow_cht_mask=False, allow_weightmap=False)

    raise RuntimeError("Unreachable")

def resolve_loss_var_conflict(mask_type: str = "hspc",
                              loss_function: str = "bce", 
                              loss_cht_only: bool = True,
                              loss_weightmap_use: bool = True, 
                              weighted_BCEWithLogitsLoss: bool = False):
    ## return acutal params!!                            
    if not weighted_BCEWithLogitsLoss:
        return loss_function, loss_cht_only, loss_weightmap_use
      
    print(
    f"NOTE: weighted_BCEWithLogitsLoss=True but loss_function={loss_function!r}. "
    f"Ignoring loss_function + Providing BCEwithlogsits weighted function vars"
    )
    
    loss_function = "weighted_bce"
    if mask_type == "tail":
        loss_cht_only = False
        loss_weightmap_use = False
    else: ## hspcs
        loss_cht_only = True
        loss_weightmap_use = True
        
    print(
      f"Reset b/c weighted_BCEWithLogitsLoss=T for mask_type={mask_type!r}. "
      f"Now: loss_function={loss_function!r}, loss_cht_only={loss_cht_only}, "
      f"loss_weightmap_use={loss_weightmap_use}."
      )
    return loss_function, loss_cht_only, loss_weightmap_use
