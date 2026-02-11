import math
import torch
from torch.optim.optimizer import Optimizer
import torch.nn as nn
import torch.nn.functional as F

## from paper: arXiv:2011.11152v6 [cs.LG] 16 Aug 2024
## repo: https://github.com/zeke-xie/stable-weight-decay-regularization/blob/master/swd_optim/adams.py
class AdamS(Optimizer):
    r"""Implements Adam with stable weight decay (AdamS) algorithm.
    It has be proposed in 
    `Stable Weight Decay Regularization`__.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay coefficient (default: 1e-4)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_
            (default: False)
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=1e-4, amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad)
        super(AdamS, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(AdamS, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        param_size = 0
        exp_avg_sq_hat_sum = 0.
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                param_size += p.numel()

                # Perform optimization step
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamS does not support sparse gradients')
                amsgrad = group['amsgrad']

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                beta1, beta2 = group['betas']
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']

                state['step'] += 1
                bias_correction2 = 1 - beta2 ** state['step']

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                    # Maintains the maximum of all 2nd moment running avg. till now
                    torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    # Use the max. for normalizing running avg. of gradient
                    exp_avg_sq_hat = max_exp_avg_sq / bias_correction2
                else:
                    exp_avg_sq_hat = exp_avg_sq / bias_correction2
                
                exp_avg_sq_hat_sum += exp_avg_sq_hat.sum()

        # Calculate the sqrt of the mean of all elements in exp_avg_sq_hat  
        exp_avg_mean_sqrt = math.sqrt(exp_avg_sq_hat_sum / param_size)
            
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                state = self.state[p]

                #Perform stable weight decay
                if group['weight_decay'] !=0:
                    p.data.mul_(1 - group['weight_decay'] * group['lr'] / exp_avg_mean_sqrt)

                beta1, beta2 = group['betas']
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                    exp_avg_sq_hat = max_exp_avg_sq / bias_correction2
                else:
                    exp_avg_sq_hat = exp_avg_sq / bias_correction2
                
                denom = exp_avg_sq_hat.sqrt().add(group['eps'])
                
                step_size = group['lr'] / bias_correction1 
                p.addcdiv_(exp_avg, denom, value= - step_size)
                
        return loss


try:
    from monai.losses import DiceLoss, TverskyLoss, DiceCELoss
    _HAS_MONAI = True
except Exception:
    _HAS_MONAI = False


def apply_cht(loss_map: torch.Tensor, cht_mask: torch.Tensor | None) -> torch.Tensor:
    # loss_map: (N,1,H,W) or (N,H,W)
    if cht_mask is None:
        return loss_map
    if cht_mask.dim() == loss_map.dim() - 1:
        cht_mask = cht_mask.unsqueeze(1)
    return loss_map * cht_mask


def reduce_with_weightmap(loss_map: torch.Tensor, weightmap: torch.Tensor | None) -> torch.Tensor:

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

        # map loss: apply ROI + weightmap reduction
        loss_map = apply_cht(out, cht_mask)
        return reduce_with_weightmap(loss_map, weightmap)


def custom_criterion_loader(
    *,
    mask_type: str,
    loss_function: str,
    loss_cht_only: bool,
    loss_weightmap_use: bool,
    device: torch.device | None = None,
    loader=None,          
    calc_chosen_weight=None,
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

    # These flags control whether wrapper will *accept* cht_mask/weightmap
    allow_cht_mask = bool(loss_cht_only)
    allow_weightmap = bool(loss_weightmap_use)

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
            if calc_chosen_weight is None or loader is None:
                raise ValueError("tail + BCE requires calc_chosen_weight and loader to build pos_weight") 
            if device is None: 
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
            pos_w = calc_chosen_weight(loader=loader, squareroot=True, device=device) 
            base = nn.BCEWithLogitsLoss(pos_weight=pos_w) # scalar 
            return _LossWrapper(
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
        loss_cht_only = True
        loss_weightmap_use = True
    else:
        loss_cht_only = False
        loss_weightmap_use = False
        
    print(
      f"Reset b/c weighted_BCEWithLogitsLoss=T for mask_type={mask_type!r}. "
      f"Now: loss_function={loss_function!r}, loss_cht_only={loss_cht_only}, "
      f"loss_weightmap_use={loss_weightmap_use}."
      )
    return loss_function, loss_cht_only, loss_weightmap_use
