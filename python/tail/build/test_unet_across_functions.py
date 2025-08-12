import a06_deployed_loops as unf

def dice_across_thresholds(prob_map: torch.Tensor, 
                           mask: torch.Tensor, 
                           thresholds: list[float]) -> dict:
    """
    Calculate Dice coefficient across multiple probability thresholds.
    
    Args:
        prob_map (torch.Tensor): predicted logits or probabilities (B, 1, H, W)
        mask (torch.Tensor): binary ground truth mask (B, 1, H, W)
        thresholds (list[float]): thresholds to binarize prob_map

    Returns:
        dict: mapping of threshold -> Dice score
    """
    dice_scores = {}
    for thresh in thresholds:
        binary_pred = (prob_map > thresh).float()
        intersection = (binary_pred * mask).sum(dim=(1,2,3))
        union = binary_pred.sum(dim=(1,2,3)) + mask.sum(dim=(1,2,3))
        dice = (2.0 * intersection + 1e-7) / (union + 1e-7)XxX
        dice_scores[thresh] = dice.mean().item()
    return dice_scores
