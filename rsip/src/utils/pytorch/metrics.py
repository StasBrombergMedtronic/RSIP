import torch
from monai.metrics import compute_dice as compute_dice_monai

from .tensors import binarize
# from .tensors import get_non_empty_channels_mask

REDUCTION_MEAN = 'mean'
REDUCTION_NONE = 'none'

def compute_dice(batched_y_pred: torch.Tensor, batched_y_true: torch.Tensor, num_classes: int,
                 reduction: str=REDUCTION_MEAN) -> float:
    if num_classes == 2:
        batched_y_true = binarize(batched_y_true)

    dices = compute_dice_monai(batched_y_pred, batched_y_true, include_background=True, num_classes=num_classes, ignore_empty=False)
    # I remmoved non-empty channel handling as we want to compute dice for empty cases as well, i.e. zero prediction vs zero ground truth should give dice of 1.0
    # non_empty_channels = get_non_empty_channels_mask(batched_y_true, num_classes, include_background=True)

    if reduction == REDUCTION_MEAN:
        dice = dices.mean().item()
    elif reduction == REDUCTION_NONE:
        dice = dices
    else:
        raise ValueError(f'Unknown reduction mode: {reduction}')

    return dice


def compute_masked_dice(y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor, 
                        smooth: float = 1e-5) -> torch.Tensor:
    """Compute dice coefficient only within the masked region.
    
    Args:
        y_pred: Binary predictions [B, ...] or [B, 1, ...]
        y_true: Binary ground truth [B, ...] or [B, 1, ...]
        mask: Binary mask indicating region of interest [B, ...] or [B, 1, ...]
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice coefficient within the masked region (scalar tensor)
    """
    # Flatten spatial dimensions
    y_pred_flat = (y_pred * mask).flatten()
    y_true_flat = (y_true * mask).flatten()
    
    intersection = (y_pred_flat * y_true_flat).sum()
    pred_sum = y_pred_flat.sum()
    true_sum = y_true_flat.sum()
    
    dice = (2.0 * intersection + smooth) / (pred_sum + true_sum + smooth)
    return dice
