from typing import Dict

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


def compute_foreground_metrics(y_pred: torch.Tensor,
                               y_true: torch.Tensor,
                               eps: float = 1e-6) -> Dict[str, torch.Tensor]:
    """Compute foreground precision/recall/Dice/F2 from binary or label-map segmentations."""
    if eps <= 0:
        raise ValueError(f'eps must be positive, got {eps}')

    pred = (y_pred > 0).to(dtype=torch.float32)
    true = (y_true > 0).to(device=pred.device, dtype=pred.dtype)
    if true.dim() == pred.dim() - 1 and pred.shape[1] == 1:
        true = true.unsqueeze(1)
    if pred.shape != true.shape:
        raise ValueError(f'y_pred and y_true must have the same shape, got {tuple(pred.shape)} and {tuple(true.shape)}')

    tp = (pred * true).sum()
    fp = (pred * (1.0 - true)).sum()
    fn = ((1.0 - pred) * true).sum()

    precision_den = tp + fp
    recall_den = tp + fn
    dice_den = 2.0 * tp + fp + fn
    f2_den = 5.0 * tp + 4.0 * fn + fp
    one = torch.ones((), device=pred.device, dtype=pred.dtype)

    return {
        'precision': torch.where(precision_den > 0, tp / (precision_den + eps), one),
        'recall': torch.where(recall_den > 0, tp / (recall_den + eps), one),
        'dice': torch.where(dice_den > 0, 2.0 * tp / (dice_den + eps), one),
        'f2': torch.where(f2_den > 0, 5.0 * tp / (f2_den + eps), one),
        'pred_foreground_ratio': pred.mean(),
    }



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
