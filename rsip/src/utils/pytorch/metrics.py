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
