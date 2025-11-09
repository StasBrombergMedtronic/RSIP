import torch
from monai.metrics import compute_dice as compute_dice_monai

from .tensors import get_non_empty_channels_mask, binarize


def compute_dice(batched_y_pred: torch.Tensor, batched_y_true: torch.Tensor, num_classes: int) -> float:
    if num_classes == 2:
        batched_y_true = binarize(batched_y_true)

    dices = compute_dice_monai(batched_y_pred, batched_y_true, include_background=True, num_classes=num_classes, ignore_empty=False)
    non_empty_channels = get_non_empty_channels_mask(batched_y_true, num_classes, include_background=True)
    dices = dices[non_empty_channels]
    dice = dices.mean().item()

    return dice
