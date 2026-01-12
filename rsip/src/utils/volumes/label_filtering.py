from __future__ import annotations

from typing import Sequence

import logging
import torch

from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes.mask_ops import binary_dilation_torch


def filter_vessels_outside_pleura(seg_tensor: torch.Tensor,
                                   segmentation_fnames: Sequence[str],
                                   dilation_radius: int = 5) -> torch.Tensor:
    """
    Zero vessels predictions outside a dilated pleura mask (lung minus airway).
    
    Args:
        seg_tensor: Multi-label segmentation tensor
        segmentation_fnames: List of segmentation class names
        dilation_radius: Radius for dilating the lung mask (in voxels)
        
    Returns:
        Filtered segmentation tensor with vessels outside dilated lung removed
    """
    
    lung_idx = get_label_index_from_fnames(segmentation_fnames, ('lung',))
    vessel_idx = get_label_index_from_fnames(segmentation_fnames, ('vessel',))

    if vessel_idx is None or lung_idx is None:
        logging.warning('Skipping pleura filtering because vessels or lungs indices are missing.')
        return seg_tensor

    lung_mask = seg_tensor == lung_idx

    dilated_pleura = binary_dilation_torch(lung_mask, dilation_radius)
    vessel_mask = seg_tensor == vessel_idx
    vessels_outside_pleura = vessel_mask & (~dilated_pleura)

    if not vessels_outside_pleura.any():
        return seg_tensor

    filtered = seg_tensor.clone()
    filtered[vessels_outside_pleura] = 0
    return filtered
