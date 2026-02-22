"""
Mask generation functions for creating additional training masks from segmentations.

These functions are used during data preparation to create masks that emphasize
specific anatomical structures (e.g., small airways, thin vessels) for specialized
loss computation during training.
"""
from __future__ import annotations

import logging

import numpy as np
import torch

try:
    import cupy as cp
    from cupyx.scipy import ndimage as cndi
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None
    cndi = None

from scipy import ndimage as ndi


def _create_spherical_structuring_element_np(radius: int) -> np.ndarray:
    """Create a 3D spherical structuring element using NumPy.
    
    Args:
        radius: Radius of the sphere in voxels
        
    Returns:
        3D binary array representing a sphere
    """
    size = 2 * radius + 1
    center = radius
    z, y, x = np.ogrid[:size, :size, :size]
    distance = np.sqrt((z - center)**2 + (y - center)**2 + (x - center)**2)
    sphere = distance <= radius
    return sphere.astype(np.bool_)


def _create_spherical_structuring_element_cupy(radius: int) -> 'cp.ndarray':
    """Create a 3D spherical structuring element using CuPy.
    
    Args:
        radius: Radius of the sphere in voxels
        
    Returns:
        3D binary CuPy array representing a sphere
    """
    size = 2 * radius + 1
    center = radius
    z, y, x = cp.ogrid[:size, :size, :size]
    distance = cp.sqrt((z - center)**2 + (y - center)**2 + (x - center)**2)
    sphere = distance <= radius
    return sphere.astype(cp.bool_)


def _binary_opening_sphere_np(mask: np.ndarray, radius: int) -> np.ndarray:
    """Apply morphological opening with a spherical structuring element using NumPy/SciPy.
    
    Opening = erosion followed by dilation. Removes structures smaller than the
    structuring element.
    
    Args:
        mask: Binary mask array
        radius: Radius of the spherical structuring element in voxels
        
    Returns:
        Opened mask
    """
    structure = _create_spherical_structuring_element_np(radius)
    opened = ndi.binary_opening(mask, structure=structure)
    return opened


def _binary_opening_sphere_cupy(mask: np.ndarray, radius: int) -> np.ndarray:
    """Apply morphological opening with a spherical structuring element using CuPy (GPU).
    
    Opening = erosion followed by dilation. Removes structures smaller than the
    structuring element.
    
    Args:
        mask: Binary mask array (will be transferred to GPU)
        radius: Radius of the spherical structuring element in voxels
        
    Returns:
        Opened mask as NumPy array
    """
    structure = _create_spherical_structuring_element_cupy(radius)
    mask_gpu = cp.asarray(mask, dtype=cp.bool_)
    opened_gpu = cndi.binary_opening(mask_gpu, structure=structure)
    return cp.asnumpy(opened_gpu)


def keep_small_structures(segmentation: torch.Tensor,
                          radius: int,
                          min_component_size: int = 0) -> torch.Tensor:
    """Compute a mask of small structures by subtracting the morphological opening.
    
    This function identifies regions that would be removed by morphological opening
    with a spherical structuring element of the given radius. These regions correspond
    to thin branches (e.g., small airways, distal vessels) that have a local radius
    smaller than the specified threshold.
    
    The mask can be used with MaskedDiceLoss to emphasize fit to small structures
    during training.
    
    Args:
        segmentation: Binary segmentation tensor, shape [C, D, H, W] or [D, H, W]
        radius: Radius in voxels. Structures with local radius < this value will be
                included in the output mask.
        min_component_size: Minimum size (in voxels) for connected components. Components
                           smaller than this will be removed. Default 0 (no filtering).
    
    Returns:
        Binary mask tensor of the same shape as input, where True indicates
        small/thin structures that should be emphasized during training.
    
    Example:
        >>> # In config:
        >>> # "additional_masks": ["AirwaysSegmentation.nii.gz", "rsip.src.data.mask_functions", "keep_small_structures", {"radius": 2, "min_component_size": 10}]
        >>> mask = keep_small_structures(airway_seg, radius=2, min_component_size=10)
        >>> # mask contains only airways thinner than radius 2, with small specks removed
    """
    if radius <= 0:
        raise ValueError(f'radius must be positive, got {radius}')
    
    # Handle channel dimension
    squeeze_channel = False
    if segmentation.dim() == 4:
        # Assume [C, D, H, W] - process each channel
        if segmentation.shape[0] == 1:
            segmentation = segmentation.squeeze(0)
            squeeze_channel = True
        else:
            raise ValueError(
                f'keep_small_structures expects a single-channel segmentation, got {segmentation.shape[0]} channels'
            )
    
    # Convert to numpy for morphological operations
    mask_np = segmentation.cpu().numpy().astype(np.bool_)
    
    # Apply opening with spherical structuring element
    if HAS_CUPY:
        try:
            opened = _binary_opening_sphere_cupy(mask_np, radius)
        except Exception as e:
            logging.warning(f'CuPy opening failed ({e}), falling back to NumPy')
            opened = _binary_opening_sphere_np(mask_np, radius)
    else:
        opened = _binary_opening_sphere_np(mask_np, radius)
    
    # Small structures = original - opened
    small_mask = mask_np & ~opened
    
    # Remove small connected components if requested
    if min_component_size > 0:
        labeled, num_features = ndi.label(small_mask)
        component_sizes = np.bincount(labeled.ravel())
        # Keep components that are large enough (skip background label 0)
        large_components = component_sizes >= min_component_size
        large_components[0] = False  # Don't keep background
        small_mask = large_components[labeled]
    
    # Convert back to tensor
    result = torch.from_numpy(small_mask.astype(np.float32))
    
    if squeeze_channel:
        result = result.unsqueeze(0)
    
    return result


def keep_all_but_large_structures(segmentation: torch.Tensor, radius: int) -> torch.Tensor:
    """Compute a mask that is True everywhere except where large structures exist.
    
    This function identifies regions that would survive morphological opening
    with a spherical structuring element of the given radius (large structures),
    and returns the complement - everything except those large structures.
    
    This is useful for emphasizing fit to small/medium structures while de-emphasizing
    large structures that may already be well-predicted.
    
    Args:
        segmentation: Binary segmentation tensor, shape [C, D, H, W] or [D, H, W]
        radius: Radius in voxels. Structures with local radius >= this value are
                considered "large" and will be excluded from the output mask.
    
    Returns:
        Binary mask tensor of the same shape as input, where True indicates
        regions that are NOT large structures (i.e., the complement of large structures).
    
    Example:
        >>> # In config:
        >>> # "additional_masks": ["AirwaysSegmentation.nii.gz", "rsip.src.data.mask_functions", "keep_all_but_large_structures", {"radius": 5}]
        >>> mask = keep_all_but_large_structures(airway_seg, radius=5)
        >>> # mask is True everywhere except where large airways (radius >= 5) exist
    """
    if radius <= 0:
        raise ValueError(f'radius must be positive, got {radius}')
    
    # Handle channel dimension
    squeeze_channel = False
    if segmentation.dim() == 4:
        # Assume [C, D, H, W] - process each channel
        if segmentation.shape[0] == 1:
            segmentation = segmentation.squeeze(0)
            squeeze_channel = True
        else:
            raise ValueError(
                f'keep_all_but_large_structures expects a single-channel segmentation, got {segmentation.shape[0]} channels'
            )
    
    # Convert to numpy for morphological operations
    mask_np = segmentation.cpu().numpy().astype(np.bool_)
    
    # Apply opening with spherical structuring element
    if HAS_CUPY:
        try:
            opened = _binary_opening_sphere_cupy(mask_np, radius)
        except Exception as e:
            logging.warning(f'CuPy opening failed ({e}), falling back to NumPy')
            opened = _binary_opening_sphere_np(mask_np, radius)
    else:
        opened = _binary_opening_sphere_np(mask_np, radius)
    
    # Return complement of large structures (everything except opened regions)
    result_mask = ~opened
    
    # Convert back to tensor
    result = torch.from_numpy(result_mask.astype(np.float32))
    
    if squeeze_channel:
        result = result.unsqueeze(0)
    
    return result
