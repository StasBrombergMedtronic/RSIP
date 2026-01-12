from typing import List, Tuple, Sequence

import numpy as np
from skimage import measure
import scipy.ndimage as ndi
import torch
from skimage import morphology

from .mask_ops import morphological_closing_2d

_FOV_STRUCTURE_2D = morphology.disk(15)
_FOV_KERNEL = torch.as_tensor(_FOV_STRUCTURE_2D, dtype=torch.float32)
_MAX_QUANTILE_SAMPLES = int(1e6)

def remove_small_components(image: np.ndarray, threshold: int) -> np.ndarray:
    """Label ``image`` and drop any connected component smaller than ``threshold``."""
    # Label the connected components
    labeled_image = measure.label(image)

    # Get the properties of the labeled components
    properties = measure.regionprops(labeled_image)

    # Create a new labeled image where small components are removed
    for region in properties:
        if region.area < threshold:
            # Set pixels of small components to 0
            labeled_image[labeled_image == region.label] = 0

    return labeled_image


def mask_to_box(mask: torch.Tensor) -> List[Tuple[int, int]]:
    """Return an axis-aligned bounding interval for each dimension of ``mask``."""
    mask = mask.squeeze(0)
    all_dims = list(range(mask.ndim))
    box = []

    for dim in all_dims:
        dims = all_dims.copy()
        dims.pop(dim)
        mask_1d = mask.any(dim=tuple(dims)).float()
        lb = mask_1d.argmax().item()  # For a binary array, argmax would return the index of the first non-zero value
        ub = mask.shape[dim] - torch.flip(mask_1d, dims=[0]).argmax().item() - 1  # Same operation on the reversed array would return the index of the last non-zero value
        box.append((lb, ub))

    return box


def keep_touching_components(
    volume: torch.Tensor, mask: torch.Tensor, min_size: int = 10
) -> torch.Tensor:
    """Keep connected components that intersect ``mask`` and exceed ``min_size`` voxels."""
    volume = volume.bool().squeeze(0).numpy()
    mask = mask.bool().squeeze(0).numpy()

    # Label connected components in the volume
    labeled_volume, num_features = ndi.label(volume)

    # Get bounding boxes of connected components
    slices = ndi.find_objects(labeled_volume)

    # Initialize output array
    output = np.zeros_like(volume)

    # Iterate over connected components
    for i, sl in enumerate(slices, start=1):
        if sl is not None:
            # Extract sub-volume of the component
            component = (labeled_volume[sl] == i)
            mask_overlap = mask[sl] & component

            # If component touches the mask and is larger than min_size, retain it
            if np.any(mask_overlap) and np.sum(component) >= min_size:
                output[sl][component] = 1

    return torch.as_tensor(output).unsqueeze(0)


def standardize_HU_values(
    volume: torch.Tensor, ref_p5: int = -1023, ref_p95: int = 135
) -> torch.Tensor:
    """Linearly remap intensities using GPU-friendly torch ops."""

    if volume.dim() != 3:
        raise ValueError(f"Expected a 3D tensor, received shape {tuple(volume.shape)}")

    original_dtype = volume.dtype
    working = volume.to(torch.float32)

    p5, p95 = _compute_percentiles(working)

    print("5th percentile:", p5, "95th percentile:", p95)
    print("ref 5th percentile:", ref_p5, "ref 95th percentile:", ref_p95)

    standardized = _linear_map_to_reference(working, ref_p5, ref_p95, p5, p95)
    return standardized.to(original_dtype)


def _linear_map_to_reference(
    volume: torch.Tensor,
    ref_p5: float,
    ref_p95: float,
    p5: float,
    p95: float,
) -> torch.Tensor:
    """Apply the affine mapping defined by the percentile anchors."""

    if p95 == p5:
        raise ValueError("Input image percentiles are identical, cannot scale.")

    device = volume.device
    p5_t = torch.tensor(p5, device=device, dtype=volume.dtype)
    ref_p5_t = torch.tensor(ref_p5, device=device, dtype=volume.dtype)
    scale = torch.tensor((ref_p95 - ref_p5) / (p95 - p5), device=device, dtype=volume.dtype)

    mapped = (volume - p5_t) * scale + ref_p5_t
    mapped_clean_fov = _clean_ct_fov_vectorized(mapped, air_value=-1000.0)
    return torch.clamp(mapped_clean_fov, min=-1023.0)


def _clean_ct_fov_vectorized(volume: torch.Tensor, air_value: float = -1000) -> torch.Tensor:
    """Estimate the field-of-view per slice on-GPU and fill everything outside with ``air_value``."""

    valid_mask = (volume > -1500) & (volume < 3000)
    closed_mask = morphological_closing_2d(valid_mask, _FOV_KERNEL)
    fov_mask = _largest_components_per_slice(closed_mask)

    air_tensor = torch.as_tensor(air_value, device=volume.device, dtype=volume.dtype)
    cleaned = torch.where(fov_mask, volume, air_tensor)
    return cleaned


def _compute_percentiles(
    data: torch.Tensor,
    crop_fraction: float = 0.9,
    exclude_below_above_hu: Tuple[float, float] = (-1500, 1500),
) -> Tuple[float, float]:
    """Compute robust percentiles inside a central cylindrical crop using torch ops."""

    cropped = _extract_cylinder_values(data, radius_factor=crop_fraction)
    lower, upper = exclude_below_above_hu
    mask = (cropped > lower) & (cropped < upper)
    filtered = cropped[mask]
    if filtered.numel() == 0:
        raise ValueError("No voxels remain after HU filtering for percentile estimation.")

    filtered = filtered.flatten()
    if filtered.numel() > _MAX_QUANTILE_SAMPLES:
        idx = torch.randint(0, filtered.numel(), (_MAX_QUANTILE_SAMPLES,), device=filtered.device)
        filtered = filtered.index_select(0, idx)

    quantiles = torch.tensor([0.05, 0.95], device=filtered.device, dtype=filtered.dtype)
    p5, p95 = torch.quantile(filtered, quantiles)
    return float(p5.item()), float(p95.item())


def _extract_cylinder_values(arr: torch.Tensor, radius_factor: float = 0.95) -> torch.Tensor:
    """Extract a cylindrical (per-slice circular) region from a 3D volume using torch."""

    if arr.dim() != 3:
        raise ValueError("Expected a 3D tensor for cylindrical extraction.")

    h, w, d = arr.shape
    device = arr.device
    dtype = arr.dtype

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    radius = radius_factor * min(h, w) / 2.0

    y = torch.arange(h, device=device, dtype=dtype).view(h, 1)
    x = torch.arange(w, device=device, dtype=dtype).view(1, w)
    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
    circle = (dist_sq <= radius ** 2).unsqueeze(-1)
    mask = circle.expand(h, w, d)
    return arr.masked_select(mask)


def _largest_components_per_slice(mask: torch.Tensor) -> torch.Tensor:
    """Keep the largest connected component on every slice."""

    # Move once to CPU so we can leverage skimage's compiled labeling.
    mask_cpu = mask.detach().to("cpu", torch.bool).numpy()
    slices = []
    for z in range(mask_cpu.shape[0]):
        slice_mask = mask_cpu[z]
        labels = measure.label(slice_mask, connectivity=1)
        if labels.max() == 0:
            slices.append(np.ones_like(slice_mask, dtype=bool))
            continue
        counts = np.bincount(labels.ravel())
        biggest_label = np.argmax(counts[1:]) + 1
        slices.append(labels == biggest_label)

    fov_np = np.stack(slices, axis=0)
    return torch.from_numpy(fov_np).to(mask.device)




