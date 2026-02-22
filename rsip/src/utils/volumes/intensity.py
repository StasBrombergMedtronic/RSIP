from typing import Tuple

import torch
from skimage import morphology

from .mask_ops import morphological_closing_2d

_FOV_STRUCTURE_2D = morphology.disk(15)
_FOV_KERNEL = torch.as_tensor(_FOV_STRUCTURE_2D, dtype=torch.float32)
_MAX_QUANTILE_SAMPLES = int(1e6)


def standardize_HU_values(
    volume: torch.Tensor,
    ref_p5: int = -1023,
    ref_p95: int = 135,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Linearly remap intensities using torch ops (GPU when available/requested)."""

    if volume.dim() != 3:
        raise ValueError(f"Expected a 3D tensor, received shape {tuple(volume.shape)}")

    original_dtype = volume.dtype
    original_device = volume.device
    if device is not None:
        target_device = torch.device(device)
    else:
        raise ValueError("Device must be specified.")

    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {target_device} but CUDA is unavailable.")

    working = volume.to(dtype=torch.float32, device=target_device, non_blocking=True)

    p5, p95 = _compute_percentiles(working)

    print("5th percentile:", p5, "95th percentile:", p95)
    print("ref 5th percentile:", ref_p5, "ref 95th percentile:", ref_p95)

    standardized = _linear_map_to_reference(working, ref_p5, ref_p95, p5, p95)
    return standardized.to(dtype=original_dtype, device=original_device, non_blocking=True)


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
    """Estimate the field-of-view per slice and fill everything outside with ``air_value``."""
    return _clean_ct_fov_vectorized_gpu(volume, air_value=air_value)


def _clean_ct_fov_vectorized_gpu(volume: torch.Tensor, air_value: float = -1000) -> torch.Tensor:
    """GPU implementation of FOV cleanup using torch + CuPy connected components."""
    valid_mask = (volume > -1500) & (volume < 3000)
    closed_mask = morphological_closing_2d(valid_mask, _FOV_KERNEL)
    fov_mask = _largest_components_per_slice_gpu(closed_mask)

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


def _largest_components_per_slice_gpu(mask: torch.Tensor) -> torch.Tensor:
    """GPU version of largest connected component per slice."""

    if not mask.is_cuda:
        raise ValueError("GPU largest components requires a CUDA tensor.")

    try:
        import cupy as cp
        from cupyx.scipy import ndimage as cndi
    except Exception as exc:
        raise RuntimeError("CuPy is required for GPU connected components.") from exc

    device_index = mask.device.index or 0
    with cp.cuda.Device(device_index):
        cp_mask = cp.from_dlpack(mask.contiguous())

        cp_mask = cp_mask.astype(cp.bool_, copy=False)
        structure = cp.zeros((3, 3, 3), dtype=cp.bool_)
        structure[1] = cp.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=cp.bool_)

        labels, num = cndi.label(cp_mask, structure=structure)
        if num == 0:
            fov = cp.ones_like(cp_mask, dtype=cp.bool_)
        else:
            fov = cp.zeros_like(cp_mask, dtype=cp.bool_)
            for z in range(cp_mask.shape[0]):
                slice_labels = labels[z]
                uniq, counts = cp.unique(slice_labels, return_counts=True)
                fg = uniq != 0
                if not bool(cp.any(fg).item()):
                    fov[z] = cp.ones_like(slice_labels, dtype=cp.bool_)
                    continue
                uniq_fg = uniq[fg]
                counts_fg = counts[fg]
                biggest_label = uniq_fg[cp.argmax(counts_fg)]
                fov[z] = slice_labels == biggest_label
    fov_t = torch.from_dlpack(fov)
    return fov_t.to(device=mask.device, dtype=torch.bool)
