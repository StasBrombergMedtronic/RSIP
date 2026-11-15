from __future__ import annotations

from typing import Optional, Tuple

import logging

import numpy as np
import torch
import torch.nn.functional as F
import cupy as cp
from scipy.spatial import ConvexHull, Delaunay
import scipy.ndimage as ndi

from cupyx.scipy import ndimage as cndi
from scipy.ndimage import generate_binary_structure

_EDT_GPU_AVAILABLE: Optional[bool] = None
_MIN_CUPY_FILLED_LUNG_MASK_VOXELS = 100_000
_FILLED_LUNG_MASK_CROP_MARGIN = 8


def spacing_from_affine(affine: Optional[torch.Tensor | np.ndarray]) -> Tuple[float, float, float]:
    """Extract voxel spacing (z, y, x) from a 4x4 affine."""
    if affine is None:
        return (1.0, 1.0, 1.0)

    if isinstance(affine, torch.Tensor):
        affine_np = affine.detach().cpu().numpy()
    else:
        affine_np = np.asarray(affine)

    if affine_np.shape[0] < 3 or affine_np.shape[1] < 3:
        return (1.0, 1.0, 1.0)

    voxel_vectors = affine_np[:3, :3]
    spacing_xyz = np.linalg.norm(voxel_vectors, axis=0)
    spacing = tuple(float(spacing_xyz[i]) for i in range(3))
    return spacing


def convex_hull_3d(mask: np.ndarray) -> np.ndarray:
    """Compute the convex hull of a 3D binary mask."""
    input_is_cupy = isinstance(mask, cp.ndarray)
    mask_np = cp.asnumpy(mask) if input_is_cupy else np.asarray(mask)
    assert mask_np.ndim == 3, "Input mask must be a 3D array"

    points = np.argwhere(mask_np)
    if len(points) < 4:
        return cp.asarray(mask_np) if input_is_cupy else mask_np.copy()

    hull = ConvexHull(points)
    delaunay = Delaunay(points[hull.vertices])
    grid = np.indices(mask_np.shape).reshape(3, -1).T
    inside = delaunay.find_simplex(grid) >= 0
    hull_mask = inside.reshape(mask_np.shape)
    if input_is_cupy:
        return cp.asarray(hull_mask)
    return hull_mask


def to_one_hot(pred_arr: np.ndarray, num_labels: int) -> np.ndarray:
    """Create label-wise masks using CuPy."""
    one_hot = cp.zeros((num_labels, *pred_arr.shape), dtype=cp.uint8)
    for label_idx in range(num_labels):
        one_hot[label_idx] = (pred_arr == label_idx).astype(cp.uint8)
    return one_hot


def remove_small_ccs_cp(
        mask: cp.ndarray,
        min_voxels: int = 0,
        max_voxels: float = np.inf,
        connectivity: int = 1) -> cp.ndarray:
    """Keep only connected components within a given volume (voxel count) range."""
    mask_arr = cp.asarray(mask).astype(bool)
    structure = cp.asarray(
        generate_binary_structure(mask_arr.ndim, connectivity))
    labeled, _ = cndi.label(mask_arr, structure=structure)
    max_label = int(cp.max(labeled).get())
    if max_label == 0:
        return cp.zeros_like(mask_arr, dtype=bool)

    counts = cp.bincount(labeled.ravel().astype(cp.int32, copy=False))
    keep_labels = cp.where((counts >= min_voxels) & (counts <= max_voxels))[0]
    keep_labels = keep_labels[keep_labels != 0]
    if keep_labels.size == 0:
        return cp.zeros_like(mask_arr, dtype=bool)

    filtered = cp.isin(labeled, keep_labels)
    return filtered


def remove_small_cc(seg: np.ndarray, min_size: int = 100, labeled_volume: np.ndarray | None = None) -> np.ndarray:
    """
    Remove small connected components from a segmentation volume.

    Parameters:
        seg (np.ndarray): Input segmentation array.
        labeled_volume (np.ndarray | None, optional): Precomputed labeled volume. If provided,
                                                      it is used to avoid recomputing labels.

    Returns:
        np.ndarray: Segmentation array with small connected components removed.
    """

    if labeled_volume is None:
        labeled_volume, _ = ndi.label(seg, np.ones((3, 3, 3)))

    # Get bounding boxes of connected components
    slices = ndi.find_objects(labeled_volume)

    # Initialize output array
    output = np.zeros_like(seg)

    # Iterate over connected components
    for i, sl in enumerate(slices, start=1):
        if sl is not None:
            # Extract sub-volume of the component
            component = (labeled_volume[sl] == i)
            # If component touches the mask and is larger than min_size, retain it
            if np.sum(component) >= min_size:
                output[sl][component] = 1

    return output


# =============================================================================
# Morphological Operations - PyTorch (3D)
# =============================================================================

def binary_dilation_torch(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """
    Dilate a 3D binary mask by ``radius`` voxels using a cubic structuring element.

    Uses PyTorch conv3d for GPU acceleration.

    Args:
        mask: Binary mask tensor (any shape with at least 3 spatial dimensions)
        radius: Dilation radius in voxels

    Returns:
        Dilated mask with same dtype as input
    """
    if radius <= 0:
        return mask

    mask_float = mask.to(dtype=torch.float32)
    mask_5d = mask_float
    added_dims = 0
    while mask_5d.ndim < 5:
        mask_5d = mask_5d.unsqueeze(0)
        added_dims += 1

    kernel_size = 2 * radius + 1
    channels = mask_5d.shape[1]
    kernel = torch.ones((channels, 1, kernel_size, kernel_size,
                        kernel_size), device=mask_5d.device)
    dilated = F.conv3d(mask_5d, kernel, padding=radius, groups=channels) > 0

    while added_dims:
        dilated = dilated.squeeze(0)
        added_dims -= 1

    return dilated.to(dtype=mask.dtype)


def binary_erosion_torch(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """
    Erode a 3D binary mask by ``radius`` voxels using a cubic structuring element.

    Uses PyTorch conv3d for GPU acceleration.

    Args:
        mask: Binary mask tensor (any shape with at least 3 spatial dimensions)
        radius: Erosion radius in voxels

    Returns:
        Eroded mask with same dtype as input
    """
    if radius <= 0:
        return mask

    mask_float = mask.to(dtype=torch.float32)
    mask_5d = mask_float
    added_dims = 0
    while mask_5d.ndim < 5:
        mask_5d = mask_5d.unsqueeze(0)
        added_dims += 1

    kernel_size = 2 * radius + 1
    channels = mask_5d.shape[1]
    kernel = torch.ones((channels, 1, kernel_size, kernel_size,
                        kernel_size), device=mask_5d.device)

    # Erosion: convolution must equal the kernel sum for all ones
    conv_result = F.conv3d(mask_5d, kernel, padding=radius, groups=channels)
    kernel_sum = kernel_size ** 3
    eroded = (conv_result == kernel_sum)

    while added_dims:
        eroded = eroded.squeeze(0)
        added_dims -= 1

    return eroded.to(dtype=mask.dtype)


def erode_mask_mm(mask: torch.Tensor, affine: torch.Tensor, size_mm: float) -> torch.Tensor:
    """
    Erode a mask by a physical distance in millimeters.

    Automatically computes the erosion kernel size based on voxel spacing.

    Args:
        mask: Binary mask tensor (C, D, H, W)
        affine: 4x4 affine transformation matrix
        size_mm: Erosion size in millimeters

    Returns:
        Eroded mask
    """
    spacing = spacing_from_affine(affine)
    spacing_tensor = torch.tensor(
        spacing, device=affine.device, dtype=torch.float32)
    filter_size = torch.div(size_mm, spacing_tensor).int()
    filter_size = filter_size // 2 * 2 + 1  # Nearest odd

    mask = mask.bool()
    in_channels = mask.size(0)

    # Create a kernel for the erosion operation
    kernel = torch.ones(1, in_channels, *filter_size,
                        dtype=torch.bool, device=mask.device)

    # Perform binary erosion using convolution
    conv_result = F.conv3d(mask.unsqueeze(0).float(),
                           kernel.float(), padding='same')

    # Apply erosion: Set values to 1 where the convolution result equals the number of elements in the kernel
    mask = (conv_result == (kernel.numel() // in_channels)).float().squeeze(0)

    return mask


# =============================================================================
# Morphological Operations - PyTorch (2D slice-wise)
# =============================================================================

def binary_dilation_torch_2d(mask: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Apply 2D binary dilation using convolution.

    Args:
        mask: Binary mask (2D or 3D with slices)
        kernel: 2D structuring element

    Returns:
        Dilated mask
    """
    return _binary_morphology_2d(mask, kernel, threshold=1.0)


def binary_erosion_torch_2d(mask: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Apply 2D binary erosion using convolution.

    Args:
        mask: Binary mask (2D or 3D with slices)
        kernel: 2D structuring element

    Returns:
        Eroded mask
    """
    return _binary_morphology_2d(mask, kernel, threshold=None)


def _binary_morphology_2d(mask: torch.Tensor, kernel: torch.Tensor, threshold: Optional[float]) -> torch.Tensor:
    """
    Shared conv-based implementation for 2D binary dilation/erosion.

    Args:
        mask: Binary mask
        kernel: 2D structuring element
        threshold: If 1.0, performs dilation; if None, performs erosion

    Returns:
        Processed mask
    """
    needs_batch = mask.dim() == 2
    work = mask.unsqueeze(0) if needs_batch else mask
    work = work.unsqueeze(1).float()
    kernel_t = kernel.to(work.device).unsqueeze(0).unsqueeze(0)
    pad_y = kernel_t.shape[-2] // 2
    pad_x = kernel_t.shape[-1] // 2
    response = F.conv2d(work, kernel_t, padding=(pad_y, pad_x))

    thresh = kernel_t.sum() if threshold is None else torch.as_tensor(
        threshold, device=work.device, dtype=work.dtype
    )
    result = (response >= thresh).squeeze(1)
    if needs_batch:
        result = result.squeeze(0)
    return result.bool()


def morphological_closing_2d(mask: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Apply 2D morphological closing (dilation followed by erosion).

    Commonly used for filling small holes and smoothing object boundaries
    in slice-wise operations.

    Args:
        mask: Binary mask (2D or 3D with slices)
        kernel: 2D structuring element

    Returns:
        Closed mask
    """
    if not mask.is_cuda:
        raise ValueError(
            "Expected CUDA tensor for CuPy morphological closing.")

    device_index = mask.device.index or 0
    with cp.cuda.Device(device_index):
        cp_mask = cp.from_dlpack(
            mask.contiguous()).astype(cp.bool_, copy=False)
        cp_kernel = cp.asarray(kernel.detach().cpu().numpy(), dtype=cp.bool_)

        pad_y = cp_kernel.shape[-2] // 2
        pad_x = cp_kernel.shape[-1] // 2

        if cp_mask.ndim == 2:
            padded = cp.pad(cp_mask, ((pad_y, pad_y), (pad_x, pad_x)),
                            mode='constant', constant_values=False)
            closed = cndi.binary_closing(padded, structure=cp_kernel)
            y_slice = slice(pad_y, -pad_y) if pad_y > 0 else slice(None)
            x_slice = slice(pad_x, -pad_x) if pad_x > 0 else slice(None)
            cropped = closed[y_slice, x_slice]
        elif cp_mask.ndim == 3:
            padded = cp.pad(cp_mask, ((0, 0), (pad_y, pad_y),
                            (pad_x, pad_x)), mode='constant', constant_values=False)
            structure = cp.zeros(
                (3, cp_kernel.shape[-2], cp_kernel.shape[-1]), dtype=cp.bool_)
            structure[1] = cp_kernel
            closed = cndi.binary_closing(padded, structure=structure)
            y_slice = slice(pad_y, -pad_y) if pad_y > 0 else slice(None)
            x_slice = slice(pad_x, -pad_x) if pad_x > 0 else slice(None)
            cropped = closed[:, y_slice, x_slice]
        else:
            raise ValueError(
                "Expected 2D or 3D mask for morphological closing.")

        closed_torch = torch.from_dlpack(cropped)
    return closed_torch.to(device=mask.device, dtype=torch.bool)


# =============================================================================
# Morphological Operations - NumPy/SciPy
# =============================================================================

def binary_dilation_np(mask: np.ndarray, iterations: int = 1, structure: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Dilate a binary mask using scipy.ndimage.

    Args:
        mask: Binary mask array
        iterations: Number of dilation iterations
        structure: Structuring element (default: 3x3x3 cube for 3D, cross for 2D)

    Returns:
        Dilated mask
    """
    if structure is None:
        structure = generate_binary_structure(mask.ndim, 1)
    return ndi.binary_dilation(mask, structure=structure, iterations=iterations)


def binary_erosion_np(mask: np.ndarray, iterations: int = 1, structure: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Erode a binary mask using scipy.ndimage.

    Args:
        mask: Binary mask array
        iterations: Number of erosion iterations
        structure: Structuring element (default: 3x3x3 cube for 3D, cross for 2D)

    Returns:
        Eroded mask
    """
    if structure is None:
        structure = generate_binary_structure(mask.ndim, 1)
    return ndi.binary_erosion(mask, structure=structure, iterations=iterations)


def binary_closing_np(mask: np.ndarray, structure: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Apply binary closing (dilation followed by erosion) using scipy.ndimage.

    Args:
        mask: Binary mask array
        structure: Structuring element
        iterations: Number of closing iterations

    Returns:
        Closed mask
    """
    return ndi.binary_closing(mask, structure=structure, iterations=iterations)


def _create_spherical_structuring_element(radius: int) -> np.ndarray:
    """
    Create a spherical structuring element.

    Args:
        radius: Radius of the sphere

    Returns:
        3D binary array representing a sphere
    """
    size = 2 * radius + 1
    center = radius
    z, y, x = np.ogrid[:size, :size, :size]
    distance = np.sqrt((z - center)**2 + (y - center)**2 + (x - center)**2)
    sphere = distance <= radius
    return sphere.astype(np.bool_)


def binary_closing_sphere_np(mask: np.ndarray, radius: int, iterations: int = 1) -> np.ndarray:
    """
    Apply binary closing with a spherical structuring element.

    Args:
        mask: Binary mask array
        radius: Radius of the spherical structuring element
        iterations: Number of closing iterations

    Returns:
        Closed mask
    """
    structure = _create_spherical_structuring_element(radius)
    return binary_closing_np(mask, structure=structure, iterations=iterations)


# =============================================================================
# Morphological Operations - CuPy (GPU-accelerated)
# =============================================================================

def binary_closing_cupy_with_structure(volume: np.ndarray, structure: cp.ndarray | np.ndarray) -> np.ndarray:
    """
    Fast GPU-accelerated binary closing using CuPy with a custom structure.

    Args:
        volume: Binary volume (numpy or cupy array)
        structure: Structuring element (cupy or numpy array)

    Returns:
        Closed volume as numpy array
    """
    volume_gpu = cp.asarray(volume, dtype=cp.bool_)
    structure_gpu = cp.asarray(structure, dtype=cp.bool_)
    closed_gpu = cndi.binary_closing(
        volume_gpu, structure=structure_gpu, border_value=0)
    closed = cp.asnumpy(closed_gpu)
    return closed.astype(np.uint8)


def _create_spherical_structuring_element_cupy(radius: int) -> cp.ndarray:
    """
    Create a spherical structuring element using CuPy.

    Args:
        radius: Radius of the sphere

    Returns:
        3D binary CuPy array representing a sphere
    """
    size = 2 * radius + 1
    center = radius
    z, y, x = cp.ogrid[:size, :size, :size]
    distance = cp.sqrt((z - center)**2 + (y - center)**2 + (x - center)**2)
    sphere = distance <= radius
    return sphere.astype(cp.bool_)


def binary_closing_sphere_cupy(volume: np.ndarray, radius: int) -> np.ndarray:
    """
    Fast GPU-accelerated binary closing with a spherical structuring element.

    Args:
        volume: Binary volume (numpy or cupy array)
        radius: Radius of the spherical structuring element

    Returns:
        Closed volume as numpy array
    """
    structure = _create_spherical_structuring_element_cupy(radius)
    return binary_closing_cupy_with_structure(volume, structure)


def binary_closing_cupy(volume: np.ndarray, size: int = 9) -> np.ndarray:
    """
    Fast GPU-accelerated binary closing using CuPy.

    Args:
        volume: Binary volume (numpy or cupy array)
        size: Size of cubic structuring element

    Returns:
        Closed volume as numpy array
    """
    volume_gpu = cp.asarray(volume, dtype=cp.bool_)
    structure = cp.ones((size, size, size), dtype=cp.bool_)
    closed_gpu = cndi.binary_closing(
        volume_gpu, structure=structure, border_value=0)
    closed = cp.asnumpy(closed_gpu)
    return closed.astype(np.uint8)


def binary_fill_holes_cupy(volume: np.ndarray, structure: Optional[cp.ndarray | np.ndarray] = None) -> np.ndarray:
    """
    Fast GPU-accelerated hole filling using CuPy.

    Fills holes in a binary volume using binary_fill_holes from cupyx.scipy.ndimage.

    Args:
        volume: Binary volume (numpy or cupy array)
        structure: Structuring element (optional, default: 3x3x3 connectivity)

    Returns:
        Volume with holes filled as numpy array
    """
    volume_gpu = cp.asarray(volume, dtype=cp.bool_)

    if structure is not None:
        structure_gpu = cp.asarray(structure, dtype=cp.bool_)
        filled_gpu = cndi.binary_fill_holes(
            volume_gpu, structure=structure_gpu)
    else:
        filled_gpu = cndi.binary_fill_holes(volume_gpu)

    filled = cp.asnumpy(filled_gpu)
    return filled.astype(np.uint8)


def _effective_closing_radius(shape: tuple[int, ...], requested_radius: int) -> int:
    radius = int(requested_radius)
    if radius < 0:
        raise ValueError('closing_radius must be non-negative.')
    if radius == 0 or not shape:
        return radius

    max_radius = max(0, (min(int(dim) for dim in shape) - 1) // 2)
    return min(radius, max_radius)


def _create_filled_lung_mask_cupy(
    segmentation: cp.ndarray,
    lung_label: int,
    preserved_labels: tuple[int, ...],
    closing_radius: int,
) -> cp.ndarray:
    preserved_labels_cp = cp.asarray(
        preserved_labels, dtype=segmentation.dtype)
    preserved_mask = cp.isin(segmentation, preserved_labels_cp)
    lung_mask = segmentation == lung_label
    if not bool(cp.any(lung_mask).item()):
        return cp.zeros_like(lung_mask, dtype=cp.uint8)

    effective_radius = _effective_closing_radius(
        tuple(int(dim) for dim in segmentation.shape), closing_radius)
    if effective_radius > 0:
        structure = _create_spherical_structuring_element_cupy(
            effective_radius)
        closed_lung_mask = cndi.binary_closing(
            lung_mask, structure=structure, border_value=0)
    else:
        closed_lung_mask = lung_mask

    base_mask = lung_mask & preserved_mask
    filled_lung_mask = cndi.binary_fill_holes(
        closed_lung_mask & preserved_mask)
    if not bool(cp.any(filled_lung_mask).item()):
        filled_lung_mask = cndi.binary_fill_holes(base_mask)
    return cp.asarray(filled_lung_mask, dtype=cp.uint8)


def _create_filled_lung_mask_cpu(
    segmentation: np.ndarray,
    lung_label: int,
    preserved_labels: tuple[int, ...],
    closing_radius: int,
) -> np.ndarray:
    preserved_mask = np.isin(segmentation, preserved_labels)
    lung_mask = segmentation == lung_label
    if not np.any(lung_mask):
        return np.zeros_like(lung_mask, dtype=np.uint8)

    effective_radius = _effective_closing_radius(
        segmentation.shape, closing_radius)
    if effective_radius > 0:
        structure = _create_spherical_structuring_element(effective_radius)
        closed_lung_mask = ndi.binary_closing(
            lung_mask, structure=structure, border_value=0)
    else:
        closed_lung_mask = lung_mask

    base_mask = lung_mask & preserved_mask
    filled_lung_mask = ndi.binary_fill_holes(closed_lung_mask & preserved_mask)
    if not np.any(filled_lung_mask):
        filled_lung_mask = ndi.binary_fill_holes(base_mask)
    return filled_lung_mask.astype(np.uint8)


def _try_create_filled_lung_mask_numpy_on_gpu(
    segmentation: np.ndarray,
    lung_label: int,
    preserved_labels: tuple[int, ...],
    closing_radius: int,
) -> np.ndarray | None:
    if segmentation.size < _MIN_CUPY_FILLED_LUNG_MASK_VOXELS:
        return None

    try:
        segmentation_cp = cp.asarray(segmentation)
        filled_lung_mask_cp = _create_filled_lung_mask_cupy(
            segmentation_cp,
            lung_label=lung_label,
            preserved_labels=preserved_labels,
            closing_radius=closing_radius,
        )
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(filled_lung_mask_cp).astype(np.uint8, copy=False)
    except Exception as exc:
        logging.warning(
            'Falling back to CPU filled lung mask because the CuPy path failed: %s',
            exc,
        )
        return None


def create_filled_lung_mask(
    segmentation: np.ndarray | cp.ndarray,
    lung_label: int = 1,
    preserved_labels: tuple[int, ...] = (1, 2, 3, 4),
    closing_radius: int = 8,
) -> np.ndarray | cp.ndarray:
    """Create a filled lung mask from a labeled segmentation volume.

    The lung region is closed morphologically from ``lung_label`` voxels, then
    internal holes are filled while preserving the label support used to define
    the thoracic region. Processing is cropped to the nonzero-label bounding
    box with an eight-voxel margin, then restored to the original shape. Larger
    closing radii increase the margin to at least the effective radius.

    Args:
        segmentation: Labeled segmentation volume.
        lung_label: Label used as the base lung tissue mask.
        preserved_labels: Labels retained when preparing the mask for filling.
        closing_radius: Radius of the spherical closing kernel.

    Returns:
        Filled lung mask as a uint8 array. Returns a CuPy array when given one.
    """
    input_is_cupy = (
        cp.ndarray is not np.ndarray
        and isinstance(segmentation, cp.ndarray)
    )
    xp = cp if input_is_cupy else np
    segmentation = xp.asarray(segmentation)
    original_shape = segmentation.shape
    margin = max(
        _FILLED_LUNG_MASK_CROP_MARGIN,
        _effective_closing_radius(original_shape, closing_radius),
    )
    foreground = segmentation != 0
    crop_slices = []
    for axis, size in enumerate(original_shape):
        other_axes = tuple(i for i in range(segmentation.ndim) if i != axis)
        indices = xp.flatnonzero(foreground.any(axis=other_axes))
        if indices.size == 0:
            return xp.zeros(original_shape, dtype=xp.uint8)
        crop_slices.append(slice(
            max(0, int(indices[0]) - margin),
            min(size, int(indices[-1]) + 1 + margin),
        ))
    del foreground
    crop_slices = tuple(crop_slices)
    cropped = any(s.start != 0 or s.stop != size
                  for s, size in zip(crop_slices, original_shape))
    if cropped:
        segmentation = xp.ascontiguousarray(segmentation[crop_slices])

    if input_is_cupy:
        result = _create_filled_lung_mask_cupy(
            segmentation,
            lung_label=lung_label,
            preserved_labels=preserved_labels,
            closing_radius=closing_radius,
        )
    else:
        result = _try_create_filled_lung_mask_numpy_on_gpu(
            segmentation,
            lung_label=lung_label,
            preserved_labels=preserved_labels,
            closing_radius=closing_radius,
        )
        if result is None:
            result = _create_filled_lung_mask_cpu(
                segmentation,
                lung_label=lung_label,
                preserved_labels=preserved_labels,
                closing_radius=closing_radius,
            )

    if not cropped:
        return result
    restored = xp.zeros(original_shape, dtype=xp.uint8)
    restored[crop_slices] = result
    return restored


def gray_dilation_cupy(volume: np.ndarray, size: int) -> np.ndarray:
    """
    Fast GPU-accelerated grayscale dilation using CuPy.

    Args:
        volume: Input volume (numpy or cupy array)
        size: Size of cubic structuring element

    Returns:
        Dilated volume as numpy array
    """
    volume_gpu = cp.asarray(volume)
    structure = cp.ones((size, size, size))
    dilated_gpu = cndi.grey_dilation(
        volume_gpu, footprint=structure, mode='nearest')
    dilated = cp.asnumpy(dilated_gpu)
    return dilated.astype(volume.dtype)


def distance_transform_edt_gpu(
    volume: np.ndarray | cp.ndarray,
    sampling: Optional[Tuple[float, ...] | np.ndarray] = None,
) -> np.ndarray | cp.ndarray:
    """
    GPU-first Euclidean distance transform with CPU fallback.

    Args:
        volume: Binary mask-like array (non-zero treated as foreground).
        sampling: Optional voxel spacing.

    Returns:
        Distance transform with backend matching ``volume``.
    """
    input_is_cupy = isinstance(volume, cp.ndarray)
    volume_np = cp.asnumpy(volume) if input_is_cupy else np.asarray(volume)
    sampling_tuple = None
    if sampling is not None:
        sampling_arr = (
            cp.asnumpy(sampling).ravel()
            if isinstance(sampling, cp.ndarray)
            else np.asarray(sampling, dtype=np.float64).ravel()
        )
        sampling_tuple = tuple(float(v) for v in sampling_arr.tolist())

    global _EDT_GPU_AVAILABLE
    if _EDT_GPU_AVAILABLE is not False:
        try:
            volume_gpu = cp.asarray(volume_np, dtype=cp.bool_)
            if sampling_tuple is None:
                dist_gpu = cndi.distance_transform_edt(volume_gpu)
            else:
                dist_gpu = cndi.distance_transform_edt(
                    volume_gpu, sampling=sampling_tuple
                )
            _EDT_GPU_AVAILABLE = True
            return dist_gpu if input_is_cupy else cp.asnumpy(dist_gpu)
        except Exception:
            _EDT_GPU_AVAILABLE = False

    if sampling_tuple is None:
        dist_np = ndi.distance_transform_edt(volume_np)
    else:
        dist_np = ndi.distance_transform_edt(
            volume_np, sampling=sampling_tuple)
    return cp.asarray(dist_np) if input_is_cupy else dist_np


# Legacy aliases for backward compatibility
fast_binary_closing_gpu = binary_closing_cupy
fast_gray_dilation = gray_dilation_cupy
fast_distance_transform_edt = distance_transform_edt_gpu
