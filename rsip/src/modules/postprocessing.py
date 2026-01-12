from __future__ import annotations

from typing import Sequence

import cupy as cp
import cupyx.scipy.ndimage as cndi
import numpy as np
import torch

from scipy import ndimage as ndi
from scipy.ndimage import generate_binary_structure
from scipy.spatial import ConvexHull
from skimage.morphology import ball
from skimage.measure import regionprops, label

from rsip.src.data import PRED_SEG_INDICES, PRED_SEG_PROBS, IMG
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes.mask_ops import spacing_from_affine, convex_hull_3d, to_one_hot

from rsip.src.utils.volumes.mask_ops import remove_small_ccs_cp

from .typings import PipelineSample

def post_process_segmentation(
        sample: PipelineSample,
        segmentation_fnames: Sequence[str],
        split_lesions_to_ccs: bool) -> PipelineSample:
    """Post-process raw network predictions using GPU-friendly morphology.

    The routine:
        1. Projects the predicted indices and CT volume onto CuPy tensors for
           fast binary morphology.
        2. Builds anatomical support masks (airmask, convex hull, dilations).
        3. Applies class-specific filters (lungs, vessels, airways, lesions),
           optionally splitting lesions into connected components.
        4. Reassembles a mutually exclusive label map and fixes background
           probabilities so downstream consumers see a consistent tensor.

    Args:
        sample: Pipeline container with predicted logits/labels and CT volume.
        segmentation_fnames: Human readable class names aligned with logits.
        split_lesions_to_ccs: Whether to relabel lesion voxels by component.

    Returns:
        The same `sample` with refined `PRED_SEG_INDICES` and probabilities.
    """
    # Move predicted labels to CuPy to run morphological ops on the GPU.
    pred = cp.asarray(sample.volumes[PRED_SEG_INDICES].detach().cpu().numpy())[0]
    num_labels = int(cp.max(pred).get()) + 1
    one_hot = to_one_hot(pred, num_labels)

    # Generate anatomical reference masks directly from the CT volume.
    img_arr = cp.asarray(sample.volumes[IMG].detach().cpu().numpy())[0]
    airmask = _get_airmask(img_arr, hu_thresh=-700,edge_trim=4, max_trim_iters=25)
    spacing = spacing_from_affine(sample.affine)

    boundary = airmask & cp.logical_not(cndi.binary_erosion(airmask))
    airmask_hull = convex_hull_3d(boundary)
    dilation_struct = cp.asarray(ball(4))
    dilated_airmask = cndi.binary_dilation(airmask, structure=dilation_struct)

    processed_one_hot = cp.zeros_like(one_hot)

    lungs_label = get_label_index_from_fnames(segmentation_fnames, 'lung')
    vessels_label = get_label_index_from_fnames(segmentation_fnames, 'vessel')
    airways_label = get_label_index_from_fnames(segmentation_fnames, 'airway')
    lesions_label = get_label_index_from_fnames(segmentation_fnames, 'lesion')

    lesion_ccs = None

    # Apply per-class cleanups to enforce anatomical plausibility.
    for label_idx in range(num_labels):
        if lungs_label is not None and label_idx == lungs_label:
            processed_one_hot[label_idx] = _filter_by_mask(one_hot[label_idx], dilated_airmask)
        elif vessels_label is not None and label_idx == vessels_label:
            processed_one_hot[label_idx] = _filter_tubular_branchy_ccs(
                                                            _filter_by_mask(one_hot[label_idx], airmask_hull),
                                                            spacing=spacing,
                                                            min_size=10,
                                                            tubular_thresh=0.7,
                                                            branchy_thresh=0.7)
        elif airways_label is not None and label_idx == airways_label:
            processed_one_hot[label_idx] = _filter_tubular_branchy_ccs(
                                                            _filter_by_mask(one_hot[label_idx], dilated_airmask),
                                                            spacing=spacing,
                                                            min_size=10,
                                                            tubular_thresh=0.7,
                                                            branchy_thresh=0.7)
        elif lesions_label is not None and label_idx == lesions_label:
            processed_one_hot[label_idx] = _filter_by_mask(one_hot[label_idx], airmask_hull)
            if split_lesions_to_ccs:
                structure = cp.asarray(generate_binary_structure(3, 1))
                lesion_ccs, _ = cndi.label(processed_one_hot[label_idx] > 0, structure=structure)
        else:
            processed_one_hot[label_idx] = one_hot[label_idx]

    # Ensure class 0 stays background wherever no other label occupies a voxel.
    processed_one_hot[0] = (cp.sum(processed_one_hot[1:], axis=0) == 0).astype(cp.uint8)
    final_pred = cp.argmax(processed_one_hot, axis=0)

    if split_lesions_to_ccs and lesion_ccs is not None and lesions_label is not None:
        lesions_seg = processed_one_hot[lesions_label] > 0
        final_pred[lesions_seg] = lesion_ccs[lesions_seg] + lesions_label - 1

    final_pred_np = cp.asnumpy(final_pred)

    device = sample.volumes[PRED_SEG_INDICES].device
    sample.volumes[PRED_SEG_INDICES] = torch.tensor(final_pred_np, device=device).unsqueeze(0)

    # Reset probabilities so the explicit background agrees with new indices.
    probs = sample.volumes[PRED_SEG_PROBS]
    bg_mask = (sample.volumes[PRED_SEG_INDICES] == 0)

    bg_mask = bg_mask.expand_as(probs)

    bg_probs = torch.zeros_like(probs)
    bg_probs[0] = 1.0
    sample.volumes[PRED_SEG_PROBS] = torch.where(bg_mask, bg_probs, probs)
    return sample


def _filter_by_mask(in_mask: cp.ndarray, ref_mask: cp.ndarray) -> cp.ndarray:
    return in_mask & ref_mask


def _filter_tubular_branchy_ccs(
        mask: cp.ndarray,
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        min_size: int = 20,
        eps: float = 1e-12,
        tubular_thresh: float = 0.6,
        branchy_thresh: float = 0.2):
    """Filter CCs using NumPy/CPU computations required by regionprops, return CuPy mask."""
    mask_np = cp.asnumpy(mask).astype(bool)
    lbl = label(mask_np)
    keep_mask = np.zeros_like(mask_np, dtype=bool)

    for region in regionprops(lbl):
        if region.area < min_size:
            continue

        coords = region.coords.astype(float)
        sz, sy, sx = spacing
        phys = np.zeros_like(coords)
        phys[:, 0] = coords[:, 2] * sx
        phys[:, 1] = coords[:, 1] * sy
        phys[:, 2] = coords[:, 0] * sz
        phys_centered = phys - phys.mean(axis=0)

        cov = np.cov(phys_centered, rowvar=False)
        eig = np.sort(np.real(np.linalg.eigvalsh(cov)))[::-1]

        eig1 = eig[0] + eps
        eig2 = eig[1] + eps

        L = (eig1 - eig2) / eig1

        voxel_volume = float(sx * sy * sz)
        vol = region.area * voxel_volume

        non_convexity = 0.0
        hull_vol = vol
        try:
            if phys.shape[0] >= 4:
                hull = ConvexHull(phys)
                hull_vol = hull.volume if hasattr(hull, "volume") and hull.volume > 0 else hull.area
                if hull_vol <= 0:
                    hull_vol = vol
            else:
                hull_vol = vol
            convexity = vol / (hull_vol + eps)
            non_convexity = 1.0 - convexity
            non_convexity = float(np.clip(non_convexity, 0.0, 1.0))
        except Exception:
            non_convexity = 0.0
            hull_vol = vol

        keep = (
            (L > tubular_thresh)
            or (non_convexity > branchy_thresh)
        )

        if keep:
            keep_mask[lbl == region.label] = True

    return cp.asarray(keep_mask)


def _remove_black_slices(ct: cp.ndarray, mask: cp.ndarray, black_thresh: float = 0) -> cp.ndarray:
    """Zero slices that are fully black across any axis."""
    ct_arr = cp.asarray(ct)
    mask_arr = cp.asarray(mask).copy()
    ct_black_thresh = ct_arr <= black_thresh

    black_slices = cp.all(ct_black_thresh, axis=(1, 2))
    mask_arr[black_slices, :, :] = 0

    black_slices = cp.all(ct_black_thresh, axis=(0, 2))
    mask_arr[:, black_slices, :] = 0

    black_slices = cp.all(ct_black_thresh, axis=(0, 1))
    mask_arr[:, :, black_slices] = 0

    return mask_arr


def _get_most_central_cc(mask: cp.ndarray, connectivity: int = 1) -> cp.ndarray:
    """Return the connected component that is nearest to the geometric center of the mask."""
    mask_np = cp.asnumpy(mask).astype(bool)
    labeled, _ = ndi.label(mask_np, structure=generate_binary_structure(mask_np.ndim, connectivity))
    if labeled.max() == 0:
        result = np.zeros_like(mask_np, dtype=bool)
        return cp.asarray(result)

    coords = np.argwhere(mask_np)
    (miny, minx, minz) = coords.min(axis=0)
    (maxy, maxx, maxz) = coords.max(axis=0)
    cy, cx, cz = (miny + maxy) // 2, (minx + maxx) // 2, (minz + maxz) // 2

    center_label = labeled[int(cy), int(cx), int(cz)]

    if center_label > 0:
        result = (labeled == center_label)
        return cp.asarray(result)

    # Choose component containing the voxel closest to the geometric center
    center = np.array([cy, cx, cz])
    deltas = coords - center
    closest_idx = int(np.argmin(np.sum(deltas * deltas, axis=1)))
    closest_coord = tuple(coords[closest_idx])
    center_label = labeled[closest_coord]

    if center_label > 0:
        result = (labeled == center_label)
        return cp.asarray(result)

    result = np.zeros_like(mask_np, dtype=bool)
    return cp.asarray(result)


def _mask_touches_boundary(mask: cp.ndarray) -> bool:
    if mask.size == 0:
        return False

    return any([
        bool(cp.any(mask[0, :, :]).item()),
        bool(cp.any(mask[-1, :, :]).item()),
        bool(cp.any(mask[:, 0, :]).item()),
        bool(cp.any(mask[:, -1, :]).item()),
        bool(cp.any(mask[:, :, 0]).item()),
        bool(cp.any(mask[:, :, -1]).item()),
    ])


def _trim_mask_edges(mask: cp.ndarray, pixels: int, axes: tuple[bool, bool, bool] = (True, True, True)) -> cp.ndarray:
    if pixels <= 0:
        return mask

    trimmed = mask.copy()
    coords = cp.argwhere(trimmed)
    if coords.size == 0:
        return trimmed

    z = coords[:, 0]
    y = coords[:, 1]
    x = coords[:, 2]

    z_min = int(cp.min(z).get())
    z_max = int(cp.max(z).get())
    y_min = int(cp.min(y).get())
    y_max = int(cp.max(y).get())
    x_min = int(cp.min(x).get())
    x_max = int(cp.max(x).get())

    if axes[0]:
        new_z_min = min(z_min + pixels, z_max)
        new_z_max = max(z_max - pixels, new_z_min)
        if new_z_min > z_min:
            trimmed[z_min:new_z_min, :, :] = 0
        if new_z_max < z_max:
            trimmed[new_z_max + 1:z_max + 1, :, :] = 0

    if axes[1]:
        new_y_min = min(y_min + pixels, y_max)
        new_y_max = max(y_max - pixels, new_y_min)
        if new_y_min > y_min:
            trimmed[:, y_min:new_y_min, :] = 0
        if new_y_max < y_max:
            trimmed[:, new_y_max + 1:y_max + 1, :] = 0

    if axes[2]:
        new_x_min = min(x_min + pixels, x_max)
        new_x_max = max(x_max - pixels, new_x_min)
        if new_x_min > x_min:
            trimmed[:, :, x_min:new_x_min] = 0
        if new_x_max < x_max:
            trimmed[:, :, new_x_max + 1:x_max + 1] = 0

    return trimmed


def _get_airmask(
    ct_img: cp.ndarray,
    hu_thresh: float = -500,
    black_thresh: float = -900,
    edge_trim: int = 2,
    max_trim_iters: int = 5) -> cp.ndarray:
    """Estimate the lung air mask directly on CuPy arrays."""
    ct_arr = cp.asarray(ct_img)
    air_mask = ct_arr < hu_thresh

    air_mask = _remove_black_slices(ct_arr, air_mask, black_thresh=black_thresh)
    air_mask = remove_small_ccs_cp(air_mask, min_voxels=1e6, max_voxels=np.inf, connectivity=1)
    air_mask = _get_most_central_cc(air_mask, connectivity=1)

    if edge_trim > 0 and max_trim_iters > 0 and _mask_touches_boundary(air_mask):
        axis_masks = [air_mask.copy() for _ in range(3)]
        axis_axes = [
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ]
        shrink_thresh = 0.7
        final_mask = air_mask

        for _ in range(max_trim_iters):
            axis_updated = False
            for axis_idx in range(3):
                curr_mask = axis_masks[axis_idx]
                if not _mask_touches_boundary(curr_mask):
                    continue

                prev_mask = curr_mask.copy()
                trimmed_mask = _trim_mask_edges(curr_mask, edge_trim, axes=axis_axes[axis_idx])
                trimmed_voxels = int(cp.count_nonzero(trimmed_mask).item())
                if trimmed_voxels == 0:
                    axis_masks[axis_idx] = prev_mask
                    continue

                processed_mask = remove_small_ccs_cp(trimmed_mask, min_voxels=1e6, max_voxels=np.inf, connectivity=1)
                processed_mask = _get_most_central_cc(processed_mask, connectivity=1)
                refined_voxels = int(cp.count_nonzero(processed_mask).item())
                if refined_voxels == 0:
                    axis_masks[axis_idx] = prev_mask
                    continue

                if refined_voxels < shrink_thresh * trimmed_voxels:
                    final_mask = processed_mask
                    axis_updated = True
                    break

                axis_masks[axis_idx] = processed_mask

                if not _mask_touches_boundary(processed_mask):
                    final_mask = processed_mask
                    axis_updated = True
                    break

            if axis_updated:
                air_mask = final_mask
                break

    air_mask_filled = cndi.binary_fill_holes(air_mask)

    return air_mask_filled
