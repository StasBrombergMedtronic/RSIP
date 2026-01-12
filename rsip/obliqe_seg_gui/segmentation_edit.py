from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu
from collections import deque
from scipy.ndimage import binary_closing


def apply_circle_paint(
    seg_volume: np.ndarray,
    index_map: np.ndarray,
    center_px: tuple[int, int],
    radius: float,
    add: bool,
    label_value: int = 1,
    mask_2d: np.ndarray | None = None,
) -> None:
    """
    Modify segmentation voxels intersecting the current slice.
    Uses the slice overlay mask (distance in slice space) to decide which voxels to touch.
    """
    cy, cx = center_px
    cy = int(np.clip(cy, 0, index_map.shape[0] - 1))
    cx = int(np.clip(cx, 0, index_map.shape[1] - 1))
    center_vox = np.rint(index_map[cy, cx]).astype(int)
    r = float(radius)
    z_min = max(int(np.floor(center_vox[0] - r)), 0)
    z_max = min(int(np.ceil(center_vox[0] + r)), seg_volume.shape[0] - 1)
    y_min = max(int(np.floor(center_vox[1] - r)), 0)
    y_max = min(int(np.ceil(center_vox[1] + r)), seg_volume.shape[1] - 1)
    x_min = max(int(np.floor(center_vox[2] - r)), 0)
    x_max = min(int(np.ceil(center_vox[2] + r)), seg_volume.shape[2] - 1)

    zz, yy, xx = np.ogrid[z_min : z_max + 1, y_min : y_max + 1, x_min : x_max + 1]
    dist2 = (zz - center_vox[0]) ** 2 + (yy - center_vox[1]) ** 2 + (xx - center_vox[2]) ** 2
    mask3d = dist2 <= r**2
    if add:
        seg_volume[z_min : z_max + 1, y_min : y_max + 1, x_min : x_max + 1][mask3d] = label_value
    else:
        seg_volume[z_min : z_max + 1, y_min : y_max + 1, x_min : x_max + 1][mask3d] = 0


def _slice_coords(index_map: np.ndarray, seg_volume: np.ndarray) -> np.ndarray:
    coords = np.rint(index_map).astype(int)
    coords[..., 0] = np.clip(coords[..., 0], 0, seg_volume.shape[0] - 1)
    coords[..., 1] = np.clip(coords[..., 1], 0, seg_volume.shape[1] - 1)
    coords[..., 2] = np.clip(coords[..., 2], 0, seg_volume.shape[2] - 1)
    return coords


def _apply_mask_to_volume(
    seg_volume: np.ndarray, mask_2d: np.ndarray, coords: np.ndarray, label_value: int
) -> None:
    """
    Apply a 2D mask onto the 3D segmentation volume using the provided voxel coords.
    Consolidates duplicates to avoid stripe artifacts and only writes the positive mask
    (other voxels remain unchanged).
    """
    flat_coords = coords.reshape(-1, 3)
    mask_flat = mask_2d.reshape(-1)

    unique_coords, inverse = np.unique(flat_coords, axis=0, return_inverse=True)
    voxel_mask = np.zeros(len(unique_coords), dtype=bool)
    np.logical_or.at(voxel_mask, inverse, mask_flat)

    positive_idx = np.nonzero(voxel_mask)[0]
    if positive_idx.size:
        zp, yp, xp = unique_coords[positive_idx].T
        seg_volume[zp, yp, xp] = label_value


def apply_otsu_on_slice(
    seg_volume: np.ndarray,
    ct_slice: np.ndarray,
    index_map: np.ndarray,
    label_value: int = 1,
) -> None:
    """
    Replace segmentation along the current plane with an Otsu mask.
    """
    thr = threshold_otsu(ct_slice)
    mask_2d = ct_slice >= thr
    coords = _slice_coords(index_map, seg_volume)
    _apply_mask_to_volume(seg_volume, mask_2d, coords, label_value)


def _flood_fill_mask(ct_slice: np.ndarray, seed: tuple[int, int], tolerance: float) -> np.ndarray:
    """
    Simple 4-connected flood fill on a 2D slice using an absolute intensity tolerance.
    """
    h, w = ct_slice.shape
    sy = int(np.clip(seed[0], 0, h - 1))
    sx = int(np.clip(seed[1], 0, w - 1))
    seed_val = float(ct_slice[sy, sx])
    visited = np.zeros((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    q.append((sy, sx))

    while q:
        y, x = q.pop()
        if visited[y, x]:
            continue
        visited[y, x] = True
        if abs(float(ct_slice[y, x]) - seed_val) <= tolerance:
            mask[y, x] = True
            if y > 0:
                q.append((y - 1, x))
            if y < h - 1:
                q.append((y + 1, x))
            if x > 0:
                q.append((y, x - 1))
            if x < w - 1:
                q.append((y, x + 1))
    return mask


def _remove_component_at(
    seg_volume: np.ndarray, seed_vox: tuple[int, int, int], label_value: int
) -> None:
    """
    Remove the connected component (6-connected) of label_value that contains seed_vox.
    Mutates seg_volume in place; other components are untouched.
    """
    z0, y0, x0 = seed_vox
    if (
        z0 < 0
        or y0 < 0
        or x0 < 0
        or z0 >= seg_volume.shape[0]
        or y0 >= seg_volume.shape[1]
        or x0 >= seg_volume.shape[2]
    ):
        return
    if seg_volume[z0, y0, x0] != label_value:
        return

    q: deque[tuple[int, int, int]] = deque()
    q.append((z0, y0, x0))
    seg_volume[z0, y0, x0] = 0  # mark visited/removed
    while q:
        z, y, x = q.pop()
        for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nz, ny, nx = z + dz, y + dy, x + dx
            if (
                0 <= nz < seg_volume.shape[0]
                and 0 <= ny < seg_volume.shape[1]
                and 0 <= nx < seg_volume.shape[2]
                and seg_volume[nz, ny, nx] == label_value
            ):
                seg_volume[nz, ny, nx] = 0
                q.append((nz, ny, nx))


def apply_flood_fill_on_slice(
    seg_volume: np.ndarray,
    ct_slice: np.ndarray,
    index_map: np.ndarray,
    seed_px: tuple[int, int] | None = None,
    tolerance: float = 30.0,
    label_value: int = 1,
) -> None:
    """
    Flood fill the current slice and write the result into the segmentation volume.
    """
    h, w = ct_slice.shape
    if seed_px is None:
        seed_px = (h // 2, w // 2)
    coords = _slice_coords(index_map, seg_volume)
    seed_vox = tuple(int(c) for c in coords[seed_px[0], seed_px[1]])
    _remove_component_at(seg_volume, seed_vox, label_value)
    mask_2d = _flood_fill_mask(ct_slice, seed_px, tolerance)
    # Fill tiny gaps introduced by voxel rounding to avoid striping on oblique planes.
    mask_2d = binary_closing(mask_2d, structure=np.ones((2, 2)))
    _apply_mask_to_volume(seg_volume, mask_2d, coords, label_value)
