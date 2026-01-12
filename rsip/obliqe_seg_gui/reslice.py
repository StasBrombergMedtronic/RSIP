from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class SlicePlane:
    image: np.ndarray
    mask: np.ndarray
    index_map: np.ndarray  # (H, W, 3) z,y,x indices used for sampling
    center: np.ndarray
    normal: np.ndarray
    spacing: float
    basis_u: np.ndarray
    basis_v: np.ndarray

    def voxel_at(self, row: float, col: float) -> Tuple[int, int, int]:
        coords = self.index_map[int(row), int(col)]
        return tuple(int(c) for c in np.rint(coords))


def _orthonormal_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=float)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-6:
        n = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        n = n / n_norm
    # Pick an arbitrary vector that is not parallel to n
    if abs(n[0]) < 0.9:
        s = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        s = np.array([0.0, 1.0, 0.0], dtype=float)
    u = np.cross(n, s)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return n, u, v


def reslice_plane(
    volume: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
    size: int = 192,
    spacing: float = 1.0,
    order: int = 1,
) -> SlicePlane:
    """
    Sample an oblique plane from a 3D volume.

    volume: ndarray[z, y, x]
    center: xyz index in voxel coordinates
    normal: vector pointing from parent -> current
    """
    center = np.asarray(center, dtype=float)
    n, u, v = _orthonormal_basis(normal)

    half = (size - 1) / 2.0
    grid_r = np.linspace(-half, half, size) * spacing
    grid_c = np.linspace(-half, half, size) * spacing
    cols, rows = np.meshgrid(grid_c, grid_r)

    coords = center[None, None, :] + np.stack(
        [
            n[0] * 0 + u[0] * cols + v[0] * rows,
            n[1] * 0 + u[1] * cols + v[1] * rows,
            n[2] * 0 + u[2] * cols + v[2] * rows,
        ],
        axis=-1,
    )

    zc = np.clip(coords[..., 0], 0, volume.shape[0] - 1)
    yc = np.clip(coords[..., 1], 0, volume.shape[1] - 1)
    xc = np.clip(coords[..., 2], 0, volume.shape[2] - 1)

    sample = map_coordinates(
        volume, [zc, yc, xc], order=order, mode='nearest', prefilter=order > 0
    )
    return SlicePlane(
        image=sample,
        mask=(sample > 0).astype(np.uint8),
        index_map=np.stack([zc, yc, xc], axis=-1),
        center=center,
        normal=n,
        spacing=spacing,
        basis_u=u,
        basis_v=v,
    )

