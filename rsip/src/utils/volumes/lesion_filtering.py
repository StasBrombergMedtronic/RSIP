from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import find_objects, generate_binary_structure, label as ndi_label


DEFAULT_MIN_MAJOR_AXIS_MM = 3.0
DEFAULT_MIN_MINOR_AXIS_MM = 2.0
DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3 = 10.0


@dataclass(frozen=True)
class LesionComponentMeasurement:
    """Physical measurements for one connected lesion component."""

    label_id: int
    voxel_count: int
    major_axis_mm: float
    minor_axis_mm: float
    volume_mm3: float


def measure_lesion_component(
        *,
        label_id: int,
        voxel_count: int,
        axis_lengths_mm: Sequence[float],
        voxel_volume_mm3: float) -> LesionComponentMeasurement:
    """Measure one component from its bounding-box axis lengths."""
    lengths = np.asarray(axis_lengths_mm, dtype=np.float64)
    if lengths.size == 0:
        return LesionComponentMeasurement(int(label_id), 0, 0.0, 0.0, 0.0)

    major_axis_mm = _coerce_length(lengths.max())
    minor_axis_mm = _coerce_length(lengths.min())
    if minor_axis_mm > major_axis_mm:
        major_axis_mm, minor_axis_mm = minor_axis_mm, major_axis_mm
    return LesionComponentMeasurement(
        label_id=int(label_id),
        voxel_count=int(voxel_count),
        major_axis_mm=major_axis_mm,
        minor_axis_mm=minor_axis_mm,
        volume_mm3=float(voxel_count) * float(voxel_volume_mm3),
    )


def keep_lesion_component(
        component: LesionComponentMeasurement,
        *,
        min_major_axis_mm: float = DEFAULT_MIN_MAJOR_AXIS_MM,
        min_minor_axis_mm: float = DEFAULT_MIN_MINOR_AXIS_MM,
        minor_axis_volume_override_mm3: float = DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3) -> bool:
    """Return whether a lesion component satisfies the shared eligibility rule."""
    if component.major_axis_mm < float(min_major_axis_mm):
        return False

    if component.minor_axis_mm >= float(min_minor_axis_mm):
        return True

    return component.volume_mm3 > float(minor_axis_volume_override_mm3)


def label_lesion_components(
        mask: np.ndarray,
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
        *,
        connectivity: int = 1) -> tuple[np.ndarray, list[LesionComponentMeasurement]]:
    """Label a binary lesion mask and measure each connected component in physical units."""
    mask_3d = _as_3d_mask(mask)
    structure = generate_binary_structure(mask_3d.ndim, connectivity)
    labeled, _ = ndi_label(mask_3d, structure=structure)

    if int(labeled.max()) == 0:
        return labeled.astype(np.int32, copy=False), []

    spacing_xyz = _normalize_spacing(spacing)
    voxel_volume_mm3 = float(np.prod(spacing_xyz))
    components: list[LesionComponentMeasurement] = []

    for label_id, component_slice in enumerate(find_objects(labeled), start=1):
        if component_slice is None:
            continue

        component_mask = labeled[component_slice] == label_id
        voxel_count = int(np.count_nonzero(component_mask))
        lengths_vox = np.asarray(
            [(axis_slice.stop or 0) - (axis_slice.start or 0) for axis_slice in component_slice],
            dtype=np.float64,
        )
        axis_lengths_mm = np.asarray(lengths_vox * np.asarray(spacing_xyz, dtype=np.float64), dtype=np.float64)
        components.append(measure_lesion_component(
            label_id=label_id,
            voxel_count=voxel_count,
            axis_lengths_mm=axis_lengths_mm,
            voxel_volume_mm3=voxel_volume_mm3,
        ))

    return labeled.astype(np.int32, copy=False), components


def filter_lesion_mask(
        mask: np.ndarray,
        spacing: Sequence[float] = (1.0, 1.0, 1.0),
        *,
        connectivity: int = 1,
        min_major_axis_mm: float = DEFAULT_MIN_MAJOR_AXIS_MM,
        min_minor_axis_mm: float = DEFAULT_MIN_MINOR_AXIS_MM,
        minor_axis_volume_override_mm3: float = DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3) -> np.ndarray:
    """Keep only lesion connected components that satisfy the shared size rule."""
    labeled, components = label_lesion_components(mask, spacing=spacing, connectivity=connectivity)
    keep_labels = [
        component.label_id
        for component in components
        if keep_lesion_component(
            component,
            min_major_axis_mm=min_major_axis_mm,
            min_minor_axis_mm=min_minor_axis_mm,
            minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
        )
    ]

    if not keep_labels:
        return np.zeros_like(_as_3d_mask(mask), dtype=bool)

    keep_labels_np = np.asarray(keep_labels, dtype=labeled.dtype)
    return np.isin(labeled, keep_labels_np)


def _as_3d_mask(mask: np.ndarray) -> np.ndarray:
    mask_np = np.asarray(mask).astype(bool, copy=False)
    if mask_np.ndim == 4 and mask_np.shape[0] == 1:
        mask_np = mask_np[0]
    if mask_np.ndim != 3:
        raise ValueError(f'Expected a 3D lesion mask or [1, z, y, x] tensor, got shape {mask_np.shape}.')
    return mask_np


def _normalize_spacing(spacing: Sequence[float]) -> tuple[float, float, float]:
    spacing_xyz = tuple(float(value) for value in spacing[:3])
    if len(spacing_xyz) != 3:
        raise ValueError(f'Expected three spacing values, got {spacing}.')
    return spacing_xyz


def _coerce_length(value: float) -> float:
    length = float(value) if value is not None else 0.0
    if not np.isfinite(length):
        return 0.0
    return max(length, 0.0)


__all__ = [
    'DEFAULT_MIN_MAJOR_AXIS_MM',
    'DEFAULT_MIN_MINOR_AXIS_MM',
    'DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3',
    'LesionComponentMeasurement',
    'measure_lesion_component',
    'keep_lesion_component',
    'label_lesion_components',
    'filter_lesion_mask',
]
