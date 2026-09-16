from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage


class LungMaskedWindowPreprocessor:
    """Crop to a lung ROI and continuously scale a configured HU window."""

    def __init__(self, *, lung_mask_filename: str, hu_min: float, hu_max: float,
                 lung_margin_voxels: int, lung_dilation_iterations: int,
                 outside_value: float = -1.0, pad_value: float = -1.0,
                 mask_outside_lung: bool = False):
        if hu_max <= hu_min:
            raise ValueError('hu_max must be larger than hu_min.')
        if lung_margin_voxels < 0 or lung_dilation_iterations < 0:
            raise ValueError('Lung margin and dilation must be non-negative.')
        self.lung_mask_filename = lung_mask_filename
        self.hu_min = float(hu_min)
        self.hu_max = float(hu_max)
        self.lung_margin_voxels = int(lung_margin_voxels)
        self.lung_dilation_iterations = int(lung_dilation_iterations)
        self.outside_value = float(outside_value)
        self.pad_value = float(pad_value)
        self.mask_outside_lung = bool(mask_outside_lung)

    @property
    def required_filenames(self) -> tuple[str, ...]:
        return (self.lung_mask_filename,)

    def dilate_roi(self, lung_mask: np.ndarray | None) -> np.ndarray | None:
        if lung_mask is None or not self.lung_dilation_iterations:
            return lung_mask
        return ndimage.binary_dilation(
            lung_mask.astype(bool), iterations=self.lung_dilation_iterations)

    def crop(self, image: np.ndarray, lung_mask: np.ndarray | None, affine: np.ndarray,
             ) -> tuple[np.ndarray, np.ndarray, tuple[slice, slice, slice]]:
        full_slices = tuple(slice(0, size) for size in image.shape)
        if lung_mask is None or not lung_mask.any():
            return image, np.asarray(affine), full_slices
        coords = np.argwhere(lung_mask)
        lower = np.maximum(coords.min(axis=0) - self.lung_margin_voxels, 0)
        # ``max`` is an included voxel index while slice stops are exclusive.
        upper = np.minimum(coords.max(axis=0) + 1 + self.lung_margin_voxels, image.shape)
        slices = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
        cropped_affine = np.asarray(affine).copy()
        cropped_affine[:3, 3] += cropped_affine[:3, :3] @ lower
        return image[slices], cropped_affine, slices

    def preprocess(self, image: np.ndarray, lung_mask: np.ndarray | None) -> np.ndarray:
        image = np.asarray(image, dtype=np.float32)
        scaled = np.clip(image, self.hu_min, self.hu_max)
        scaled = (scaled - self.hu_min) / (self.hu_max - self.hu_min)
        scaled = 2.0 * scaled - 1.0
        if self.mask_outside_lung and lung_mask is not None:
            scaled[~lung_mask.astype(bool)] = self.outside_value
        return scaled.astype(np.float32)
