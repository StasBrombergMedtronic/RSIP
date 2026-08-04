from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


class RandomInstanceCropSampler:
    """CPM-compatible fixed-grid/instance crop sampler.

    The original ``InstanceCrop`` builds all fixed-grid candidates, appends one
    candidate per instance, then gives positive and negative candidate groups
    their requested aggregate probability mass.  Sampling is with replacement.
    """

    def __init__(self, *, samples_per_case: int, positive_fraction: float,
                 crop_grid_overlap: Sequence[int], center_jitter_voxels: Sequence[int]):
        if samples_per_case <= 0:
            raise ValueError('samples_per_case must be positive.')
        if not 0 <= positive_fraction <= 1:
            raise ValueError('positive_fraction must be in [0, 1].')
        if len(crop_grid_overlap) != 3 or len(center_jitter_voxels) != 3:
            raise ValueError('crop_grid_overlap and center_jitter_voxels must have three values.')
        if any(value < 0 for value in (*crop_grid_overlap, *center_jitter_voxels)):
            raise ValueError('Instance sampling overlap and jitter must be non-negative.')
        self.samples_per_case = int(samples_per_case)
        self.positive_fraction = float(positive_fraction)
        self.crop_grid_overlap = tuple(int(value) for value in crop_grid_overlap)
        self.center_jitter_voxels = tuple(int(value) for value in center_jitter_voxels)

    def _grid_centers(self, image_shape: Sequence[int], patch_size: Sequence[int]) -> np.ndarray:
        axes = []
        for dim, patch, overlap in zip(image_shape, patch_size, self.crop_grid_overlap):
            stride = patch - overlap
            values = np.arange(0, dim - overlap, stride, dtype=np.float64) + patch / 2.0
            # Match InstanceCrop: retain the low-end grid and clip candidates at
            # the high end rather than adding an independently aligned endpoint.
            values = np.clip(values, a_min=None, a_max=dim - patch / 2.0)
            axes.append(values)
        return np.asarray(np.meshgrid(*axes, indexing='ij')).reshape(3, -1).T

    def _jitter(self, centers: np.ndarray) -> np.ndarray:
        if not any(self.center_jitter_voxels):
            return centers
        jitter = np.asarray([
            np.random.randint(-amount, amount) if amount else 0
            for amount in self.center_jitter_voxels
        ], dtype=np.float64)
        return centers + jitter

    @staticmethod
    def _contains_target(center: np.ndarray, boxes: torch.Tensor, patch_size: Sequence[int]) -> bool:
        if not boxes.numel():
            return False
        start = center - np.asarray(patch_size, dtype=np.float64) / 2.0
        box_centers = boxes[:, :3].detach().cpu().numpy() - start
        return bool(np.any(((box_centers >= 0) & (box_centers <= np.asarray(patch_size))).all(axis=1)))

    def sample_centers(self, image_shape: Sequence[int], patch_size: Sequence[int], boxes: torch.Tensor,
                       *, training: bool) -> list[torch.Tensor]:
        candidates = self._grid_centers(image_shape, patch_size)
        if boxes.numel():
            instance_centers = boxes[:, :3].detach().cpu().numpy().astype(np.float64, copy=True)
            if training:
                # Original CPM applies this first translation to appended
                # instance candidates only, before the common candidate jitter.
                instance_centers = np.asarray([self._jitter(center) for center in instance_centers])
            candidates = np.concatenate((candidates, instance_centers), axis=0)
        if not len(candidates):
            candidates = np.asarray([np.asarray(image_shape, dtype=np.float64) / 2.0])
        if training:
            candidates = np.asarray([self._jitter(center) for center in candidates])

        positive = np.asarray([
            self._contains_target(center, boxes, patch_size) for center in candidates
        ], dtype=bool)
        probabilities = np.zeros(len(candidates), dtype=np.float64)
        if positive.any():
            probabilities[positive] = self.positive_fraction / positive.sum()
        negative = ~positive
        if negative.any():
            probabilities[negative] = (1.0 - probabilities.sum()) / negative.sum()
        if probabilities.sum() <= 0:
            probabilities.fill(1.0 / len(probabilities))
        else:
            probabilities /= probabilities.sum()
        selected = np.random.choice(len(candidates), size=self.samples_per_case, p=probabilities)
        return [torch.as_tensor(candidates[index], dtype=torch.float32) for index in selected]

    def sample_center(self, image_shape: Sequence[int], patch_size: Sequence[int], boxes: torch.Tensor,
                      *, training: bool) -> torch.Tensor:
        """Compatibility helper for one-off callers."""
        return self.sample_centers(image_shape, patch_size, boxes, training=training)[0]
