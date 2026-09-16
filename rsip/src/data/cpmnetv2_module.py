from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence, Set

from lightning import LightningDataModule
import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import DataLoader, Dataset

from rsip.src.utils.case_lists import normalize_case_id
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.probabilistic import group_random_partition

from .keys import CONTEXT_IMG, DETECTION_BOXES, FILENAME, IMG, TRUE_SEG_INDICES
from .patterns import CASE_ID, CPM_TRAIN_BOXES_PATTERN, CPM_TRAIN_CONTEXT_IMG_PATTERN, CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, SERIES
from .prepared_cache import require_prepared_cache_kind


def crop_with_boxes(
    image: torch.Tensor,
    segmentation: torch.Tensor,
    boxes: torch.Tensor,
    start: Sequence[int],
    patch_size: Sequence[int],
    image_pad_value: float = -1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop/pad a case and translate box centers into crop coordinates."""
    start_t = torch.as_tensor(start, dtype=torch.long)
    size_t = torch.as_tensor(patch_size, dtype=torch.long)
    source_shape = torch.as_tensor(image.shape[-3:], dtype=torch.long)
    source_lo = start_t.clamp_min(0)
    source_hi = torch.minimum(start_t + size_t, source_shape)
    dest_lo = (source_lo - start_t).clamp_min(0)
    dest_hi = dest_lo + (source_hi - source_lo)

    cropped_image = image.new_full((image.shape[0], *patch_size), image_pad_value)
    cropped_seg = segmentation.new_zeros((segmentation.shape[0], *patch_size))
    source_slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(source_lo, source_hi))
    dest_slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(dest_lo, dest_hi))
    cropped_image[(slice(None), *dest_slices)] = image[(slice(None), *source_slices)]
    cropped_seg[(slice(None), *dest_slices)] = segmentation[(slice(None), *source_slices)]

    if boxes.numel() == 0:
        return cropped_image, cropped_seg, boxes.reshape(0, 7)
    shifted = boxes.clone()
    shifted[:, :3] -= start_t.to(shifted)
    lower = shifted[:, :3] - shifted[:, 3:6] / 2
    upper = shifted[:, :3] + shifted[:, 3:6] / 2
    intersection = (torch.minimum(upper, size_t.to(shifted)) - torch.maximum(lower, torch.zeros_like(lower))).clamp_min(0)
    visible_fraction = intersection.prod(dim=1) / shifted[:, 3:6].prod(dim=1).clamp_min(1e-6)
    return cropped_image, cropped_seg, shifted[visible_fraction >= 0.1]


def affine_augment_crop(
    image: torch.Tensor,
    segmentation: torch.Tensor,
    boxes: torch.Tensor,
    angles_degrees: Sequence[float],
    scale: Sequence[float] | float,
    image_pad_value: float = -1.0,
    source_center: Sequence[float] | torch.Tensor | None = None,
    output_shape: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one centered 3D affine and transform axis-aligned boxes with it."""
    angles = np.deg2rad(np.asarray(angles_degrees, dtype=np.float64))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rotations = (
        np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]),
        np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]),
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]),
    )
    scale_array = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,))
    # Original CPM changes output voxel spacing: values above one make objects smaller.
    forward = np.diag(1.0 / scale_array) @ (rotations[2] @ rotations[1] @ rotations[0])
    inverse = np.linalg.inv(forward)
    destination_shape = tuple(image.shape[-3:] if output_shape is None else output_shape)
    output_center = np.asarray(destination_shape, dtype=np.float64) / 2.0
    input_center = output_center if source_center is None else np.asarray(source_center, dtype=np.float64)
    offset = input_center - inverse @ output_center

    image_np = ndimage.affine_transform(
        image.squeeze(0).numpy(), inverse, offset=offset, output_shape=destination_shape,
        order=1, mode='constant', cval=image_pad_value)
    seg_np = ndimage.affine_transform(
        segmentation.squeeze(0).numpy(), inverse, offset=offset, output_shape=destination_shape,
        order=0, mode='constant', cval=0)
    if boxes.numel():
        transformed = boxes.clone()
        transformed[:, :3] = torch.from_numpy(
            (np.asarray(boxes[:, :3]) - input_center) @ forward.T + output_center).to(transformed)
        # The original CPM target remains a cube under rotation and changes only
        # with the independently sampled output spacing on each axis.
        transformed[:, 3:6] = boxes[:, 3:6] / transformed.new_tensor(scale_array)
        shape = transformed.new_tensor(destination_shape)
        transformed = transformed[((transformed[:, :3] >= 0) & (transformed[:, :3] <= shape)).all(1)]
    else:
        transformed = boxes
    return torch.from_numpy(image_np).unsqueeze(0).to(image), torch.from_numpy(seg_np).unsqueeze(0).to(segmentation), transformed


def flip_crop(
    image: torch.Tensor, segmentation: torch.Tensor, boxes: torch.Tensor, axes: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flip D/H/W axes and keep continuous box bounds aligned to the image grid."""
    if not axes:
        return image, segmentation, boxes
    tensor_axes = tuple(axis + 1 for axis in axes)
    transformed = boxes.clone()
    if transformed.numel():
        shape = transformed.new_tensor(image.shape[-3:])
        transformed[:, list(axes)] = shape[list(axes)] - 1 - transformed[:, list(axes)]
    return image.flip(tensor_axes), segmentation.flip(tensor_axes), transformed


def transpose_xy_crop(
    image: torch.Tensor, segmentation: torch.Tensor, boxes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transpose H/W, matching CPMNetV2's configured XY transpose."""
    transformed = boxes.clone()
    if transformed.numel():
        transformed[:, [1, 2]] = transformed[:, [2, 1]]
        transformed[:, [4, 5]] = transformed[:, [5, 4]]
    return image.transpose(-1, -2), segmentation.transpose(-1, -2), transformed


_CROP_CENTER = '_instance_crop_center'
_PATCH_SIZE = '_instance_patch_size'
_PAD_VALUE = '_instance_pad_value'
_CROPPED = '_instance_is_cropped'


def _ensure_instance_crop(sample: dict[str, Any]) -> None:
    if sample.get(_CROPPED):
        return
    start = torch.round(sample[_CROP_CENTER] - torch.tensor(sample[_PATCH_SIZE]) / 2).long()
    image, segmentation, boxes = crop_with_boxes(
        sample[IMG], sample[TRUE_SEG_INDICES], sample[DETECTION_BOXES], start,
        sample[_PATCH_SIZE], sample[_PAD_VALUE])
    sample.update({IMG: image, TRUE_SEG_INDICES: segmentation.long(), DETECTION_BOXES: boxes, _CROPPED: True})


def _crop_context_image(context_image: torch.Tensor, center: torch.Tensor, patch_size: Sequence[int],
                        context_patch_scale: Sequence[float], pad_value: float) -> torch.Tensor:
    """Crop a patch-size window from the precomputed context-resolution cache."""
    context_center = center / center.new_tensor(context_patch_scale)
    context_start = torch.round(context_center - torch.tensor(patch_size) / 2).long()
    context_crop, _, _ = crop_with_boxes(
        context_image, torch.zeros_like(context_image, dtype=torch.int64), torch.empty((0, 7)),
        context_start, patch_size, pad_value)
    return context_crop


def random_affine_crop(sample: dict[str, Any], *, rotation_degrees: Sequence[float],
                       scale_range: Sequence[float], rotation_probability: float,
                       scale_probability: float) -> None:
    """Create one crop with CPM's combined rotation/scale interpolation."""
    if not 0 <= rotation_probability <= 1 or not 0 <= scale_probability <= 1:
        raise ValueError('Instance affine probabilities must be in [0, 1].')
    angles = [
        random.uniform(-maximum, maximum) if random.random() < rotation_probability else 0.0
        for maximum in rotation_degrees
    ]
    scale = ([random.uniform(*scale_range) for _ in range(3)]
             if random.random() < scale_probability else (1.0, 1.0, 1.0))
    image, segmentation, boxes = affine_augment_crop(
        sample[IMG], sample[TRUE_SEG_INDICES], sample[DETECTION_BOXES], angles, scale,
        sample[_PAD_VALUE], source_center=sample[_CROP_CENTER], output_shape=sample[_PATCH_SIZE])
    sample.update({IMG: image, TRUE_SEG_INDICES: segmentation.long(), DETECTION_BOXES: boxes, _CROPPED: True})
    if CONTEXT_IMG in sample:
        context, _, _ = affine_augment_crop(
            sample[CONTEXT_IMG], torch.zeros_like(sample[CONTEXT_IMG], dtype=torch.int64),
            torch.empty((0, 7)), angles, scale, sample[_PAD_VALUE],
            source_center=torch.tensor(sample[_PATCH_SIZE]) / 2, output_shape=sample[_PATCH_SIZE])
        sample[CONTEXT_IMG] = context


def random_axis_flip(sample: dict[str, Any], *, axis_probability: float) -> None:
    _ensure_instance_crop(sample)
    axes = [axis for axis in range(3) if random.random() < axis_probability]
    image, segmentation, boxes = flip_crop(
        sample[IMG], sample[TRUE_SEG_INDICES], sample[DETECTION_BOXES], axes)
    sample.update({IMG: image, TRUE_SEG_INDICES: segmentation, DETECTION_BOXES: boxes})
    if CONTEXT_IMG in sample:
        sample[CONTEXT_IMG] = sample[CONTEXT_IMG].flip(tuple(axis + 1 for axis in axes))


def transpose_in_plane(sample: dict[str, Any]) -> None:
    _ensure_instance_crop(sample)
    image, segmentation, boxes = transpose_xy_crop(
        sample[IMG], sample[TRUE_SEG_INDICES], sample[DETECTION_BOXES])
    sample.update({IMG: image, TRUE_SEG_INDICES: segmentation, DETECTION_BOXES: boxes})
    if CONTEXT_IMG in sample:
        sample[CONTEXT_IMG] = sample[CONTEXT_IMG].transpose(-1, -2)


class CPMCaseCropDataset(Dataset):
    def __init__(self, samples: Sequence[Mapping[str, str]], patch_size: Sequence[int], sampler: Any,
                 image_pad_value: float, training: bool,
                 augmentations: Sequence[tuple[float, Any]] = (),
                 context_patch_scale: Sequence[float] | None = None):
        self.samples = list(samples)
        self.patch_size = tuple(patch_size)
        self.sampler = sampler
        self.image_pad_value = image_pad_value
        self.training = training
        self.augmentations = tuple(augmentations)
        self.context_patch_scale = (None if context_patch_scale is None
                                    else tuple(float(value) for value in context_patch_scale))

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_boxes(path: str) -> torch.Tensor:
        with open(path, 'rt') as fp:
            records = json.load(fp)['boxes']
        if not records:
            return torch.empty((0, 7), dtype=torch.float32)
        return torch.tensor([
            [*record['center_dhw'], *record['size_dhw'], record['class_index']]
            for record in records
        ], dtype=torch.float32)

    def __getitem__(self, index: int) -> Mapping[str, torch.Tensor]:
        sample = self.samples[index]
        # NPY keeps the case cache memory-mappable; crop_with_boxes then reads only the selected crop.
        image = torch.from_numpy(np.load(sample[IMG], mmap_mode='c')).unsqueeze(0)
        context_image = (torch.from_numpy(np.load(sample[CONTEXT_IMG], mmap_mode='c')).unsqueeze(0)
                         if self.context_patch_scale is not None else None)
        segmentation = torch.from_numpy(np.load(sample[TRUE_SEG_INDICES], mmap_mode='c')).unsqueeze(0)
        boxes = self._load_boxes(sample[DETECTION_BOXES])
        crops = []
        centers = self.sampler.sample_centers(image.shape[-3:], self.patch_size, boxes, training=self.training)
        for center in centers:
            if self.training:
                working = {
                    IMG: image, TRUE_SEG_INDICES: segmentation, DETECTION_BOXES: boxes,
                    _CROP_CENTER: center, _PATCH_SIZE: self.patch_size,
                    _PAD_VALUE: self.image_pad_value, _CROPPED: False,
                }
                if context_image is not None:
                    working[CONTEXT_IMG] = _crop_context_image(
                        context_image, center, self.patch_size, self.context_patch_scale, self.image_pad_value)
                for probability, augmentation in self.augmentations:
                    if random.random() < probability:
                        augmentation(working)
                _ensure_instance_crop(working)
                crop = (working[IMG], working[TRUE_SEG_INDICES].long(), working[DETECTION_BOXES],
                        working.get(CONTEXT_IMG))
            else:
                start = torch.round(center - torch.tensor(self.patch_size) / 2).long()
                crop = crop_with_boxes(image, segmentation, boxes, start, self.patch_size, self.image_pad_value)
                crop = (crop[0], crop[1].long(), crop[2],
                        None if context_image is None else _crop_context_image(
                            context_image, center, self.patch_size, self.context_patch_scale, self.image_pad_value))
            crops.append(crop)

        max_boxes = max((crop_boxes.shape[0] for _, _, crop_boxes, _ in crops), default=0)
        annotations = torch.full((len(crops), max(max_boxes, 1), 7), -1.0)
        for crop_index, (_, _, crop_boxes, _) in enumerate(crops):
            annotations[crop_index, :len(crop_boxes)] = crop_boxes
        result = {
            IMG: torch.stack([crop[0] for crop in crops]),
            TRUE_SEG_INDICES: torch.stack([crop[1] for crop in crops]).long(),
            DETECTION_BOXES: annotations,
            # Kept solely for ClearML debug-sample provenance.  CPM crops are
            # generated online, so this identifies the source case rather than
            # a static patch file.
            FILENAME: sample[IMG],
        }
        if context_image is not None:
            result[CONTEXT_IMG] = torch.stack([crop[3] for crop in crops])
        return result


def _single_case_collate(items: list[Mapping[str, torch.Tensor]]) -> Mapping[str, torch.Tensor]:
    return items[0]


class CPMNetV2DataModule(LightningDataModule):
    def __init__(self, source_directory: str, data_parameters: Mapping[str, Any], *, patch_size: Sequence[int],
                 instance_sampler: Any, augmentations: Sequence[tuple[float, Any]],
                 image_pad_value: float, num_workers: int,
                 train_ratio: float, max_num_train_cases: int | None,
                 training_cases: Set[str], validation_cases: Set[str], forbidden_case_ids: Set[str],
                 use_context_patch: bool = False):
        super().__init__()
        self._manager = DataManager().add_src(
            source_directory,
            ((CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_CONTEXT_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, CPM_TRAIN_BOXES_PATTERN)
             if use_context_patch else
             (CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, CPM_TRAIN_BOXES_PATTERN)),
            data_parameters,
        )
        self.context_patch_scale = (
            data_parameters.get('context_patch_scale') if use_context_patch else None)
        self.patch_size = tuple(patch_size)
        self.instance_sampler = instance_sampler
        self.augmentations = tuple(augmentations)
        self.num_workers = num_workers
        self.image_pad_value = image_pad_value
        self.train_ratio = train_ratio
        self.max_num_train_cases = max_num_train_cases
        self.training_cases = training_cases
        self.validation_cases = validation_cases
        self.forbidden_case_ids = {normalize_case_id(value) for value in forbidden_case_ids}

    def setup(self, stage: str) -> None:
        require_prepared_cache_kind(self._manager.src_directories[0], 'detection-based')
        records = self._manager.discover_src_paths()
        leaked = {attrs[CASE_ID] for attrs, _ in records if normalize_case_id(attrs[CASE_ID]) in self.forbidden_case_ids}
        if leaked:
            raise ValueError(f'Test cases found inside the prepared CPMNetV2 cache: {sorted(leaked)}')
        split = group_random_partition([attrs[CASE_ID] for attrs, _ in records], self.train_ratio, seed=42)
        training_samples, validation_samples = [], []
        for (attrs, filenames), is_training in zip(records, split):
            keys = ((IMG, CONTEXT_IMG, TRUE_SEG_INDICES, DETECTION_BOXES)
                    if self.context_patch_scale is not None
                    else (IMG, TRUE_SEG_INDICES, DETECTION_BOXES))
            sample = dict(zip(keys, filenames))
            if attrs[SERIES] == 'phantom':
                is_training = True
            if is_training:
                if self.max_num_train_cases is not None and len(self.training_cases) >= self.max_num_train_cases and attrs[CASE_ID] not in self.training_cases:
                    continue
                training_samples.append(sample)
                self.training_cases.add(attrs[CASE_ID])
            else:
                validation_samples.append(sample)
                self.validation_cases.add(attrs[CASE_ID])
        self.training_dataset = CPMCaseCropDataset(
            training_samples, self.patch_size, self.instance_sampler, self.image_pad_value,
            training=True, augmentations=self.augmentations,
            context_patch_scale=self.context_patch_scale)
        self.validation_dataset = CPMCaseCropDataset(
            validation_samples, self.patch_size, self.instance_sampler,
            self.image_pad_value, training=False,
            context_patch_scale=self.context_patch_scale)

    def _loader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(dataset, batch_size=1, shuffle=shuffle, collate_fn=_single_case_collate,
                          num_workers=self.num_workers, persistent_workers=False)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.training_dataset, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.validation_dataset, False)
