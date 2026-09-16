from __future__ import annotations

from typing import Optional, Sequence

import torch

from rsip.src.data import AFFINE, IMG, PRED_SEG_INDICES
from .postprocessing import extract_processed_lung_mask
from .typings import PipelineSample


class LungBboxPlanner:
    def __init__(self, device: str, *, enabled: bool) -> None:
        self._device, self._enabled = device, enabled

    def derive_from_main(self, main_indices, main_segmentation_fnames, preprocessed_sample, *, binary_mode):
        if not self._enabled:
            return None, None
        mask = extract_processed_lung_mask(
            PipelineSample(volumes={IMG: preprocessed_sample[IMG], PRED_SEG_INDICES: main_indices},
                           affine=preprocessed_sample[AFFINE]),
            main_segmentation_fnames, binary_mode=binary_mode, device=self._device)
        return (None, None) if mask is None else (self._extract_bbox_slices_from_mask(mask), mask)

    @staticmethod
    def _extract_bbox_slices_from_mask(mask):
        mask = mask.squeeze(0).bool()
        if not mask.any():
            return None
        coords = torch.nonzero(mask)
        return tuple(slice(int(low), int(high) + 1) for low, high in zip(
            coords.min(dim=0).values.tolist(), coords.max(dim=0).values.tolist()))


class ModelOutputMerger:
    """Merge label maps into one stable, label-name based output space.

    The main-model labels establish the initial schema.  Additional labels are
    registered during pipeline setup, never while processing a case.
    """

    def __init__(self, main_model_labels: Sequence[str] = ()) -> None:
        self._labels = list(main_model_labels)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._labels)

    def register_labels(self, labels: Sequence[str]) -> None:
        for label in labels:
            if label not in self._labels:
                self._labels.append(label)

    @staticmethod
    def _is_lesion_label(label: str) -> bool:
        return 'lesion' in label.lower()

    def label_id(self, label: str) -> Optional[int]:
        normalized = label.lower()
        # Prefer an exact (case-insensitive) label match.  The fallback keeps
        # semantic lookups such as ``label_id('lesion')`` compatible with
        # filename-style labels, e.g. ``lesion_seg.nii.gz``.
        for index, candidate in enumerate(self._labels, start=1):
            if candidate.lower() == normalized:
                return index
        return next((index for index, candidate in enumerate(self._labels, start=1)
                     if normalized in candidate.lower()), None)

    def merge(self, combined_indices: Optional[torch.Tensor], *args, **kwargs):
        """Merge local labels.  Background clears only this model's labels in ROI."""
        # Transitional compatibility for the deprecated implementation.  The
        # active pipeline uses the four-argument, label-only form below.
        if len(args) >= 5:
            from .deprecated.multi_model_prediction_merge import ModelOutputMerger as LegacyMerger
            return LegacyMerger().merge(combined_indices, *args, **kwargs)
        if len(args) not in (2, 3):
            raise TypeError('merge expects (combined, indices, labels, [roi]).')
        model_indices, model_labels = args[:2]
        roi = args[2] if len(args) == 3 else kwargs.pop('roi', None)
        if kwargs:
            raise TypeError(f'Unexpected merge arguments: {tuple(kwargs)}')
        if combined_indices is None:
            result = torch.zeros_like(model_indices)
        else:
            result = combined_indices.clone()
        if roi is None:
            roi = torch.ones_like(model_indices, dtype=torch.bool)
        roi = roi.bool()
        if roi.shape != model_indices.shape:
            raise ValueError('ROI and model prediction must have the same shape.')

        # A lesion is accumulated and applied by SegmentationPipeline after all
        # models, where it deliberately wins over every other label.
        for local_id, label in enumerate(model_labels, start=1):
            if self._is_lesion_label(label):
                continue
            global_id = self.label_id(label)
            if global_id is None:
                raise ValueError(f'Label {label!r} was not registered before inference.')
            result[(result == global_id) & roi] = 0
            result[(model_indices == local_id) & roi] = global_id
        return result

    def lesion_mask(self, model_indices: torch.Tensor, model_labels: Sequence[str]) -> torch.Tensor:
        lesion_id = next((index for index, label in enumerate(model_labels, start=1)
                          if self._is_lesion_label(label)), None)
        return (torch.zeros_like(model_indices, dtype=torch.bool)
                if lesion_id is None else model_indices.eq(lesion_id))


__all__ = ['LungBboxPlanner', 'ModelOutputMerger']
