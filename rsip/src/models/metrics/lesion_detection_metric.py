from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from rsip.src.utils.volumes.lesion_filtering import (
    DEFAULT_MIN_MAJOR_AXIS_MM,
    DEFAULT_MIN_MINOR_AXIS_MM,
    DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    LesionComponentMeasurement,
    keep_lesion_component,
    label_lesion_components,
)

from .metric_base import Metric, MetricResult

LESION_CLASS_LABEL = 1

TensorOrArray = Union[torch.Tensor, np.ndarray]


def _to_numpy(tensor: TensorOrArray) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    if isinstance(tensor, np.ndarray):
        return tensor
    raise TypeError(f'Unsupported tensor type: {type(tensor)}')


def _labels_overlapping_mask(labels: np.ndarray, mask: np.ndarray) -> set[int]:
    overlapping = labels[np.logical_and(labels > 0, mask)]
    if overlapping.size == 0:
        return set()
    return {int(label) for label in np.unique(overlapping).tolist()}


@dataclass(frozen=True)
class LesionMatch:
    gt_id: int
    pred_id: int
    dice: float


@dataclass(frozen=True)
class LesionDetectionResult(MetricResult):
    gt_lesions_total: int
    gt_lesions_evaluated: int
    pred_lesions_total: int
    pred_lesions_evaluated: int
    tp: int
    fn: int
    fp: int
    recall: float
    false_detections: int
    matches: List[LesionMatch] = field(default_factory=list)
    min_diameter_mm: float = DEFAULT_MIN_MAJOR_AXIS_MM
    min_minor_axis_mm: float = DEFAULT_MIN_MINOR_AXIS_MM
    minor_axis_volume_override_mm3: float = DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3
    dice_threshold: float = 0.5


class LesionDetectionMetric(Metric[LesionDetectionResult]):
    """Lesion detection metric using the same lesion eligibility rule as prepare and prediction."""

    def __init__(
        self,
        *,
        min_diameter_mm: float = DEFAULT_MIN_MAJOR_AXIS_MM,
        min_minor_axis_mm: float = DEFAULT_MIN_MINOR_AXIS_MM,
        minor_axis_volume_override_mm3: float = DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
        dice_threshold: float = 0.5,
        metric_name: str = 'lesion_metric',
    ) -> None:
        # Keep the historical constructor name for backward compatibility. It now
        # controls the minimum major-axis length used by the shared lesion filter.
        self.min_diameter_mm = float(min_diameter_mm)
        self.min_minor_axis_mm = float(min_minor_axis_mm)
        self.minor_axis_volume_override_mm3 = float(minor_axis_volume_override_mm3)
        self.dice_threshold = float(dice_threshold)
        self._metric_name = metric_name

    @property
    def name(self) -> str:
        return self._metric_name

    def evaluate(
        self,
        pred: TensorOrArray,
        gt: TensorOrArray,
        *,
        spacing: Optional[Sequence[float]] = None,
        ignore_pred_mask: Optional[TensorOrArray] = None,
    ) -> LesionDetectionResult:
        gt_np = _to_numpy(gt)
        pred_np = _to_numpy(pred)

        gt_bin = gt_np.astype(np.uint8)
        pred_bin = (pred_np == LESION_CLASS_LABEL).astype(np.uint8)

        ignore_mask_np: Optional[np.ndarray] = None
        if ignore_pred_mask is not None:
            ignore_mask_np = _to_numpy(ignore_pred_mask).astype(bool, copy=False)
            if ignore_mask_np.shape != pred_bin.shape:
                raise ValueError(
                    'ignore_pred_mask must have the same shape as the predicted lesion mask. '
                    f'Got {ignore_mask_np.shape} and {pred_bin.shape}.'
                )

        if spacing is None:
            spacing = (1.0, 1.0, 1.0)
        spacing = tuple(float(s) for s in spacing[:3])

        gt_labeled, gt_components = label_lesion_components(gt_bin, spacing=spacing)
        pred_labeled, pred_components = label_lesion_components(pred_bin, spacing=spacing)

        def filtered_components(components) -> Dict[int, LesionComponentMeasurement]:
            filtered: Dict[int, LesionComponentMeasurement] = {}
            for component in components:
                if not keep_lesion_component(
                        component,
                        min_major_axis_mm=self.min_diameter_mm,
                        min_minor_axis_mm=self.min_minor_axis_mm,
                        minor_axis_volume_override_mm3=self.minor_axis_volume_override_mm3):
                    continue
                filtered[component.label_id] = component
            return filtered

        gt_filtered = filtered_components(gt_components)
        pred_filtered = filtered_components(pred_components)

        ignored_pred_labels = (
            _labels_overlapping_mask(pred_labeled, ignore_mask_np)
            if ignore_mask_np is not None else set()
        )
        if ignored_pred_labels:
            pred_filtered = {
                label_id: component for label_id, component in pred_filtered.items()
                if label_id not in ignored_pred_labels
            }

        pred_total = sum(
            1 for component in pred_components
            if component.label_id not in ignored_pred_labels
        )

        candidates: List[Tuple[float, int, int]] = []
        if gt_filtered and pred_filtered:
            overlap_mask = np.logical_and(gt_labeled > 0, pred_labeled > 0)
            if np.any(overlap_mask):
                overlap_gt = gt_labeled[overlap_mask]
                overlap_pred = pred_labeled[overlap_mask]

                keep_gt_labels = np.fromiter(
                    gt_filtered.keys(), dtype=overlap_gt.dtype, count=len(gt_filtered))
                keep_pred_labels = np.fromiter(
                    pred_filtered.keys(), dtype=overlap_pred.dtype, count=len(pred_filtered))
                keep_mask = np.isin(overlap_gt, keep_gt_labels) & np.isin(overlap_pred, keep_pred_labels)

                if np.any(keep_mask):
                    overlap_gt = overlap_gt[keep_mask].astype(np.int64, copy=False)
                    overlap_pred = overlap_pred[keep_mask].astype(np.int64, copy=False)
                    pred_stride = int(pred_labeled.max()) + 1
                    pair_codes = overlap_gt * pred_stride + overlap_pred
                    unique_codes, intersections = np.unique(pair_codes, return_counts=True)

                    for pair_code, intersection in zip(unique_codes.tolist(), intersections.tolist()):
                        gi = int(pair_code // pred_stride)
                        pi = int(pair_code % pred_stride)
                        gsum = gt_filtered[gi].voxel_count
                        psum = pred_filtered[pi].voxel_count
                        denominator = gsum + psum
                        dice = 0.0 if denominator == 0 else 2.0 * float(intersection) / float(denominator)
                        if dice >= self.dice_threshold:
                            candidates.append((float(dice), gi, pi))

        candidates.sort(key=lambda x: x[0], reverse=True)
        matched_gt = set()
        matched_pred = set()
        matches: List[LesionMatch] = []
        for dice, gi, pi in candidates:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            matches.append(LesionMatch(
                gt_id=int(gi), pred_id=int(pi), dice=float(dice)))

        tp = len(matches)
        fn = len(gt_filtered) - tp
        fp = len(pred_filtered) - tp

        gt_total = len(gt_filtered)
        recall = 1.0 if gt_total == 0 else float(tp) / float(gt_total)

        return LesionDetectionResult(
            metric_name=self.name,
            gt_lesions_total=int(len(gt_components)),
            gt_lesions_evaluated=int(len(gt_filtered)),
            pred_lesions_total=int(pred_total),
            pred_lesions_evaluated=int(len(pred_filtered)),
            tp=int(tp),
            fn=int(fn),
            fp=int(fp),
            recall=float(recall),
            false_detections=int(fp),
            matches=matches,
            min_diameter_mm=self.min_diameter_mm,
            min_minor_axis_mm=self.min_minor_axis_mm,
            minor_axis_volume_override_mm3=self.minor_axis_volume_override_mm3,
            dice_threshold=self.dice_threshold,
        )


__all__ = ['LesionDetectionMetric', 'LesionDetectionResult', 'LesionMatch']
