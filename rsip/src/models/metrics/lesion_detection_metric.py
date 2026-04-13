from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from rsip.src.utils.volumes.lesion_filtering import (
    DEFAULT_MIN_MAJOR_AXIS_MM,
    DEFAULT_MIN_MINOR_AXIS_MM,
    DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    keep_lesion_component,
    label_lesion_components,
)

from .metric_base import Metric, MetricResult

LESION_CLASS_LABEL = 4

TensorOrArray = Union[torch.Tensor, np.ndarray]


def _to_numpy(tensor: TensorOrArray) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    if isinstance(tensor, np.ndarray):
        return tensor
    raise TypeError(f'Unsupported tensor type: {type(tensor)}')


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
    ) -> LesionDetectionResult:
        gt_np = _to_numpy(gt)
        pred_np = _to_numpy(pred)

        gt_bin = gt_np.astype(np.uint8)
        pred_bin = (pred_np == LESION_CLASS_LABEL).astype(np.uint8)

        if spacing is None:
            spacing = (1.0, 1.0, 1.0)
        spacing = tuple(float(s) for s in spacing[:3])

        gt_labeled, gt_components = label_lesion_components(gt_bin, spacing=spacing)
        pred_labeled, pred_components = label_lesion_components(pred_bin, spacing=spacing)

        def filtered_components(labeled: np.ndarray, components) -> Dict[int, Dict[str, np.ndarray]]:
            filtered: Dict[int, Dict[str, np.ndarray]] = {}
            for component in components:
                if not keep_lesion_component(
                        component,
                        min_major_axis_mm=self.min_diameter_mm,
                        min_minor_axis_mm=self.min_minor_axis_mm,
                        minor_axis_volume_override_mm3=self.minor_axis_volume_override_mm3):
                    continue
                filtered[component.label_id] = {
                    'mask': labeled == component.label_id,
                    'major_axis_mm': component.major_axis_mm,
                    'minor_axis_mm': component.minor_axis_mm,
                    'volume_mm3': component.volume_mm3,
                    'voxel_count': component.voxel_count,
                }
            return filtered

        gt_filtered = filtered_components(gt_labeled, gt_components)
        pred_filtered = filtered_components(pred_labeled, pred_components)

        candidates: List[Tuple[float, int, int]] = []
        for gi, g in gt_filtered.items():
            gmask = g['mask']
            for pi, p in pred_filtered.items():
                pmask = p['mask']
                inter = np.logical_and(gmask, pmask).sum()
                gsum = gmask.sum()
                psum = pmask.sum()
                dice = 0.0 if (gsum + psum) == 0 else 2.0 * \
                    inter / float(gsum + psum)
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
            pred_lesions_total=int(len(pred_components)),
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
