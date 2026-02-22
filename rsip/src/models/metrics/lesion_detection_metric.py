from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.ndimage import label as ndi_label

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
    min_diameter_mm: float = 3.0
    min_minor_axis_mm: float = 0.0
    dice_threshold: float = 0.5


class LesionDetectionMetric(Metric[LesionDetectionResult]):
    def __init__(
        self,
        *,
        min_diameter_mm: float = 3.0,
        min_minor_axis_mm: float = 0.0,
        dice_threshold: float = 0.5,
        metric_name: str = 'lesion_metric',
    ) -> None:
        self.min_diameter_mm = float(min_diameter_mm)
        self.min_minor_axis_mm = float(min_minor_axis_mm)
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

        gt_labeled, gt_count = ndi_label(gt_bin)
        pred_labeled, pred_count = ndi_label(pred_bin)

        def extract_components(labeled: np.ndarray, count: int) -> Dict[int, Dict[str, np.ndarray]]:
            comps: Dict[int, Dict[str, np.ndarray]] = {}
            for i in range(1, count + 1):
                mask = labeled == i
                if not mask.any():
                    continue
                coords = np.array(np.where(mask))
                mins = coords.min(axis=1)
                maxs = coords.max(axis=1)
                lengths_vox = (maxs - mins + 1).astype(float)
                lengths_mm = lengths_vox * np.array(spacing)
                diameter = float(lengths_mm.max())
                minor_axis = float(lengths_mm.min())
                comps[i] = {
                    'mask': mask,
                    'diameter_mm': diameter,
                    'minor_axis_mm': minor_axis,
                    'voxel_count': int(mask.sum()),
                }
            return comps

        gt_comps = extract_components(gt_labeled, gt_count)
        pred_comps = extract_components(pred_labeled, pred_count)

        gt_filtered = {
            i: v for i, v in gt_comps.items() 
            if v['diameter_mm'] >= self.min_diameter_mm and v['minor_axis_mm'] >= self.min_minor_axis_mm
        }
        pred_filtered = {
            i: v for i, v in pred_comps.items() 
            if v['diameter_mm'] >= self.min_diameter_mm and v['minor_axis_mm'] >= self.min_minor_axis_mm
        }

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
            gt_lesions_total=int(len(gt_comps)),
            gt_lesions_evaluated=int(len(gt_filtered)),
            pred_lesions_total=int(len(pred_comps)),
            pred_lesions_evaluated=int(len(pred_filtered)),
            tp=int(tp),
            fn=int(fn),
            fp=int(fp),
            recall=float(recall),
            false_detections=int(fp),
            matches=matches,
            min_diameter_mm=self.min_diameter_mm,
            min_minor_axis_mm=self.min_minor_axis_mm,
            dice_threshold=self.dice_threshold,
        )


__all__ = ['LesionDetectionMetric', 'LesionDetectionResult', 'LesionMatch']
