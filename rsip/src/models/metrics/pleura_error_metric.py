from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .metric_base import Metric, MetricResult

TensorOrArray = Union[torch.Tensor, np.ndarray]


def _to_numpy(tensor: TensorOrArray) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    if isinstance(tensor, np.ndarray):
        return tensor
    raise TypeError(f'Unsupported tensor type: {type(tensor)}')


def _distance_summary(values: np.ndarray) -> Tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    return float(np.median(values)), float(values.max())


def _mean_distance(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def _histogram(values: np.ndarray, bins: int = 10) -> Dict[float, int]:
    if values.size == 0:
        return {}
    max_val = float(values.max())
    num_bins = bins if max_val > 0 else 1
    counts, edges = np.histogram(values, bins=num_bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {float(center): int(count) for center, count in zip(centers, counts)}


@dataclass(frozen=True)
class PleuraErrorResult(MetricResult):
    recall: float
    precision: float
    fn_median: float
    fn_mean: float
    fn_max: float
    fp_median: float
    fp_mean: float
    fp_max: float
    fn_hist: Dict[float, int] = field(default_factory=dict)
    fp_hist: Dict[float, int] = field(default_factory=dict)
    gt: Optional[np.ndarray] = field(default=None, repr=False)
    pred: Optional[np.ndarray] = field(default=None, repr=False)
    spacing: Optional[Tuple[float, float, float]] = None

    def to_serializable(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop('gt', None)
        payload.pop('pred', None)
        payload['gt_shape'] = tuple(
            self.gt.shape) if self.gt is not None else None
        payload['pred_shape'] = tuple(
            self.pred.shape) if self.pred is not None else None
        return payload


class PleuraErrorMetric(Metric[PleuraErrorResult]):
    def __init__(self, metric_name: str = 'pleura_metric') -> None:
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
        gt_distances: Optional[np.ndarray] = None,
        pred_distances: Optional[np.ndarray] = None,
        pleura_label: int = 1,
    ) -> PleuraErrorResult:
        """Compute FN/FP distance statistics between prediction and GT masks."""

        pred_np = _to_numpy(pred)
        gt_np = _to_numpy(gt)

        pred_bin = (pred_np == pleura_label)
        gt_bin = (gt_np == 1)
        spacing_tuple = tuple(float(s)
                              for s in spacing[:3]) if spacing is not None else None
        sampling = spacing_tuple

        false_negatives = gt_bin & ~pred_bin
        false_positives = ~gt_bin & pred_bin

        fn_distances = np.empty(0, dtype=np.float64)
        if np.any(false_negatives):
            if pred_distances is None:
                pred_distances = distance_transform_edt(
                    ~pred_bin, sampling=sampling)
            fn_distances = pred_distances[false_negatives]

        fp_distances = np.empty(0, dtype=np.float64)
        if np.any(false_positives):
            if gt_distances is None:
                gt_distances = distance_transform_edt(
                    ~gt_bin, sampling=sampling)
            fp_distances = gt_distances[false_positives]

        tp_count = int(np.count_nonzero(pred_bin & gt_bin))
        gt_positive_count = int(np.count_nonzero(gt_bin))
        pred_positive_count = int(np.count_nonzero(pred_bin))
        recall = float(tp_count / gt_positive_count) if gt_positive_count > 0 else 1.0

        precision = float(tp_count / pred_positive_count) if pred_positive_count > 0 else (
            1.0 if gt_positive_count == 0 else 0.0)

        fn_median, fn_max = _distance_summary(fn_distances)
        fp_median, fp_max = _distance_summary(fp_distances)

        fn_hist = _histogram(fn_distances)
        fp_hist = _histogram(fp_distances)

        return PleuraErrorResult(
            metric_name=self.name,
            recall=float(recall),
            precision=float(precision),
            fn_median=float(fn_median),
            fn_mean=_mean_distance(fn_distances),
            fn_max=float(fn_max),
            fp_median=float(fp_median),
            fp_mean=_mean_distance(fp_distances),
            fp_max=float(fp_max),
            fn_hist=fn_hist,
            fp_hist=fp_hist,
            gt=gt_bin,
            pred=pred_bin,
            spacing=spacing_tuple,
        )


__all__ = ['PleuraErrorMetric', 'PleuraErrorResult']
