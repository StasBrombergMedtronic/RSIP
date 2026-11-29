from typing import ClassVar, Union, Optional

from evo.constants import N_A
from evo.common.base_eval_result import BaseEvalResult
from evo.lesion_detection.benchmark.lesion_pair_metrics import LesionPairMetrics


class LesionDetEvalResult(BaseEvalResult):
    """
    Evaluation result for lesion detection at case level.
    
    lesion_pair_metrics is a list of dicts containing voxel-level metrics 
    for each predicted-ground truth lesion pair with keys:
        pred_lesion_label, gt_lesion_label, iou, dice,
        voxel_precision, voxel_recall, voxel_fpr, voxel_fnr,
        tp_voxels, fp_voxels, fn_voxels, size_pred, size_gt
    """
    _json_only_fields: ClassVar[set[str]] = {"lesion_pair_metrics"}

    pretty_names: ClassVar[dict[str, str]] = {"case_id": "case_id",
                                              "overall_coverage": "overall_coverage[%]",
                                              "num_gt": "num_gt",
                                              "num_pred": "num_pred",
                                              "tp": "tp",
                                              "fp": "fp",
                                              "fn": "fn",
                                              "recall": "recall",
                                              "precision": "precision",
                                              "fpr": "fpr",
                                              "fnr": "fnr",
                                              "f1": "f1",
                                              "dice_mean": "dice_mean",
                                              "dice_max": "dice_max",
                                              "dice_mean_above_thr": "dice_mean_>=0.5",
                                              "dice_max_above_thr": "dice_max_>=0.5",
                                              "pct_iou_ge_070": "pct_iou>=0.70[%]"}

    case_id: str
    overall_coverage: Union[float, str] = N_A
    num_gt: Union[int, str] = N_A
    num_pred: Union[int, str] = N_A
    tp: Union[int, str] = N_A
    fp: Union[int, str] = N_A
    fn: Union[int, str] = N_A
    recall: Union[float, str] = N_A
    precision: Union[float, str] = N_A
    fpr: Union[float, str] = N_A
    fnr: Union[float, str] = N_A
    f1: Union[float, str] = N_A
    dice_mean: Union[float, str] = N_A
    dice_max: Union[float, str] = N_A
    dice_mean_above_thr: Union[float, str] = N_A
    dice_max_above_thr: Union[float, str] = N_A
    pct_iou_ge_070: Union[float, str] = N_A
    lesion_pair_metrics: Optional[list[LesionPairMetrics]] = None

    @classmethod
    def fields(cls) -> list[str]:
        """Return fields for CSV output (excludes large list fields like lesion_pair_metrics)."""
        return [f for f in cls.model_fields.keys() if f not in cls._json_only_fields]
