from typing import ClassVar, List, Optional, Union

from evo.constants import N_A
from evo.common.base_eval_result import BaseEvalResult


class VesselSegEvalResult(BaseEvalResult):
    """Evaluation result for blood vessel segmentation at case level."""
    _json_only_fields: ClassVar[set[str]] = {"fp_cc_sizes", "fn_cc_sizes"}

    pretty_names: ClassVar[dict[str, str]] = {"case_id": "case_id",
                                              "overall_coverage": "overall_coverage[%]",
                                              "recall": "recall",
                                              "precision": "precision",
                                              "dice": "dice",
                                              "fp_max_dist": "fp_max_dist[voxels]",
                                              "fp_mean_dist": "fp_mean_dist[voxels]",
                                              "fp_95_dist": "fp_95_dist[voxels]",
                                              "fp_99_dist": "fp_99_dist[voxels]",
                                              "fp_std_dist": "fp_std_dist[voxels]",
                                              "fn_max_dist": "fn_max_dist[voxels]",
                                              "fn_mean_dist": "fn_mean_dist[voxels]",
                                              "fn_95_dist": "fn_95_dist[voxels]",
                                              "fn_99_dist": "fn_99_dist[voxels]",
                                              "fn_std_dist": "fn_std_dist[voxels]",
                                              "fp_max_dist_mm": "fp_max_dist[mm]",
                                              "fp_mean_dist_mm": "fp_mean_dist[mm]",
                                              "fp_95_dist_mm": "fp_95_dist[mm]",
                                              "fp_99_dist_mm": "fp_99_dist[mm]",
                                              "fp_std_dist_mm": "fp_std_dist[mm]",
                                              "fn_max_dist_mm": "fn_max_dist[mm]",
                                              "fn_mean_dist_mm": "fn_mean_dist[mm]",
                                              "fn_95_dist_mm": "fn_95_dist[mm]",
                                              "fn_99_dist_mm": "fn_99_dist[mm]",
                                              "fn_std_dist_mm": "fn_std_dist[mm]",
                                              "fp_cc_count": "fp_cc_count",
                                              "fp_cc_count_above_thresh": "fp_cc_count(diam>5)",
                                              "fp_mean_cc_diameter": "fp_mean_cc_diameter[voxels](diam>5)",
                                              "fp_max_cc_diameter": "fp_max_cc_diameter[voxels](diam>5)",
                                              "fn_cc_count": "fn_cc_count",
                                              "fn_cc_count_above_thresh": "fn_cc_count(diam>5)",
                                              "fn_mean_cc_diameter": "fn_mean_cc_diameter[voxels](diam>5)",
                                              "fn_max_cc_diameter": "fn_max_cc_diameter[voxels](diam>5)",
                                              "num_gt_ccs": "num_gt_ccs",
                                              "num_pred_ccs": "num_pred_ccs",
                                              "mean_pair_iou": "mean_pair_iou",
                                              "mean_pair_recall": "mean_pair_recall",
                                              "mean_overlapping_pred_ccs_per_gt": "mean_overlapping_pred_ccs_per_gt(diam>5,nonzero)",
                                              "max_overlapping_pred_ccs_per_gt": "max_overlapping_pred_ccs_per_gt(diam>5,nonzero)",
                                              "mean_overlapping_gt_ccs_per_pred": "mean_overlapping_gt_ccs_per_pred(diam>5,nonzero)",
                                              "max_overlapping_gt_ccs_per_pred": "max_overlapping_gt_ccs_per_pred(diam>5,nonzero)"}

    case_id: str
    overall_coverage: Union[float, str] = N_A
    recall: Union[float, str] = N_A
    precision: Union[float, str] = N_A
    dice: Union[float, str] = N_A
    fp_max_dist: Union[float, str] = N_A
    fp_mean_dist: Union[float, str] = N_A
    fp_95_dist: Union[float, str] = N_A
    fp_99_dist: Union[float, str] = N_A
    fp_std_dist: Union[float, str] = N_A
    fn_max_dist: Union[float, str] = N_A
    fn_mean_dist: Union[float, str] = N_A
    fn_95_dist: Union[float, str] = N_A
    fn_99_dist: Union[float, str] = N_A
    fn_std_dist: Union[float, str] = N_A
    fp_max_dist_mm: Union[float, str] = N_A
    fp_mean_dist_mm: Union[float, str] = N_A
    fp_95_dist_mm: Union[float, str] = N_A
    fp_99_dist_mm: Union[float, str] = N_A
    fp_std_dist_mm: Union[float, str] = N_A
    fn_max_dist_mm: Union[float, str] = N_A
    fn_mean_dist_mm: Union[float, str] = N_A
    fn_95_dist_mm: Union[float, str] = N_A
    fn_99_dist_mm: Union[float, str] = N_A
    fn_std_dist_mm: Union[float, str] = N_A
    fp_cc_count: Union[int, str] = N_A
    fp_cc_count_above_thresh: Union[int, str] = N_A
    fp_mean_cc_diameter: Union[float, str] = N_A
    fp_max_cc_diameter: Union[float, str] = N_A
    fp_cc_sizes: Optional[List[int]] = None
    fn_cc_count: Union[int, str] = N_A
    fn_cc_count_above_thresh: Union[int, str] = N_A
    fn_mean_cc_diameter: Union[float, str] = N_A
    fn_max_cc_diameter: Union[float, str] = N_A
    fn_cc_sizes: Optional[List[int]] = None
    num_gt_ccs: Union[int, str] = N_A
    num_pred_ccs: Union[int, str] = N_A
    mean_pair_iou: Union[float, str] = N_A
    mean_pair_recall: Union[float, str] = N_A
    mean_overlapping_pred_ccs_per_gt: Union[float, str] = N_A
    max_overlapping_pred_ccs_per_gt: Union[int, str] = N_A
    mean_overlapping_gt_ccs_per_pred: Union[float, str] = N_A
    max_overlapping_gt_ccs_per_pred: Union[int, str] = N_A

    @classmethod
    def fields(cls) -> list[str]:
        return [f for f in cls.model_fields.keys() if f not in cls._json_only_fields]