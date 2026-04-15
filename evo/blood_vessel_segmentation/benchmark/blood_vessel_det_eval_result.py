from typing import ClassVar, List, Optional, Union

from evo.constants import N_A
from evo.common.base_eval_result import BaseEvalResult


class VesselSegEvalResult(BaseEvalResult):
    """Evaluation result for blood vessel segmentation at case level."""
    _json_only_fields: ClassVar[set[str]] = {"fp_cc_sizes", "fn_cc_sizes", "gt_cc_pair_metrics"}

    pretty_names: ClassVar[dict[str, str]] = {"case_id": "case_id",
                                              "overall_coverage": "overall_coverage[%]",
                                              "recall": "recall",
                                              "precision": "precision",
                                              "dice": "dice",
                                              "fp_max_dist": "fp_max_dist[voxels]",
                                              "fp_mean_dist": "fp_mean_dist[voxels]",
                                              "fp_std_dist": "fp_std_dist[voxels]",
                                              "fn_max_dist": "fn_max_dist[voxels]",
                                              "fn_mean_dist": "fn_mean_dist[voxels]",
                                              "fn_std_dist": "fn_std_dist[voxels]",
                                              "fp_cc_count": "fp_cc_count",
                                              "fn_cc_count": "fn_cc_count",
                                              "num_gt_ccs": "num_gt_ccs",
                                              "num_pred_ccs": "num_pred_ccs",
                                              "mean_pair_iou": "mean_pair_iou",
                                              "mean_pair_recall": "mean_pair_recall"}
    
    case_id: str
    overall_coverage: Union[float, str] = N_A
    recall: Union[float, str] = N_A
    precision: Union[float, str] = N_A
    dice: Union[float, str] = N_A
    fp_max_dist: Union[float, str] = N_A
    fp_mean_dist: Union[float, str] = N_A
    fp_std_dist: Union[float, str] = N_A
    fn_max_dist: Union[float, str] = N_A
    fn_mean_dist: Union[float, str] = N_A
    fn_std_dist: Union[float, str] = N_A
    fp_cc_count: Union[int, str] = N_A
    fp_cc_sizes: Optional[List[int]] = None
    fn_cc_count: Union[int, str] = N_A
    fn_cc_sizes: Optional[List[int]] = None
    num_gt_ccs: Union[int, str] = N_A
    num_pred_ccs: Union[int, str] = N_A
    mean_pair_iou: Union[float, str] = N_A
    mean_pair_recall: Union[float, str] = N_A
    gt_cc_pair_metrics: Optional[List[dict]] = None

    @classmethod
    def fields(cls) -> list[str]:
        return [f for f in cls.model_fields.keys() if f not in cls._json_only_fields]