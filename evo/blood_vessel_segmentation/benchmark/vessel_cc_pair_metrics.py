from typing import ClassVar, Optional, Union

from evo.constants import N_A
from evo.common.base_eval_result import BaseEvalResult


class VesselCCPairMetrics(BaseEvalResult):
    """Per GT-CC pair metrics for blood vessel segmentation."""

    pretty_names: ClassVar[dict[str, str]] = {"gt_cc_label": "gt_cc_label",
                                              "gt_cc_size": "gt_cc_size",
                                              "pred_cc_label": "pred_cc_label",
                                              "pred_cc_size": "pred_cc_size",
                                              "iou": "iou",
                                              "recall": "recall",
                                              "num_overlapping_pred_ccs": "num_overlapping_pred_ccs",
                                              "fn_voxels": "fn_voxels",
                                              "fn_pct": "fn_pct[%]",
                                              "fn_num_ccs": "fn_num_ccs",
                                              "fn_largest_size": "fn_largest_size",
                                              "fn_largest_diameter": "fn_largest_diameter"}

    gt_cc_label: int
    gt_cc_size: int
    pred_cc_label: Optional[int]
    pred_cc_size: Optional[int]
    iou: Union[float, str]
    recall: Union[float, str]
    num_overlapping_pred_ccs: int
    fn_voxels: int
    fn_pct: Union[float, str]
    fn_num_ccs: int
    fn_largest_size: int
    fn_largest_diameter: Union[float, str]

    def __init__(self, gt_cc_label: int, gt_cc_size: int,
                 pred_cc_label: Optional[int] = None, pred_cc_size: Optional[int] = None,
                 iou: Union[float, str] = N_A, recall: Union[float, str] = N_A,
                 num_overlapping_pred_ccs: int = 0,
                 fn_voxels: int = 0, fn_pct: Union[float, str] = N_A,
                 fn_num_ccs: int = 0, fn_largest_size: int = 0,
                 fn_largest_diameter: Union[float, str] = N_A):
        super().__init__(
            gt_cc_label=gt_cc_label,
            gt_cc_size=gt_cc_size,
            pred_cc_label=pred_cc_label,
            pred_cc_size=pred_cc_size,
            iou=iou,
            recall=recall,
            num_overlapping_pred_ccs=num_overlapping_pred_ccs,
            fn_voxels=fn_voxels,
            fn_pct=fn_pct,
            fn_num_ccs=fn_num_ccs,
            fn_largest_size=fn_largest_size,
            fn_largest_diameter=fn_largest_diameter,
        )
