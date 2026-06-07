from typing import ClassVar, Optional, Union

from evo.constants import N_A
from evo.common.base_eval_result import BaseEvalResult


class VesselCCPairMetrics(BaseEvalResult):
    """Per GT-CC pair metrics for blood vessel segmentation."""

    pretty_names: ClassVar[dict[str, str]] = {
        "gt_cc_label": "gt_cc_label",
        "gt_cc_size": "gt_cc_size",
        "pred_cc_label": "best_matched_pred_cc_label",
        "pred_cc_size": "best_matched_pred_cc_size",
        "iou": "iou(best_match)",
        "recall": "recall(best_match)",
        "num_overlapping_pred_ccs": "num_pred_ccs_overlapping_this_gt_cc",
        "num_overlapping_pred_ccs_filtered": "num_pred_ccs_overlapping_this_gt_cc(diam>5)",
    }

    gt_cc_label: int
    gt_cc_size: int
    pred_cc_label: Optional[int] = None
    pred_cc_size: Optional[int] = None
    iou: Union[float, str] = N_A
    recall: Union[float, str] = N_A
    num_overlapping_pred_ccs: int = 0
    num_overlapping_pred_ccs_filtered: int = 0
