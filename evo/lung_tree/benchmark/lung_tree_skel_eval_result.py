from typing import ClassVar
from evo.common.base_eval_result import BaseEvalResult


class LungTreeSkelEvalResult(BaseEvalResult):
    pretty_names: ClassVar[dict[str, str]] = {
        "case_id": "case_id",
        "gt_nodes": "#gt_nodes",
        "pred_nodes": "#pred_nodes",
        "coverage": "coverage[%]",
        "matched_nodes": "#matched_nodes",
        "max_dist_pred_to_gt": "max_dist_pred→gt",
        "mean_dist_pred_to_gt": "mean_dist_pred→gt",
        "max_dist_gt_to_pred": "max_dist_gt→pred",
        "mean_dist_gt_to_pred": "mean_dist_gt→pred",
        "abs_radius_diff": "mean_|ΔR|",
        "signed_radius_diff": "mean_ΔR",
        "pct_radius_diff": "mean_%ΔR",
    }

    case_id: str
    gt_nodes: int
    pred_nodes: int
    coverage: float
    matched_nodes: int
    max_dist_pred_to_gt: float
    mean_dist_pred_to_gt: float
    max_dist_gt_to_pred: float
    mean_dist_gt_to_pred: float
    abs_radius_diff: float
    signed_radius_diff: float
    pct_radius_diff: float
