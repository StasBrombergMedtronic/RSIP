import numpy as np

from evo.utils import eval_utils
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams
from evo.pleura_detection.benchmark.pleura_det_eval_result import PleuraDetEvalResult


class PleuraDetEval:
    def __init__(self, params: PleuraDetEvalParams):
        self.params = params

    def process(self, case_id: str, gt_pleura_mask: np.ndarray, pred_pleura_mask: np.ndarray) -> PleuraDetEvalResult:
        gt_mask = gt_pleura_mask.astype(bool)
        pred_mask = pred_pleura_mask.astype(bool)

        overall_coverage = eval_utils.get_overall_volume_coverage_stats(gt_mask, pred_mask)

        tp, fp, fn = eval_utils.calculate_tp_fp_fn_from_masks(pred_mask, gt_mask)
        precision = eval_utils.calculate_precision(tp, fp)
        recall = eval_utils.calculate_recall(tp, fn)
        dice = eval_utils.calculate_dice(tp, tp + fp, tp + fn)

        fp_distances, fn_distances = eval_utils.compute_error_distances_from_masks(pred_mask, gt_mask)
        fp_max_dist, fp_mean_dist, fp_std_dist = eval_utils.compute_distance_stats(fp_distances)
        fn_max_dist, fn_mean_dist, fn_std_dist = eval_utils.compute_distance_stats(fn_distances)

        return PleuraDetEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            precision=precision, recall=recall, dice=dice,
            fp_max_dist=fp_max_dist, fp_mean_dist=fp_mean_dist, fp_std_dist=fp_std_dist,
            fn_max_dist=fn_max_dist, fn_mean_dist=fn_mean_dist, fn_std_dist=fn_std_dist,
        )
