import numpy as np

from evo.utils import eval_utils
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_params import VesselSegEvalParams
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_result import VesselSegEvalResult

MIN_CC_SIZE = 10


class VesselSegEval:
    def __init__(self, params: VesselSegEvalParams):
        self.params = params

    def process(self, case_id: str, gt_vessel_mask: np.ndarray, pred_vessel_mask: np.ndarray) -> VesselSegEvalResult:
        gt_mask = gt_vessel_mask.astype(bool)
        pred_mask = pred_vessel_mask.astype(bool)

        overall_coverage = eval_utils.get_overall_volume_coverage_stats(gt_mask, pred_mask)

        tp, fp, fn = eval_utils.calculate_tp_fp_fn_from_masks(pred_mask, gt_mask)
        precision = eval_utils.calculate_precision(tp, fp)
        recall = eval_utils.calculate_recall(tp, fn)
        dice = eval_utils.calculate_dice(tp, tp + fp, tp + fn)

        fp_distances, fn_distances = eval_utils.compute_error_distances_from_masks(pred_mask, gt_mask)
        fp_max_dist, fp_mean_dist, fp_std_dist = eval_utils.compute_distance_stats(fp_distances)
        fn_max_dist, fn_mean_dist, fn_std_dist = eval_utils.compute_distance_stats(fn_distances)

        fp_cc_count, fp_cc_sizes = eval_utils.compute_cc_count_and_sizes(pred_mask & ~gt_mask)
        fn_cc_count, fn_cc_sizes = eval_utils.compute_cc_count_and_sizes(gt_mask & ~pred_mask)

        gt_labeled, _, gt_cc_infos = eval_utils.compute_cc_info(gt_mask)
        pred_labeled, _, pred_cc_infos = eval_utils.compute_cc_info(pred_mask)
        gt_cc_infos = [cc for cc in gt_cc_infos if cc.size >= MIN_CC_SIZE]
        pred_cc_infos = [cc for cc in pred_cc_infos if cc.size >= MIN_CC_SIZE]

        gt_matches = eval_utils.match_gt_to_pred_ccs(gt_labeled, gt_cc_infos, pred_labeled, pred_cc_infos)
        gt_cc_pair_metrics = [m.model_dump() for m in gt_matches]

        mean_pair_iou = round(float(np.mean([m.iou for m in gt_matches])), 3) if gt_matches else 'N/A'
        mean_pair_recall = round(float(np.mean([m.recall for m in gt_matches])), 3) if gt_matches else 'N/A'

        return VesselSegEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            precision=precision, recall=recall, dice=dice,
            fp_max_dist=fp_max_dist, fp_mean_dist=fp_mean_dist, fp_std_dist=fp_std_dist,
            fn_max_dist=fn_max_dist, fn_mean_dist=fn_mean_dist, fn_std_dist=fn_std_dist,
            fp_cc_count=fp_cc_count, fp_cc_sizes=fp_cc_sizes,
            fn_cc_count=fn_cc_count, fn_cc_sizes=fn_cc_sizes,
            num_gt_ccs=len(gt_cc_infos), num_pred_ccs=len(pred_cc_infos),
            mean_pair_iou=mean_pair_iou, mean_pair_recall=mean_pair_recall,
            gt_cc_pair_metrics=gt_cc_pair_metrics,
        )
