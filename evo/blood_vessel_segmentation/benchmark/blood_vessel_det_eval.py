import numpy as np
from typing import Optional, Sequence

from evo.utils import eval_utils
from evo.constants import MM_SUFFIX
from evo.utils.eval_utils import mean_max_nonzero
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_params import VesselSegEvalParams
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_result import VesselSegEvalResult


class VesselSegEval:
    MIN_CC_SIZE = 10
    MIN_CC_DIAMETER = 5.0  # voxels — discard CCs whose max pairwise voxel distance is <= this

    def __init__(self, params: VesselSegEvalParams):
        self.params = params

    def process(self, case_id: str, gt_vessel_mask: np.ndarray, pred_vessel_mask: np.ndarray,
                spacing_mm: Optional[Sequence[float]] = None) -> VesselSegEvalResult:
        """`spacing_mm` is per array axis; without it the *_mm columns stay N/A."""
        gt_mask = gt_vessel_mask.astype(bool)
        pred_mask = pred_vessel_mask.astype(bool)

        overall_coverage = eval_utils.get_overall_volume_coverage_stats(gt_mask, pred_mask)

        tp, fp, fn = eval_utils.calculate_tp_fp_fn_from_masks(pred_mask, gt_mask)
        precision = eval_utils.calculate_precision(tp, fp)
        recall = eval_utils.calculate_recall(tp, fn)
        dice = eval_utils.calculate_dice(tp, tp + fp, tp + fn)

        fp_distances, fn_distances = eval_utils.compute_error_distances_from_masks(pred_mask, gt_mask)
        fp_max_dist, fp_mean_dist, fp_std_dist, fp_95_dist, fp_99_dist = eval_utils.compute_distance_stats(fp_distances)
        fn_max_dist, fn_mean_dist, fn_std_dist, fn_95_dist, fn_99_dist = eval_utils.compute_distance_stats(fn_distances)
        mm_distance_fields = (eval_utils.compute_distance_fields(gt_mask, pred_mask, spacing_mm, MM_SUFFIX)
                              if spacing_mm is not None else {})

        fp_cc_count, fp_cc_sizes = eval_utils.compute_cc_count_and_sizes(pred_mask & ~gt_mask)
        fn_cc_count, fn_cc_sizes = eval_utils.compute_cc_count_and_sizes(gt_mask & ~pred_mask)

        fp_cc_count_above_thresh, fp_mean_cc_diameter, fp_max_cc_diameter = \
            eval_utils.compute_cc_diameter_stats(pred_mask & ~gt_mask, self.MIN_CC_DIAMETER)
        fn_cc_count_above_thresh, fn_mean_cc_diameter, fn_max_cc_diameter = \
            eval_utils.compute_cc_diameter_stats(gt_mask & ~pred_mask, self.MIN_CC_DIAMETER)

        gt_labeled, _, gt_cc_infos = eval_utils.compute_cc_info(gt_mask)
        pred_labeled, _, pred_cc_infos = eval_utils.compute_cc_info(pred_mask)
        gt_cc_infos = [cc for cc in gt_cc_infos if cc.size >= self.MIN_CC_SIZE]
        pred_cc_infos = [cc for cc in pred_cc_infos if cc.size >= self.MIN_CC_SIZE]

        # Filter further by diameter > MIN_CC_DIAMETER (drops elongated-but-tiny noise CCs).
        gt_diam_map = eval_utils.compute_all_cc_diameters(gt_labeled)
        pred_diam_map = eval_utils.compute_all_cc_diameters(pred_labeled)
        gt_cc_infos = [cc for cc in gt_cc_infos if gt_diam_map.get(cc.label, 0.0) > self.MIN_CC_DIAMETER]
        pred_cc_infos = [cc for cc in pred_cc_infos if pred_diam_map.get(cc.label, 0.0) > self.MIN_CC_DIAMETER]

        gt_matches = eval_utils.match_gt_to_pred_ccs(gt_labeled, gt_cc_infos, pred_labeled, pred_cc_infos,
                                                    min_pred_cc_diameter=self.MIN_CC_DIAMETER)

        # Aggregate overlap counts (both directions), excluding zeros.
        gt_overlap_counts = [m.num_overlapping_pred_ccs_filtered for m in gt_matches]
        pred_overlap_counts = eval_utils.count_overlapping_filtered_per_cc(
            pred_labeled, pred_cc_infos, gt_labeled, gt_diam_map, self.MIN_CC_DIAMETER)
        gt_overlap_mean, gt_overlap_max = mean_max_nonzero(gt_overlap_counts)
        pred_overlap_mean, pred_overlap_max = mean_max_nonzero(pred_overlap_counts)

        mean_pair_iou = round(float(np.mean([m.iou for m in gt_matches])), 3) if gt_matches else 'N/A'
        mean_pair_recall = round(float(np.mean([m.recall for m in gt_matches])), 3) if gt_matches else 'N/A'

        return VesselSegEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            precision=precision, recall=recall, dice=dice,
            fp_max_dist=fp_max_dist, fp_mean_dist=fp_mean_dist, fp_std_dist=fp_std_dist,
            fp_95_dist=fp_95_dist, fp_99_dist=fp_99_dist,
            fn_max_dist=fn_max_dist, fn_mean_dist=fn_mean_dist, fn_std_dist=fn_std_dist,
            fn_95_dist=fn_95_dist, fn_99_dist=fn_99_dist,
            **mm_distance_fields,
            fp_cc_count=fp_cc_count, fp_cc_sizes=fp_cc_sizes,
            fp_cc_count_above_thresh=fp_cc_count_above_thresh,
            fp_mean_cc_diameter=fp_mean_cc_diameter,
            fp_max_cc_diameter=fp_max_cc_diameter,
            fn_cc_count=fn_cc_count, fn_cc_sizes=fn_cc_sizes,
            fn_cc_count_above_thresh=fn_cc_count_above_thresh,
            fn_mean_cc_diameter=fn_mean_cc_diameter,
            fn_max_cc_diameter=fn_max_cc_diameter,
            num_gt_ccs=len(gt_cc_infos), num_pred_ccs=len(pred_cc_infos),
            mean_pair_iou=mean_pair_iou, mean_pair_recall=mean_pair_recall,
            mean_overlapping_pred_ccs_per_gt=gt_overlap_mean,
            max_overlapping_pred_ccs_per_gt=gt_overlap_max,
            mean_overlapping_gt_ccs_per_pred=pred_overlap_mean,
            max_overlapping_gt_ccs_per_pred=pred_overlap_max,
        )
