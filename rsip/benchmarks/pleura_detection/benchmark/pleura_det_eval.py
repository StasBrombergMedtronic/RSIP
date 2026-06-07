from typing import Tuple

import numpy as np

from evo.utils import eval_utils
from evo.pleura_detection.mediastinum_zone import MediastinumZoneBuilder
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams
from evo.pleura_detection.benchmark.pleura_det_eval_result import PleuraDetEvalResult


_StatTriple = Tuple[float | str, float | str, float | str]
_ZoneStats = Tuple[_StatTriple, _StatTriple]  # (fp_stats, fn_stats)


class PleuraDetEval:
    def __init__(self, params: PleuraDetEvalParams):
        self.params = params

    @staticmethod
    def _compute_excluded_zone_stats(pred_mask: np.ndarray, gt_mask: np.ndarray,
                                     mediastinum_zone: np.ndarray) -> _ZoneStats:
        """Strategy 1: exclude zone voxels from both masks (mask & ~zone)."""
        fp_dist, fn_dist = eval_utils.compute_error_distances_from_masks(
            pred_mask & ~mediastinum_zone, gt_mask & ~mediastinum_zone)
        return (eval_utils.compute_distance_stats(fp_dist),
                eval_utils.compute_distance_stats(fn_dist))

    @staticmethod
    def _compute_filled_zone_stats(pred_mask: np.ndarray, gt_mask: np.ndarray,
                                   mediastinum_zone: np.ndarray) -> _ZoneStats:
        """Strategy 2: fill zone in both masks (zone becomes perfect agreement)."""
        fp_dist, fn_dist = eval_utils.compute_error_distances_from_masks(
            pred_mask | mediastinum_zone, gt_mask | mediastinum_zone)
        return (eval_utils.compute_distance_stats(fp_dist),
                eval_utils.compute_distance_stats(fn_dist))

    @staticmethod
    def _compute_zeroed_zone_stats(pred_mask: np.ndarray, gt_mask: np.ndarray,
                                   mediastinum_zone: np.ndarray,
                                   fp_distances: np.ndarray, fn_distances: np.ndarray) -> _ZoneStats:
        """Strategy 3: drop in-zone error voxels from the distance distribution.

        Counts are unchanged; only the distance distribution is restricted to errors
        that lie outside the zone (so in-zone errors don't pull the mean toward 0).
        """
        fp_mask = pred_mask & ~gt_mask
        fn_mask = gt_mask & ~pred_mask
        fp_dist = fp_distances[~mediastinum_zone[fp_mask]] if len(fp_distances) > 0 else fp_distances
        fn_dist = fn_distances[~mediastinum_zone[fn_mask]] if len(fn_distances) > 0 else fn_distances
        return (eval_utils.compute_distance_stats(fp_dist),
                eval_utils.compute_distance_stats(fn_dist))
    
    def _build_mediastinum_zone(self, gt_mask: np.ndarray) -> np.ndarray:
        builder = MediastinumZoneBuilder(
            max_gap_vox=self.params.max_gap_vox,
            horizontal_buffer_vox=self.params.horizontal_buffer_vox,
            clean=self.params.mediastinum_zone_clean,
            adaptive_mad_multiplier=self.params.adaptive_mad_multiplier,
        )
        return builder.process(gt_mask)

    def _compute_mediastinum_stats(self, case_id: str, gt_mask: np.ndarray, pred_mask: np.ndarray,
                                   fp_distances: np.ndarray, fn_distances: np.ndarray
                                   ) -> Tuple[_ZoneStats, _ZoneStats, _ZoneStats]:
        """Compute FP/FN stats under the three mediastinum-zone strategies.

        Returns (excluded_stats, filled_stats, zeroed_stats). Falls back to empty
        stats for all three if filtering is disabled or zone construction fails.
        """
        empty = eval_utils.compute_distance_stats(np.array([]))
        default: _ZoneStats = (empty, empty)
        if not self.params.enable_mediastinum_filtering:
            return default, default, default

        try:
            mediastinum_zone = self._build_mediastinum_zone(gt_mask)
            excluded = self._compute_excluded_zone_stats(pred_mask, gt_mask, mediastinum_zone)
            filled = self._compute_filled_zone_stats(pred_mask, gt_mask, mediastinum_zone)
            zeroed = self._compute_zeroed_zone_stats(
                pred_mask, gt_mask, mediastinum_zone, fp_distances, fn_distances)
            return excluded, filled, zeroed
        except Exception as e:
            print(f"  WARNING: Could not compute mediastinum zone for case {case_id}: {e}")
            return default, default, default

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

        # Mediastinum zone filtering: FP/FN distances under three strategies.
        ((fp_max_no_med, fp_mean_no_med, fp_std_no_med),
         (fn_max_no_med, fn_mean_no_med, fn_std_no_med)), \
        ((fp_max_filled, fp_mean_filled, fp_std_filled),
         (fn_max_filled, fn_mean_filled, fn_std_filled)), \
        ((fp_max_zeroed, fp_mean_zeroed, fp_std_zeroed),
         (fn_max_zeroed, fn_mean_zeroed, fn_std_zeroed)) = self._compute_mediastinum_stats(
            case_id, gt_mask, pred_mask, fp_distances, fn_distances)

        return PleuraDetEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            precision=precision, recall=recall, dice=dice,
            fp_max_dist=fp_max_dist, fp_mean_dist=fp_mean_dist, fp_std_dist=fp_std_dist,
            fn_max_dist=fn_max_dist, fn_mean_dist=fn_mean_dist, fn_std_dist=fn_std_dist,
            fp_max_dist_no_mediastinum=fp_max_no_med, fp_mean_dist_no_mediastinum=fp_mean_no_med, fp_std_dist_no_mediastinum=fp_std_no_med,
            fn_max_dist_no_mediastinum=fn_max_no_med, fn_mean_dist_no_mediastinum=fn_mean_no_med, fn_std_dist_no_mediastinum=fn_std_no_med,
            fp_max_dist_zone_filled=fp_max_filled, fp_mean_dist_zone_filled=fp_mean_filled, fp_std_dist_zone_filled=fp_std_filled,
            fn_max_dist_zone_filled=fn_max_filled, fn_mean_dist_zone_filled=fn_mean_filled, fn_std_dist_zone_filled=fn_std_filled,
            fp_max_dist_zone_zeroed=fp_max_zeroed, fp_mean_dist_zone_zeroed=fp_mean_zeroed, fp_std_dist_zone_zeroed=fp_std_zeroed,
            fn_max_dist_zone_zeroed=fn_max_zeroed, fn_mean_dist_zone_zeroed=fn_mean_zeroed, fn_std_dist_zone_zeroed=fn_std_zeroed,
        )
