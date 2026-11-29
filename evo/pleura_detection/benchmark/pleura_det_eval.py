import numpy as np
from typing import Optional, Sequence, Tuple

from evo.utils import eval_utils
from evo.constants import MM_SUFFIX
from evo.data_types import ZoneStats
from evo.pleura_detection.mediastinum_zone import MediastinumZoneBuilder
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams
from evo.pleura_detection.benchmark.pleura_det_eval_result import PleuraDetEvalResult


class PleuraDetEval:
    def __init__(self, params: PleuraDetEvalParams):
        self.params = params

    @staticmethod
    def _compute_excluded_zone_stats(pred_mask: np.ndarray, gt_mask: np.ndarray, mediastinum_zone: np.ndarray,
                                     spacing: Optional[Sequence[float]]) -> ZoneStats:
        """Strategy 1: exclude zone voxels from both masks (mask & ~zone)."""
        fp_dist, fn_dist = eval_utils.compute_error_distances_from_masks(
            pred_mask & ~mediastinum_zone, gt_mask & ~mediastinum_zone, spacing)
        return (eval_utils.compute_distance_stats(fp_dist),
                eval_utils.compute_distance_stats(fn_dist))

    @staticmethod
    def _compute_filled_zone_stats(pred_mask: np.ndarray, gt_mask: np.ndarray, mediastinum_zone: np.ndarray,
                                   spacing: Optional[Sequence[float]]) -> ZoneStats:
        """Strategy 2: fill zone in both masks (zone becomes perfect agreement)."""
        fp_dist, fn_dist = eval_utils.compute_error_distances_from_masks(
            pred_mask | mediastinum_zone, gt_mask | mediastinum_zone, spacing)
        return (eval_utils.compute_distance_stats(fp_dist),
                eval_utils.compute_distance_stats(fn_dist))

    @staticmethod
    def _compute_zeroed_zone_stats(pred_mask: np.ndarray, gt_mask: np.ndarray,
                                   mediastinum_zone: np.ndarray,
                                   fp_distances: np.ndarray, fn_distances: np.ndarray) -> ZoneStats:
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

    def _try_build_mediastinum_zone(self, case_id: str, gt_mask: np.ndarray) -> Optional[np.ndarray]:
        """Mediastinum zone, or None if filtering is disabled or zone construction fails."""
        mediastinum_zone = None
        if self.params.enable_mediastinum_filtering:
            try:
                mediastinum_zone = self._build_mediastinum_zone(gt_mask)
            except Exception as e:
                print(f"  WARNING: Could not compute mediastinum zone for case {case_id}: {e}")
        return mediastinum_zone

    def _compute_mediastinum_stats(self, gt_mask: np.ndarray, pred_mask: np.ndarray,
                                   mediastinum_zone: Optional[np.ndarray],
                                   fp_distances: np.ndarray, fn_distances: np.ndarray,
                                   spacing: Optional[Sequence[float]]) -> Tuple[ZoneStats, ZoneStats, ZoneStats]:
        """(excluded, filled, zeroed) FP/FN stats; empty stats for all three if there is no zone."""
        empty = eval_utils.compute_distance_stats(np.array([]))
        excluded = filled = zeroed = (empty, empty)
        if mediastinum_zone is not None:
            excluded = self._compute_excluded_zone_stats(pred_mask, gt_mask, mediastinum_zone, spacing)
            filled = self._compute_filled_zone_stats(pred_mask, gt_mask, mediastinum_zone, spacing)
            zeroed = self._compute_zeroed_zone_stats(
                pred_mask, gt_mask, mediastinum_zone, fp_distances, fn_distances)
        return excluded, filled, zeroed

    def _compute_distance_fields(self, gt_mask: np.ndarray, pred_mask: np.ndarray,
                                 mediastinum_zone: Optional[np.ndarray],
                                 spacing: Optional[Sequence[float]], unit_suffix: str) -> dict[str, float | str]:
        """All distance columns (overall + mediastinum strategies) in voxels (spacing=None) or mm."""
        fp_distances, fn_distances = eval_utils.compute_error_distances_from_masks(pred_mask, gt_mask, spacing)
        overall_stats: ZoneStats = (eval_utils.compute_distance_stats(fp_distances),
                                    eval_utils.compute_distance_stats(fn_distances))
        excluded, filled, zeroed = self._compute_mediastinum_stats(
            gt_mask, pred_mask, mediastinum_zone, fp_distances, fn_distances, spacing)

        stats_by_suffix = {"": overall_stats, "_no_mediastinum": excluded,
                           "_zone_filled": filled, "_zone_zeroed": zeroed}
        distance_fields = {}
        for zone_suffix, (fp_stats, fn_stats) in stats_by_suffix.items():
            distance_fields |= eval_utils.distance_stats_to_fields("fp", zone_suffix + unit_suffix, fp_stats)
            distance_fields |= eval_utils.distance_stats_to_fields("fn", zone_suffix + unit_suffix, fn_stats)
        return distance_fields

    def process(self, case_id: str, gt_pleura_mask: np.ndarray, pred_pleura_mask: np.ndarray,
                spacing_mm: Optional[Sequence[float]] = None) -> PleuraDetEvalResult:
        """`spacing_mm` is per array axis; without it the *_mm columns stay N/A."""
        gt_mask = gt_pleura_mask.astype(bool)
        pred_mask = pred_pleura_mask.astype(bool)

        overall_coverage = eval_utils.get_overall_volume_coverage_stats(gt_mask, pred_mask)

        tp, fp, fn = eval_utils.calculate_tp_fp_fn_from_masks(pred_mask, gt_mask)
        precision = eval_utils.calculate_precision(tp, fp)
        recall = eval_utils.calculate_recall(tp, fn)
        dice = eval_utils.calculate_dice(tp, tp + fp, tp + fn)

        mediastinum_zone = self._try_build_mediastinum_zone(case_id, gt_mask)
        distance_fields = self._compute_distance_fields(gt_mask, pred_mask, mediastinum_zone, None, "")
        if spacing_mm is not None:
            distance_fields |= self._compute_distance_fields(gt_mask, pred_mask, mediastinum_zone, spacing_mm, MM_SUFFIX)

        return PleuraDetEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            precision=precision, recall=recall, dice=dice,
            **distance_fields,
        )
