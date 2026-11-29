import numpy as np
from typing import Callable

from evo.constants import N_A
from evo.utils import eval_utils
from evo.common.voxel_set import VoxelSet
from evo.lesion_detection.benchmark.lesion_pair_metrics import LesionPairMetrics
from evo.lesion_detection.benchmark.lesion_det_eval_params import LesionDetEvalParams
from evo.lesion_detection.benchmark.lesion_det_eval_result import LesionDetEvalResult

def _rounded_stat(stat_fn: Callable[[list[float]], float], values: list[float]) -> float | str:
    """``stat_fn(values)`` rounded to the metrics precision; N/A when ``values`` is empty."""
    return round(float(stat_fn(values)), eval_utils.DEFAULT_METRICS_PRECISION) if values else N_A


def match_lesion_pairs_by_dice(lesion_pairs: list[LesionPairMetrics], dice_threshold: float) -> list[LesionPairMetrics]:
    """Greedy one-to-one GT/PRED matching in descending Dice order; a pair matches when Dice >= threshold."""
    matched_pairs = []
    used_pred, used_gt = set(), set()
    for pair in sorted(lesion_pairs, key=lambda x: x.dice, reverse=True):
        if pair.dice < dice_threshold:
            break
        if pair.pred_lesion_label not in used_pred and pair.gt_lesion_label not in used_gt:
            used_pred.add(pair.pred_lesion_label)
            used_gt.add(pair.gt_lesion_label)
            matched_pairs.append(pair)
    return matched_pairs


def best_dice_per_gt(gt_lesions: list[VoxelSet], lesion_pairs: list[LesionPairMetrics]) -> list[float]:
    """Best Dice of each GT lesion against any prediction; 0.0 for GT lesions with no overlapping prediction."""
    best_dice_by_gt_label = {gt.label: 0.0 for gt in gt_lesions}
    for pair in lesion_pairs:
        if isinstance(pair.dice, (int, float)):
            best_dice_by_gt_label[pair.gt_lesion_label] = max(best_dice_by_gt_label[pair.gt_lesion_label], pair.dice)
    return list(best_dice_by_gt_label.values())


class LesionDetEval:
    def __init__(self, params: LesionDetEvalParams):
        self.params = params

    def process(self, case_id: str, gt_lesions: list[VoxelSet], pred_lesions: list[VoxelSet]) -> LesionDetEvalResult:
        """Process a single case and return evaluation results."""
        lesion_pairs = [LesionPairMetrics(pred_lesion=pred, gt_lesion=gt)
                        for pred in pred_lesions for gt in gt_lesions]

        overall_coverage = eval_utils.get_overall_regions_coverage_stats(gt_lesions, pred_lesions)
        matched_pairs = match_lesion_pairs_by_dice(lesion_pairs, self.params.dice_threshold)

        tp = len(matched_pairs)
        fp = len(pred_lesions) - tp
        fn = len(gt_lesions) - tp
        lesion_precision, lesion_recall, lesion_fpr, lesion_fnr, lesion_f1_score = \
            eval_utils.calculate_detection_metrics(tp, fp, fn)

        # dice_mean/max: best Dice per GT lesion (misses count as 0); *_above_thr: one-to-one matched pairs only.
        gt_best_dices = best_dice_per_gt(gt_lesions, lesion_pairs)
        matched_dices = [p.dice for p in matched_pairs]

        # L2: percentage of matched (one-to-one) lesion pairs whose voxel IoU reaches the configured threshold.
        matched_ious = [p.iou for p in matched_pairs if isinstance(p.iou, (int, float))]
        pct_iou_passing = [100.0 * (iou >= self.params.iou_threshold) for iou in matched_ious]

        return LesionDetEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            lesion_pair_metrics=lesion_pairs,
            num_gt=len(gt_lesions),
            num_pred=len(pred_lesions),
            tp=tp, fp=fp, fn=fn,
            precision=lesion_precision, recall=lesion_recall,
            fpr=lesion_fpr, fnr=lesion_fnr, f1=lesion_f1_score,
            dice_mean=_rounded_stat(np.mean, gt_best_dices),
            dice_max=_rounded_stat(np.max, gt_best_dices),
            dice_mean_above_thr=_rounded_stat(np.mean, matched_dices),
            dice_max_above_thr=_rounded_stat(np.max, matched_dices),
            pct_iou_ge_070=_rounded_stat(np.mean, pct_iou_passing),
        )

