import numpy as np

from evo.utils import eval_utils
from evo.common.voxel_set import VoxelSet
from evo.lesion_detection.benchmark.lesion_pair_metrics import LesionPairMetrics
from evo.lesion_detection.benchmark.lesion_det_eval_params import LesionDetEvalParams
from evo.lesion_detection.benchmark.lesion_det_eval_result import LesionDetEvalResult


class LesionDetEval:
    def __init__(self, params: LesionDetEvalParams):
        self.params = params

    @staticmethod
    def _match_lesions_by_dice(lesion_pairs: list[LesionPairMetrics], dice_threshold: float) -> tuple[set, set]:
        """Match predicted and ground truth lesions based on Dice threshold."""
        matched_pred, matched_gt = set(), set()
        for pair in sorted(lesion_pairs, key=lambda x: x.dice, reverse=True):
            if pair.dice > dice_threshold:
                if pair.pred_lesion_label not in matched_pred and pair.gt_lesion_label not in matched_gt:
                    matched_pred.add(pair.pred_lesion_label)
                    matched_gt.add(pair.gt_lesion_label)
        return matched_pred, matched_gt

    def process(self, case_id: str, gt_lesions: list[VoxelSet], pred_lesions: list[VoxelSet]) -> LesionDetEvalResult:
        """Process a single case and return evaluation results."""
        lesion_pairs = [LesionPairMetrics(pred_lesion=pred, gt_lesion=gt)
                        for pred in pred_lesions for gt in gt_lesions]

        overall_coverage = eval_utils.get_overall_regions_coverage_stats(gt_lesions, pred_lesions)
        matched_pred, matched_gt = self._match_lesions_by_dice(lesion_pairs, self.params.dice_threshold)

        tp = len(matched_pred)
        fp = len(pred_lesions) - tp
        fn = len(gt_lesions) - tp
        lesion_precision, lesion_recall, lesion_fpr, lesion_fnr, lesion_f1_score = \
            eval_utils.calculate_detection_metrics(tp, fp, fn)

        all_dices = [p.dice for p in lesion_pairs if isinstance(p.dice, (int, float))]
        above_thr = [d for d in all_dices if d >= self.params.dice_threshold]

        return LesionDetEvalResult(
            case_id=case_id,
            overall_coverage=overall_coverage,
            lesion_pair_metrics=lesion_pairs,
            num_gt=len(gt_lesions),
            num_pred=len(pred_lesions),
            tp=tp, fp=fp, fn=fn,
            precision=lesion_precision, recall=lesion_recall,
            fpr=lesion_fpr, fnr=lesion_fnr, f1=lesion_f1_score,
            dice_mean=round(float(np.mean(all_dices)), 3) if all_dices else 'N/A',
            dice_max=round(float(np.max(all_dices)), 3) if all_dices else 'N/A',
            dice_mean_above_thr=round(float(np.mean(above_thr)), 3) if above_thr else 'N/A',
            dice_max_above_thr=round(float(np.max(above_thr)), 3) if above_thr else 'N/A',
        )

