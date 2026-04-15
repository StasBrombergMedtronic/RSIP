from typing import ClassVar, Union

from evo.constants import N_A
from evo.utils import eval_utils
from evo.common.voxel_set import VoxelSet
from evo.common.base_eval_result import BaseEvalResult


class LesionPairMetrics(BaseEvalResult):
    """Voxel-level metrics for a single predicted-ground truth lesion pair."""
    
    pretty_names: ClassVar[dict[str, str]] = {"pred_lesion_label": "pred_lesion_label",
                                              "gt_lesion_label": "gt_lesion_label",
                                              "iou": "iou",
                                              "dice": "dice",
                                              "voxel_precision": "voxel_precision",
                                              "voxel_recall": "voxel_recall",
                                              "voxel_fpr": "voxel_fpr",
                                              "voxel_fnr": "voxel_fnr",
                                              "tp_voxels": "tp_voxels",
                                              "fp_voxels": "fp_voxels",
                                              "fn_voxels": "fn_voxels",
                                              "size_pred": "size_pred",
                                              "size_gt": "size_gt"}

    pred_lesion_label: Union[int, str]
    gt_lesion_label: Union[int, str]
    iou: Union[float, str]
    dice: Union[float, str]
    voxel_precision: Union[float, str]
    voxel_recall: Union[float, str]
    voxel_fpr: Union[float, str]
    voxel_fnr: Union[float, str]
    tp_voxels: Union[int, str]
    fp_voxels: Union[int, str]
    fn_voxels: Union[int, str]
    size_pred: Union[int, str]
    size_gt: Union[int, str]

    def __init__(self, pred_lesion: VoxelSet, gt_lesion: VoxelSet):
        """Calculate metrics for a single predicted-ground truth lesion pair."""
        pred_voxels = pred_lesion.coords
        gt_voxels = gt_lesion.coords
        
        len_pred = len(pred_voxels)
        len_gt = len(gt_voxels)
        
        intersection, union = eval_utils.calculate_intersection_union(pred_voxels, gt_voxels)
        tp, fp, fn = eval_utils.calculate_tp_fp_fn(len_pred, len_gt, intersection)
        
        super().__init__(
            pred_lesion_label=pred_lesion.label,
            gt_lesion_label=gt_lesion.label,
            iou=eval_utils.calculate_iou(intersection, union),
            dice=eval_utils.calculate_dice(intersection, len_pred, len_gt),
            voxel_precision=eval_utils.calculate_precision(tp, fp),
            voxel_recall=eval_utils.calculate_recall(tp, fn),
            voxel_fpr=eval_utils.calculate_fpr(fp, tp),
            voxel_fnr=eval_utils.calculate_fnr(fn, tp),
            tp_voxels=tp,
            fp_voxels=fp,
            fn_voxels=fn,
            size_pred=len_pred,
            size_gt=len_gt
        )
