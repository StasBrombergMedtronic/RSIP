from typing import Optional
from dataclasses import dataclass

DEFAULT_NRRD_RELATIVE = "Lesions/lesions_overlap.seg.nrrd"


@dataclass
class LesionDetEvalParams:
    gt_lesion_label_offset: int
    pred_lesion_label_offset: int
    dice_threshold: float
    iou_threshold: float  # L2: matched lesions reaching this voxel IoU count toward pct_iou>=0.70
    pred_lesion_label_max: Optional[int] = None
    # Review labels (Slicer ``maybe`` / ``not a nodule``) are pooled into the metric only when included;
    # otherwise GT lesions fully covered by them and their greedy-Dice PRED partners are dropped.
    include_maybe: bool = False
    include_not_a_nodule: bool = False
    nrrd_relative: str = DEFAULT_NRRD_RELATIVE  # review NRRD path inside each case folder

    @property
    def drop_maybe(self) -> bool:
        return not self.include_maybe

    @property
    def drop_not_a_nodule(self) -> bool:
        return not self.include_not_a_nodule

    @property
    def filter_by_nrrd_masks(self) -> bool:
        return self.drop_maybe or self.drop_not_a_nodule

    @classmethod
    def init_from_dict(cls, cfg: dict) -> 'LesionDetEvalParams':
        return cls(
            gt_lesion_label_offset=cfg['gt_lesion_label_offset'],
            pred_lesion_label_offset=cfg['pred_lesion_label_offset'],
            dice_threshold=cfg['dice_threshold'],
            iou_threshold=cfg['iou_threshold'],
            pred_lesion_label_max=cfg.get('pred_lesion_label_max', None),
            include_maybe=cfg.get('include_maybe', False),
            include_not_a_nodule=cfg.get('include_not_a_nodule', False),
            nrrd_relative=cfg.get('nrrd_relative', DEFAULT_NRRD_RELATIVE),
        )
