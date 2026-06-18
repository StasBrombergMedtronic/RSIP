from typing import Optional
from dataclasses import dataclass


@dataclass
class LesionDetEvalParams:
    gt_lesion_label_offset: int
    pred_lesion_label_offset: int
    dice_threshold: float
    pred_lesion_label_max: Optional[int] = None
    # NRRD filtering (drops GT lesions fully covered by Slicer ``maybe`` /
    # ``not a nodule`` masks, plus their greedy-Dice matched PRED partners).
    filter_by_nrrd_masks: bool = False
    nrrd_root: Optional[str] = None
    nrrd_relative: str = "Lesions/lesions_overlap.seg.nrrd"
