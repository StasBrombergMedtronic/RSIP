from dataclasses import dataclass
from typing import Optional


@dataclass
class LesionDetEvalParams:
    gt_lesion_label_offset: int
    pred_lesion_label_offset: int
    dice_threshold: float
    pred_lesion_label_max: Optional[int] = None

    @classmethod
    def init_from_dict(cls, cfg: dict) -> 'LesionDetEvalParams':
        return cls(
            gt_lesion_label_offset=cfg['gt_lesion_label_offset'],
            pred_lesion_label_offset=cfg['pred_lesion_label_offset'],
            dice_threshold=cfg['dice_threshold'],
            pred_lesion_label_max=cfg.get('pred_lesion_label_max', None),
        )
