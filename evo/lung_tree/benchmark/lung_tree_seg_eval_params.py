from dataclasses import dataclass


@dataclass
class LungTreeSegEvalParams:
    gt_lung_tree_label_offset: int
    pred_lung_tree_label_offset: int

    @classmethod
    def init_from_dict(cls, cfg: dict) -> 'LungTreeSegEvalParams':
        return cls(cfg['gt_lung_tree_label_offset'], cfg['pred_lung_tree_label_offset'])
