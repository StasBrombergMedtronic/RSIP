from dataclasses import dataclass


@dataclass
class VesselSegEvalParams:
    gt_vessel_label_offset: int
    pred_vessel_label_offset: int

    @classmethod
    def init_from_dict(cls, cfg: dict) -> 'VesselSegEvalParams':
        return cls(cfg['gt_vessel_label_offset'], cfg['pred_vessel_label_offset'])
