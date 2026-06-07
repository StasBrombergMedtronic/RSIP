from dataclasses import dataclass


@dataclass
class VesselSegEvalParams:
    gt_vessel_label_offset: int
    pred_vessel_label_offset: int
    filter_by_gt_pleura: bool = False