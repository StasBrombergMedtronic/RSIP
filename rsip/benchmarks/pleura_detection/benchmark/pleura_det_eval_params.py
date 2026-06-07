from dataclasses import dataclass


@dataclass
class PleuraDetEvalParams:
    max_gap_vox: float
    horizontal_buffer_vox: float
    mediastinum_zone_clean: bool
    adaptive_mad_multiplier: float
    enable_mediastinum_filtering: bool
