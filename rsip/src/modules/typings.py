from typing import Any, Dict, List, Optional, Protocol, Sequence, Union
from dataclasses import dataclass

from useful_types import StrPath
import torch

from evo.skeleton_graph.volume_tree import VolumeTree


@dataclass
class DetectionRecord:
    class_name: str
    score: float
    original_voxel_min: Sequence[float]
    original_voxel_max: Sequence[float]
    ras_mm_min: Sequence[float]
    ras_mm_max: Sequence[float]
    model_name: str
    survived_final_postprocessing: bool


@dataclass
class PipelineSample:
    volumes: Dict[str, Union[StrPath, torch.Tensor]]
    affine: Optional[torch.Tensor] = None
    vessel_volume_trees: Optional[VolumeTree] = None
    attributes: Optional[Dict[str, str]] = None
    segmentation_fnames: Optional[Sequence[str]] = None
    detections: Optional[List[DetectionRecord]] = None
    debug_outputs: Optional[Dict[str, Any]] = None


class Module(Protocol): #pragma: no cover
    def __call__(self, sample: PipelineSample) -> None:
        ...
