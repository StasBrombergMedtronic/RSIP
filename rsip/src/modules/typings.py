from typing import Any, Dict, Optional, Protocol, Union
from dataclasses import dataclass

from useful_types import StrPath
import torch

from evo.skeleton_graph.volume_tree import VolumeTree


@dataclass
class PipelineSample:
    volumes: Dict[str, Union[StrPath, torch.Tensor]]
    affine: Optional[torch.Tensor] = None
    vessel_volume_trees: Optional[VolumeTree] = None
    attributes: Optional[Dict[str, str]] = None


class Module(Protocol): #pragma: no cover
    def __call__(self, sample: PipelineSample) -> None:
        ...
