from typing import Optional, Tuple, Literal, List, Dict
import json
from pathlib import Path

from pydantic import model_validator
import torch

from rsip.src.typings import TensorDict
from rsip.src.utils.config_base import ConfigBase, DynamicFunction, DynamicObject


class DataConfig(ConfigBase):
    segmentation_fnames: Tuple[str,...]
    orientation: str
    patch_size: Tuple[int, int, int]
    spacing: Optional[Tuple[float, float, float]]
    patch_overlap: Optional[int]
    num_patches_per_label: Optional[Dict[str, int]]
    num_bg_patches: Optional[int]
    num_offline_augs: int
    minimal_segmentation_percentage_in_patch: float
    input_seg: bool
    localization_experiment_name: Optional[str]

    @property
    def num_classes(self) -> int:
        return len(self.segmentation_fnames)+1 # +1 for background



class NetConfig(ConfigBase):
    filters: Tuple[int, ...]
    deep_supervision_weight_mode: Optional[Literal["same", "exp", "two"]]
    res_block: bool


class TrainConfig(ConfigBase):
    max_num_train_cases: Optional[int]
    max_epochs: int
    train_ratio: float
    lr: float
    batch_size: int
    use_offline_augs: bool
    ignore_empty_channels: bool
    augmentations: List[Tuple[float, DynamicFunction[[TensorDict], None]]]
    losses: List[Tuple[List[float], DynamicObject[torch.nn.Module]]]

    @model_validator(mode='after')
    def filter_augs_and_losses(self):
        self.augmentations = [(prob, aug) for (prob, aug) in self.augmentations if prob > 0.0]
        #self.losses = [(class_weights, loss) for (class_weights, loss) in self.losses if all(class_weights > 0.0)]
        self.losses = [(class_weights, loss) for (class_weights, loss) in self.losses if all(cw > 0.0 for cw in class_weights)]

        return self


class InferenceConfig(ConfigBase):
    use_sliding_window: bool
    min_blob_size_mmc: Optional[float] = None
    background_down_weight_factor: float = 1.0


class Config(ConfigBase):
    data: DataConfig
    net: NetConfig
    train: TrainConfig
    infer: InferenceConfig


# Update JSON schema every time this module gets imported
with Path(__file__).parents[1].joinpath('config', 'schema.json').open('wt') as f:
    json.dump(Config.model_json_schema(), f, indent=2)
