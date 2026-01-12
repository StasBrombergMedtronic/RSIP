from typing import Optional, Tuple, Literal, List, Dict, Any, Union, Callable
from functools import partial
import json
from pathlib import Path
from importlib import import_module

from pydantic import model_validator, model_serializer, PrivateAttr, Field
import torch

from rsip.src.typings import TensorDict
from rsip.src.utils.config_base import ConfigBase, DynamicFunction, DynamicObject


class DataConfig(ConfigBase):
    segmentation_fnames: Tuple[str,...]
    lesions_rule: Optional[DynamicFunction[[Path, List[Path]], None]] = None
    orientation: str
    patch_size: Tuple[int, int, int]
    spacing: Optional[Tuple[float, float, float]]
    patch_overlap: Optional[int]
    num_patches_per_label: Optional[Dict[str, int]]
    num_bg_patches: Optional[int]
    num_offline_augs: int
    minimal_segmentation_percentage_in_patch: float
    min_voxel_count: int = 10
    input_seg: bool
    localization_experiment_name: Optional[str]
    sample_weights_fname: str = 'class-weights.json'
    sample_weight_source: Optional[str] = None
    sample_min_weight: float = 0.1

    @property
    def num_classes(self) -> int:
        return len(self.segmentation_fnames)+1 # +1 for background


class AdditionalInputConfig(ConfigBase):
    builder_module: str
    builder_name: str
    builder_kwargs: Dict[str, Any] = Field(default_factory=dict)
    preprocess_with_conv: bool = False

    _builder_callable: Callable[[torch.Tensor], torch.Tensor] = PrivateAttr(default=None)
    _builder_kwargs: Dict[str, Any] = PrivateAttr(default_factory=dict)
    _channel_count_fn: Optional[Union[Callable[..., int], int]] = PrivateAttr(default=None)

    @model_validator(mode='before')
    @classmethod
    def _coerce_from_sequence(cls, value: Any):
        if isinstance(value, cls):
            return value
        if isinstance(value, (list, tuple)):
            if len(value) != 3:
                raise ValueError('Additional input entries must have exactly three elements: [module, function, kwargs].')
            module_name, func_name, kwargs = value
            if not isinstance(module_name, str) or not isinstance(func_name, str) or not isinstance(kwargs, dict):
                raise TypeError('Additional input entry must be [str, str, dict].')
            return dict(builder_module=module_name,
                        builder_name=func_name,
                        builder_kwargs=kwargs)
        return value

    @model_serializer(mode='plain')
    def _serialize(self) -> List[Any]:
        return [self.builder_module, self.builder_name, dict(self.builder_kwargs)]

    def model_post_init(self, __context: Any) -> None:
        builder_kwargs = dict(self.builder_kwargs)
        preprocess_override = builder_kwargs.pop('preprocess_with_conv', None)
        if preprocess_override is not None:
            self.preprocess_with_conv = bool(preprocess_override)

        func = getattr(import_module(self.builder_module), self.builder_name)
        self._builder_callable = partial(func, **builder_kwargs)
        self._builder_kwargs = builder_kwargs

        channel_counter = getattr(func, 'channel_count', None)
        if channel_counter is None:
            raise ValueError(f'Additional input builder "{self.builder_module}.{self.builder_name}" must expose a "channel_count" attribute.')
        self._channel_count_fn = channel_counter

    def build(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._builder_callable is None:
            raise RuntimeError(f'Additional input builder "{self.builder_module}.{self.builder_name}" was not initialized.')
        return self._builder_callable(tensor)

    def channel_count(self) -> int:
        if self._channel_count_fn is None:
            raise RuntimeError(f'Additional input builder "{self.builder_module}.{self.builder_name}" is missing channel count metadata.')

        counter = self._channel_count_fn
        if callable(counter):
            return int(counter(**self._builder_kwargs))
        return int(counter)


class NetConfig(ConfigBase):
    net_type: Literal["DynUNet", "MedNeXt", "UNeXt", "UNeXt_S"]
    net_kwargs: Dict[str, Any]
    additional_input_channels: Tuple[AdditionalInputConfig, ...] = ()


class TrainConfig(ConfigBase):
    max_num_train_cases: Optional[int]
    max_epochs: int
    train_ratio: float
    lr: float
    batch_size: int
    use_offline_augs: bool
    ignore_empty_channels: bool
    precision: Optional[Union[int, str]] = None
    deep_supervision_weight_mode: Optional[Literal["same", "exp", "two"]]
    pretrained_experiment_name: Optional[str] = None
    augmentations: List[Tuple[float, DynamicFunction[[TensorDict], None]]]
    losses: List[Tuple[List[float], DynamicObject[torch.nn.Module]]]
    smooth_gt_masks: bool = False

    @model_validator(mode='after')
    def filter_augs_and_losses(self):
        self.augmentations = [(prob, aug) for (prob, aug) in self.augmentations if prob > 0.0]
        #self.losses = [(class_weights, loss) for (class_weights, loss) in self.losses if all(class_weights > 0.0)]
        self.losses = [(class_weights, loss) for (class_weights, loss) in self.losses if any(cw > 0.0 for cw in class_weights)]

        return self


class InferenceConfig(ConfigBase):
    use_sliding_window: bool
    min_blob_size_mmc: Optional[float] = None
    background_down_weight_factor: float = 1.0
    perform_postprocessing_clearml_metrics: bool = True


class Config(ConfigBase):
    data: DataConfig
    net: NetConfig
    train: TrainConfig
    infer: InferenceConfig


# Update JSON schema every time this module gets imported
with Path(__file__).parents[1].joinpath('config', 'schema.json').open('wt') as f:
    json.dump(Config.model_json_schema(), f, indent=2)
