from typing import Optional, Tuple, Literal, List, Dict, Any, Union, Callable, ClassVar, Set, Iterable
from functools import partial
import json
from pathlib import Path
from importlib import import_module

from pydantic import model_validator, model_serializer, PrivateAttr, Field
import torch

from rsip.src.typings import TensorDict
from rsip.src.utils.config_base import ConfigBase, DynamicFunction, DynamicObject


class FineStructureMaskGroup(ConfigBase):
    """Configuration for a combined fine-structure mask across one or more target segmentations.

    Format: [targets, mask]
    Example: [
        ["vessels_seg.nii.gz", "AirwaysSegmentation.nii.gz"],
        ["rsip.src.data.mask_functions", "keep_all_but_large_structures", {"radius": 3}]
    ]
    """
    targets: List[str] = Field(default_factory=list)
    mask_module: str
    mask_function: str
    mask_kwargs: Dict[str, Any]

    _mask_callable: Optional[Callable[[torch.Tensor], torch.Tensor]] = PrivateAttr(default=None)

    @model_validator(mode='before')
    @classmethod
    def _coerce_from_sequence(cls, value: Any):
        if isinstance(value, cls):
            return value
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError('Fine structure mask group entries must have exactly two elements: [targets, mask].')
            targets, mask = value
            if not isinstance(targets, (list, tuple, set)):
                targets = [targets]
            if not isinstance(mask, (list, tuple)) or len(mask) != 3:
                raise ValueError('Fine structure mask entry must be [module, function, kwargs].')
            module_name, func_name, kwargs = mask
            if not isinstance(module_name, str) or not isinstance(func_name, str) or not isinstance(kwargs, dict):
                raise TypeError('Fine structure mask entry must be [str, str, dict].')
            return dict(targets=list(targets),
                        mask_module=module_name,
                        mask_function=func_name,
                        mask_kwargs=kwargs)
        return value

    @model_serializer(mode='plain')
    def _serialize(self) -> List[Any]:
        return [list(self.targets), [self.mask_module, self.mask_function, dict(self.mask_kwargs)]]

    def model_post_init(self, __context: Any) -> None:
        func = getattr(import_module(self.mask_module), self.mask_function)
        self._mask_callable = partial(func, **self.mask_kwargs)

    def compute_mask(self, segmentation: torch.Tensor) -> torch.Tensor:
        if self._mask_callable is None:
            raise RuntimeError(f'Mask function "{self.mask_module}.{self.mask_function}" was not initialized.')
        return self._mask_callable(segmentation)


class FineStructureMasksConfig(ConfigBase):
    """Configuration for fine structure masks for airways and vessels segmentations.

    The fine-structure mask is a single binary label map formed by applying the
    configured mask function(s) to each target segmentation and AND'ing the results.

    Format:
    - List of groups: [ [targets, [module, function, kwargs]], ... ]
    """
    # Allowed segmentation types for fine structure masks
    ALLOWED_TYPES: ClassVar[Set[str]] = {'airways', 'vessels'}
    groups: List[FineStructureMaskGroup] = Field(default_factory=list)

    @model_validator(mode='before')
    @classmethod
    def _coerce_from_list(cls, value: Any):
        if isinstance(value, cls):
            return value
        if value is None:
            return {"groups": []}
        if isinstance(value, list):
            return {"groups": value}
        raise ValueError('Fine structure masks must be a list of groups: [ [targets, [module, function, kwargs]], ... ].')

    @model_validator(mode='after')
    def _validate_allowed_types(self):
        """Validate that only airways and vessels segmentations are configured."""
        for group in self.groups:
            for fname in group.targets:
                fname_lower = fname.lower()
                if not any(allowed in fname_lower for allowed in self.ALLOWED_TYPES):
                    raise ValueError(
                        f'Fine structure masks are only supported for airways and vessels. '
                        f'Got: "{fname}". Allowed types: {self.ALLOWED_TYPES}'
                    )
        return self

    @model_serializer(mode='plain')
    def _serialize(self) -> List[Any]:
        return [group._serialize() for group in self.groups]

    def iter_groups(self) -> Iterable[FineStructureMaskGroup]:
        return iter(self.groups)

    def target_fnames(self) -> List[str]:
        ordered: List[str] = []
        for group in self.groups:
            for target in group.targets:
                if target not in ordered:
                    ordered.append(target)
        return ordered

    def mask_function_label(self) -> str:
        if len(self.groups) == 1:
            return self.groups[0].mask_function
        if len(self.groups) == 0:
            return 'none'
        return 'combined'

    def has_any_masks(self) -> bool:
        """Check if any fine structure masks are configured."""
        return len(self.groups) > 0


class DataConfig(ConfigBase):
    segmentation_fnames: Tuple[str,...]
    include_datasets_for_training: Tuple[str, ...] = ()
    fine_structure_masks: Optional[FineStructureMasksConfig] = None
    pleura_edge_distance_map: bool = False
    airway_signed_edt_distance_map: bool = False
    airway_signed_edt_lower_cap: float = -20.0
    vessel_signed_edt_distance_map: bool = False
    vessel_signed_edt_lower_cap: float = -20.0
    sampling_center_source: Literal["segmentation", "skeleton"] = "segmentation"
    lesions_rule: Optional[DynamicFunction[[Path, List[Path]], None]] = None
    orientation: str
    patch_size: Tuple[int, int, int]
    spacing: Optional[Tuple[float, float, float]]
    num_patches_per_label: Optional[Dict[str, int]]
    num_bg_patches: Optional[int]
    num_offline_augs: int
    min_voxel_count: int = 10
    sample_weights_fname: str = 'class-weights.json'
    sample_weight_source: Optional[str] = None
    sample_min_weight: float = 0.1

    @model_validator(mode='after')
    def _validate_signed_edt_caps(self):
        if self.airway_signed_edt_lower_cap > 0:
            raise ValueError('airway_signed_edt_lower_cap must be non-positive.')
        if self.vessel_signed_edt_lower_cap > 0:
            raise ValueError('vessel_signed_edt_lower_cap must be non-positive.')
        return self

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
    auxiliary_output_channels: int = 0

    @model_validator(mode='after')
    def _validate_auxiliary_output_channels(self):
        if self.auxiliary_output_channels < 0:
            raise ValueError('net.auxiliary_output_channels must be non-negative.')
        return self


class TrainConfig(ConfigBase):
    max_num_train_cases: Optional[int]
    max_epochs: int
    train_ratio: float
    lr: float
    weight_decay: float = 0
    batch_size: int
    use_offline_augs: bool
    ignore_empty_channels: bool
    precision: Optional[Union[int, str]] = None
    deep_supervision_weight_mode: Optional[Literal["same", "exp", "two"]]
    pretrained_experiment_name: Optional[str] = None
    augmentations: List[Tuple[float, DynamicFunction[[TensorDict], None]]]
    losses: List[Tuple[List[float], DynamicObject[torch.nn.Module]]]
    smooth_gt_masks: bool = False
    binary_mode: bool = Field(default=False, description='Enable sigmoid-based binary segmentation. Requires exactly one segmentation class (no background channel).')

    @model_validator(mode='after')
    def filter_augs_and_losses(self):
        self.augmentations = [(prob, aug) for (prob, aug) in self.augmentations if prob > 0.0]
        #self.losses = [(class_weights, loss) for (class_weights, loss) in self.losses if all(class_weights > 0.0)]
        self.losses = [(class_weights, loss) for (class_weights, loss) in self.losses if any(cw > 0.0 for cw in class_weights)]

        return self


class InferenceConfig(ConfigBase):
    """Inference options for the always-on sliding-window prediction path."""

    min_blob_size_mmc: Optional[float] = None
    background_down_weight_factor: float = 1.0
    perform_postprocessing_clearml_metrics: bool = True


class Config(ConfigBase):
    data: DataConfig
    net: NetConfig
    train: TrainConfig
    infer: InferenceConfig

    @property
    def num_segmentation_channels(self) -> int:
        return 1 if self.train.binary_mode else self.data.num_classes

    @property
    def num_output_channels(self) -> int:
        return self.num_segmentation_channels + self.net.auxiliary_output_channels

    @model_validator(mode='after')
    def _validate_binary_mode(self):
        if self.train.binary_mode and len(self.data.segmentation_fnames) != 1:
            raise ValueError('train.binary_mode=True requires exactly one entry in data.segmentation_fnames.')
        uses_edge_loss = any(
            loss.__class__.__name__ == 'EdgeWeightedFNLoss'
            for _, (_, loss, _) in self.train.losses
        )
        if uses_edge_loss and not self.data.pleura_edge_distance_map:
            raise ValueError('EdgeWeightedFNLoss requires data.pleura_edge_distance_map=True. Regenerate prepared data after enabling it.')

        prepared_edt_maps = {
            'airway-signed-edt-distance-map': self.data.airway_signed_edt_distance_map,
            'vessel-signed-edt-distance-map': self.data.vessel_signed_edt_distance_map,
        }
        signed_edt_loss_names = {
            'AirwaySignedEDTSmoothL1Loss',
            'SignedEDTSmoothL1Loss',
        }
        for class_weights, (_, loss, loss_kwargs) in self.train.losses:
            loss_name = loss.__class__.__name__
            if self.net.auxiliary_output_channels > 0:
                expected_lengths = {self.num_segmentation_channels, self.num_output_channels}
                if len(class_weights) not in expected_lengths:
                    raise ValueError(
                        'Loss class weight vectors must match either segmentation output channels or total output channels when auxiliary outputs are configured, '
                        f'got {len(class_weights)} weights for {self.num_segmentation_channels} segmentation outputs and {self.num_output_channels} total outputs.'
                    )
            if loss_name in signed_edt_loss_names:
                distance_map_key = loss_kwargs.get('distance_map_key', 'airway-signed-edt-distance-map')
                if not prepared_edt_maps.get(distance_map_key, False):
                    raise ValueError(
                        f'{loss_name} requires prepared EDT map {distance_map_key}. '
                        'Regenerate prepared data after enabling it.'
                    )
                if len(class_weights) != self.num_output_channels:
                    raise ValueError(
                        f'{loss_name} class weights must match total output channels, '
                        f'got {len(class_weights)} weights for {self.num_output_channels} outputs.'
                    )
                for channel in loss_kwargs.get('target_channels') or [0]:
                    if channel < 0 or channel >= self.num_output_channels:
                        raise ValueError(
                            f'{loss_name} target channel {channel} is outside '
                            f'the configured output channels [0, {self.num_output_channels - 1}].'
                        )
        return self


# Update JSON schema every time this module gets imported
with Path(__file__).parents[1].joinpath('config', 'schema.json').open('wt') as f:
    json.dump(Config.model_json_schema(), f, indent=2)
