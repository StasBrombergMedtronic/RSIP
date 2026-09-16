from typing import Optional, Tuple, Literal, List, Dict, Any, Union, Callable, ClassVar, Set, Iterable
from functools import partial
import json
import math
from pathlib import Path
from importlib import import_module

from pydantic import model_validator, model_serializer, PrivateAttr, Field, ValidationInfo
import torch

from rsip.src.typings import TensorDict
from rsip.src.utils.config_base import ConfigBase, DynamicFunction, DynamicObject
from rsip.src.utils.label_utils import (
    get_label_indices_from_fnames,
    validate_label_names_have_no_ambiguous_substrings,
)
from rsip.src.utils.pytorch.losses import AuxiliaryOutputLoss
from rsip.src.utils.volumes.context import normalize_context_patch_scale
from rsip.src.data.keys import PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP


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

    _mask_callable: Optional[Callable[[torch.Tensor],
                                      torch.Tensor]] = PrivateAttr(default=None)

    @model_validator(mode='before')
    @classmethod
    def _coerce_from_sequence(cls, value: Any):
        if isinstance(value, cls):
            return value
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError(
                    'Fine structure mask group entries must have exactly two elements: [targets, mask].')
            targets, mask = value
            if not isinstance(targets, (list, tuple, set)):
                targets = [targets]
            if not isinstance(mask, (list, tuple)) or len(mask) != 3:
                raise ValueError(
                    'Fine structure mask entry must be [module, function, kwargs].')
            module_name, func_name, kwargs = mask
            if not isinstance(module_name, str) or not isinstance(func_name, str) or not isinstance(kwargs, dict):
                raise TypeError(
                    'Fine structure mask entry must be [str, str, dict].')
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
            raise RuntimeError(
                f'Mask function "{self.mask_module}.{self.mask_function}" was not initialized.')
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
        raise ValueError(
            'Fine structure masks must be a list of groups: [ [targets, [module, function, kwargs]], ... ].')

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


class InstanceAnnotationsConfig(ConfigBase):
    source: DynamicObject[Any]
    classifier: DynamicObject[Any]
    box_target: DynamicObject[Any]

    @property
    def source_object(self) -> Any:
        return self.source[1]

    @property
    def classifier_object(self) -> Any:
        return self.classifier[1]

    @property
    def box_target_object(self) -> Any:
        return self.box_target[1]

    @model_validator(mode='after')
    def _validate_interfaces(self):
        if not getattr(self.source_object, 'required_filenames', ()) or not callable(getattr(self.source_object, 'load', None)):
            raise ValueError('Instance annotation source must expose required_filenames and load().')
        if not callable(self.classifier_object):
            raise ValueError('Instance annotation classifier must be callable.')
        if not callable(self.box_target_object):
            raise ValueError('Instance annotation box target must be callable.')
        return self


class PeriodicCheckpointsConfig(ConfigBase):
    start_epoch: int
    every_n_epochs: int

    @model_validator(mode='after')
    def _validate_values(self):
        if self.start_epoch < 1 or self.every_n_epochs < 1:
            raise ValueError('Periodic checkpoint epochs must be positive.')
        return self


class SlidingWindowConfig(ConfigBase):
    overlap_size: Tuple[int, int, int]
    batch_size: int

    @model_validator(mode='after')
    def _validate_values(self):
        if self.batch_size <= 0 or any(value < 0 for value in self.overlap_size):
            raise ValueError('Sliding-window batch size must be positive and overlap must be non-negative.')
        return self


class DetectionInferenceConfig(ConfigBase):
    candidate_score_threshold: float
    candidate_top_k: int
    candidate_nms_iou_threshold: float
    candidate_keep_per_class: int
    final_score_threshold: Union[float, Tuple[float, ...]]
    final_nms_iou_threshold: float
    final_top_k_per_class: int

    @model_validator(mode='after')
    def _validate_values(self):
        if min(self.candidate_top_k, self.candidate_keep_per_class, self.final_top_k_per_class) <= 0:
            raise ValueError('Detection top-k values must be positive.')
        thresholds = ((self.final_score_threshold,) if isinstance(self.final_score_threshold, float)
                      else self.final_score_threshold)
        for name, value in {
            'candidate_score_threshold': self.candidate_score_threshold,
            'candidate_nms_iou_threshold': self.candidate_nms_iou_threshold,
            'final_nms_iou_threshold': self.final_nms_iou_threshold,
            **{f'final_score_threshold[{index}]': threshold for index, threshold in enumerate(thresholds)},
        }.items():
            if not 0 <= value <= 1:
                raise ValueError(f'{name} must be in [0, 1].')
        return self

    def score_thresholds(self, num_classes: int) -> tuple[float, ...]:
        if isinstance(self.final_score_threshold, float):
            return (self.final_score_threshold,) * num_classes
        if len(self.final_score_threshold) != num_classes:
            raise ValueError(
                'infer.detection.final_score_threshold list must match data.segmentation_fnames length.')
        return self.final_score_threshold


class MaskRefinementConfig(ConfigBase):
    """Proposal-gated semantic segmentation settings."""

    box_expansion_factor: float = 1.25

    @model_validator(mode='after')
    def _validate_values(self):
        if self.box_expansion_factor < 1.0:
            raise ValueError('Mask-refinement box_expansion_factor must be at least 1.')
        return self


class EdtMapsConfig(ConfigBase):
    pleura_edge_distance_map: bool = False
    pleura_signed_edt_distance_map: bool = False
    pleura_signed_edt_lower_cap: float = -20.0
    airway_signed_edt_distance_map: bool = False
    airway_signed_edt_lower_cap: float = -20.0
    vessel_signed_edt_distance_map: bool = False
    vessel_signed_edt_lower_cap: float = -20.0

    @model_validator(mode='after')
    def _validate_signed_edt_caps(self):
        if self.pleura_signed_edt_lower_cap > 0:
            raise ValueError(
                'pleura_signed_edt_lower_cap must be non-positive.')
        if self.airway_signed_edt_lower_cap > 0:
            raise ValueError(
                'airway_signed_edt_lower_cap must be non-positive.')
        if self.vessel_signed_edt_lower_cap > 0:
            raise ValueError(
                'vessel_signed_edt_lower_cap must be non-positive.')
        return self


class DataConfig(ConfigBase):
    segmentation_fnames: Tuple[str, ...] = Field(
        description=(
            'Segmentation label files available in prepared data. When '
            'target_segmentation_fnames is not set, these labels are also the '
            'model output labels, preserving the legacy behavior.'
        ),
    )
    target_segmentation_fnames: Optional[Tuple[str, ...]] = Field(
        default=None,
        description=(
            'Optional subset of segmentation_fnames to use as model output '
            'labels. Leave null to output all segmentation_fnames.'
        ),
    )
    # Omitted from legacy segmentation configs so their prepared-data identity remains unchanged.
    pipeline_kind: Literal['segmentation', 'detection-based'] = 'segmentation'
    include_datasets_for_training: Tuple[str, ...] = ()
    fine_structure_masks: Optional[FineStructureMasksConfig] = None
    edt_maps: EdtMapsConfig = Field(default_factory=EdtMapsConfig)
    sampling_center_source: Literal["segmentation",
                                    "skeleton"] = "segmentation"
    lesions_rule: Optional[DynamicFunction[[Path, List[Path]], None]] = None
    orientation: str
    patch_size: Tuple[int, int, int]
    spacing: Optional[Tuple[float, float, float]]
    num_patches_per_label: Optional[Dict[str, int]] = None
    num_bg_patches: Optional[int] = None
    lower_sampling: Optional[int] = None
    num_offline_augs: int = 0
    min_voxel_count: int = 10
    sample_weights_fname: str = 'class-weights.json'
    sample_weight_source: Optional[str] = None
    sample_min_weight: float = 0.1
    context_patch_scale: Optional[Union[float,
                                        Tuple[float, float, float]]] = None

    @model_validator(mode='before')
    @classmethod
    def _coerce_context_patch_scale(cls, value: Any):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict) and value.get('context_patch_scale') is not None:
            value = dict(value)
            value['context_patch_scale'] = normalize_context_patch_scale(
                value['context_patch_scale'])
        return value
    instance_annotations: Optional[InstanceAnnotationsConfig] = None
    preprocessor: Optional[DynamicObject[Any]] = None

    @model_serializer(mode='wrap')
    def _serialize(self, handler):
        data = handler(self)
        if 'pipeline_kind' not in self.model_fields_set:
            data.pop('pipeline_kind', None)
        if self.instance_annotations is None:
            data.pop('instance_annotations', None)
        if self.preprocessor is None:
            data.pop('preprocessor', None)
        return data

    @model_validator(mode='after')
    def _validate_context_patch_scale(self):
        self.context_patch_scale = normalize_context_patch_scale(
            self.context_patch_scale)
        return self

    @model_validator(mode='after')
    def _validate_lower_sampling(self):
        if self.lower_sampling is not None and self.lower_sampling < 0:
            raise ValueError('lower_sampling must be non-negative.')
        return self

    @model_validator(mode='after')
    def _validate_target_segmentation_fnames(self):
        # Mixed-mode payloads are rejected by Config with a more actionable
        # pipeline-kind error; apply filename matching rules only to a pure
        # segmentation data block.
        if (self.pipeline_kind == 'segmentation'
                and self.instance_annotations is None
                and self.preprocessor is None):
            validate_label_names_have_no_ambiguous_substrings(
                self.segmentation_fnames)

        if self.target_segmentation_fnames is None:
            return self

        if len(self.target_segmentation_fnames) == 0:
            raise ValueError(
                'target_segmentation_fnames must not be empty when provided.')

        get_label_indices_from_fnames(
            self.segmentation_fnames,
            list(self.target_segmentation_fnames),
        )
        return self

    @model_validator(mode='after')
    def _validate_instance_detection_config(self):
        if len(set(self.segmentation_fnames)) != len(self.segmentation_fnames):
            raise ValueError('data.segmentation_fnames must be unique.')
        if self.preprocessor is not None:
            preprocessor = self.preprocessor[1]
            required = ('required_filenames', 'dilate_roi', 'crop', 'preprocess', 'pad_value')
            if any(not hasattr(preprocessor, name) for name in required):
                raise ValueError(f'data.preprocessor must expose {required}.')
        return self

    @property
    def num_classes(self) -> int:
        return len(self.segmentation_fnames) + 1  # +1 for background


class AdditionalInputConfig(ConfigBase):
    builder_module: str
    builder_name: str
    builder_kwargs: Dict[str, Any] = Field(default_factory=dict)
    preprocess_with_conv: bool = False

    _builder_callable: Callable[..., torch.Tensor] = PrivateAttr(default=None)

    @model_validator(mode='before')
    @classmethod
    def _coerce_from_sequence(cls, value: Any):
        if isinstance(value, cls):
            return value
        if isinstance(value, (list, tuple)):
            if len(value) != 3:
                raise ValueError(
                    'Additional input entries must have exactly three elements: [module, function, kwargs].')
            module_name, func_name, kwargs = value
            if not isinstance(module_name, str) or not isinstance(func_name, str) or not isinstance(kwargs, dict):
                raise TypeError(
                    'Additional input entry must be [str, str, dict].')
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

    def build(self, batch: Dict[str, Any], tensor: torch.Tensor) -> torch.Tensor:
        if self._builder_callable is None:
            raise RuntimeError(
                f'Additional input builder "{self.builder_module}.{self.builder_name}" was not initialized.')
        return self._builder_callable(batch, tensor)

    @property
    def is_context_patch_channel(self) -> bool:
        return (
            self.builder_module == 'rsip.src.models.additional_input_channels'
            and self.builder_name == 'build_context_patch_channel'
        )


class NetConfig(ConfigBase):
    net_type: Literal["DynUNet", "MedNeXt", "UNeXt", "UNeXt_S", "CPMNetV2"]
    net_kwargs: Dict[str, Any]
    additional_input_channels: Tuple[AdditionalInputConfig, ...] = ()
    auxiliary_output_channels: int = 0

    @model_validator(mode='after')
    def _validate_auxiliary_output_channels(self):
        if self.auxiliary_output_channels < 0:
            raise ValueError(
                'net.auxiliary_output_channels must be non-negative.')
        return self


class TrainConfig(ConfigBase):
    max_num_train_cases: Optional[int] = None
    max_epochs: int
    train_ratio: float
    lr: float
    weight_decay: float = 0
    batch_size: int
    use_offline_augs: bool = False
    ignore_empty_channels: bool = False
    precision: Optional[Union[int, str]] = None
    deep_supervision_weight_mode: Optional[Literal["same", "exp", "two"]] = None
    pretrained_experiment_name: Optional[str] = None
    freeze_detection: bool = False
    augmentations: List[Tuple[float, DynamicFunction[[TensorDict], None]]] = Field(default_factory=list)
    losses: List[Tuple[Union[float, List[float]], DynamicObject[torch.nn.Module]]] = Field(default_factory=list)
    smooth_gt_masks: bool = False
    binary_mode: bool = Field(
        default=False,
        description='Enable sigmoid-based binary segmentation. Requires exactly one model output segmentation label (no background channel).',
    )
    stage_name: Optional[str] = None
    stage_loss_multipliers: Optional[Dict[str, List[float]]] = None
    instance_sampling: Optional[DynamicObject[Any]] = None
    # ``None`` deliberately means "use the data module's established default".
    num_workers: Optional[int] = None

    full_scan_metrics_every_n_epochs: int = Field(
        default=1,
        gt=0,
        description=(
            'Run ClearML full-scan prediction metrics every N completed epochs. '
            'For example, 10 runs at epochs 9, 19, 29, and so on.'
        ),
    )
    use_lung_gt_in_full_scan_clearml_callback: bool = Field(
        default=False,
        description=(
            'For detection training only, crop ClearML full-scan callback inputs '
            'to the verified sibling lung_tissue_seg.nii.gz mask before prediction. '
            'Metrics and uploaded callback predictions remain in crop geometry; '
            'this does not affect normal inference.'
        ),
    )

    scheduler: Optional[DynamicFunction[..., Any]] = None
    periodic_checkpoints: Optional[PeriodicCheckpointsConfig] = None

    @model_serializer(mode='wrap')
    def _serialize(self, handler):
        data = handler(self)
        for name in ('instance_sampling', 'scheduler', 'periodic_checkpoints'):
            if data.get(name) is None:
                data.pop(name, None)
        if self.num_workers is None:
            data.pop('num_workers', None)

        if 'full_scan_metrics_every_n_epochs' not in self.model_fields_set:
            data.pop('full_scan_metrics_every_n_epochs', None)
        if 'use_lung_gt_in_full_scan_clearml_callback' not in self.model_fields_set:
            data.pop('use_lung_gt_in_full_scan_clearml_callback', None)
        if 'freeze_detection' not in self.model_fields_set:
            data.pop('freeze_detection', None)
        return data

    @model_validator(mode='after')
    def filter_augs_and_losses(self):
        self.augmentations = [(prob, aug) for (prob, aug) in self.augmentations if prob > 0.0]
        self.losses = [
            (weight, loss) for weight, loss in self.losses
            if (weight > 0 if isinstance(weight, (int, float)) else any(value > 0 for value in weight))
        ]

        if self.stage_name is not None and self.stage_loss_multipliers is not None:
            if self.stage_name not in self.stage_loss_multipliers:
                raise ValueError(
                    f'stage_name "{self.stage_name}" was not found in stage_loss_multipliers keys {list(self.stage_loss_multipliers)}.')
            if len(self.stage_loss_multipliers[self.stage_name]) != len(self.losses):
                raise ValueError(
                    f'stage_loss_multipliers[{self.stage_name!r}] must have exactly {len(self.losses)} entries, '
                    f'got {len(self.stage_loss_multipliers[self.stage_name])}.'
                )
        if self.num_workers is not None and self.num_workers < 0:
            raise ValueError('train.num_workers must be non-negative.')
        if self.full_scan_metrics_every_n_epochs <= 0:
            raise ValueError('train.full_scan_metrics_every_n_epochs must be positive.')

        return self


class InferenceConfig(ConfigBase):
    """Inference options for the always-on sliding-window prediction path.

    `segmentation_weights` is an optional vector of per-channel multipliers
    applied to segmentation probabilities before argmax. Its length must match
    the number of segmentation prediction channels, including background.
    For example, `[1, 0.1, 10]` keeps background unchanged, reduces pleura, and
    boosts vessels for a 3-channel `(background, pleura, vessels)` model.

    The old `background_down_weight_factor` field is intentionally rejected.
    Convert a legacy scalar `x` to `segmentation_weights: [1 / x, 1, ...]`,
    with one entry for each segmentation channel. Convert a legacy vector by
    renaming the field and keeping the values unchanged.
    """

    min_blob_size_mmc: Optional[float] = None
    minimum_inference_spacing: Optional[
        Union[float, Tuple[float, float, float]]
    ] = Field(
        default=None,
        description=(
            'Optional prediction-time voxel spacing floor. When data.spacing is '
            'null and an input scan has any spacing value below this floor, the '
            'scan is resampled only on those axes before inference and outputs '
            'are restored to the original grid before saving/postprocessing. '
            'A scalar value applies to the third spacing coordinate only.'
        ),
    )
    segmentation_weights: Optional[Tuple[float, ...]] = Field(
        default=None,
        description=(
            'Optional per-channel segmentation probability multipliers. Provide '
            'one value per segmentation output channel, including background. '
            'For example, [1, 0.1, 10] keeps background unchanged, lowers '
            'pleura, and boosts vessels for a 3-channel model.'
        ),
    )
    perform_postprocessing_clearml_metrics: bool = True
    sliding_window: Optional[SlidingWindowConfig] = None
    detection: Optional[DetectionInferenceConfig] = None
    mask_refinement: Optional[MaskRefinementConfig] = None

    @model_serializer(mode='wrap')
    def _serialize(self, handler):
        data = handler(self)
        if self.sliding_window is None:
            data.pop('sliding_window', None)
        if self.detection is None:
            data.pop('detection', None)
        if self.mask_refinement is None:
            data.pop('mask_refinement', None)
        return data

    @model_validator(mode='before')
    @classmethod
    def _coerce_minimum_inference_spacing(cls, value: Any):
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            return value

        spacing = value.get('minimum_inference_spacing')
        if spacing is None:
            return value

        value = dict(value)
        if isinstance(spacing, (int, float)):
            value['minimum_inference_spacing'] = float(spacing)
        elif isinstance(spacing, (list, tuple)):
            if len(spacing) != 3:
                raise ValueError(
                    'infer.minimum_inference_spacing must be a scalar or exactly three spacing values.')
            value['minimum_inference_spacing'] = tuple(
                float(spacing_value) for spacing_value in spacing)
        return value

    @model_validator(mode='before')
    @classmethod
    def _reject_legacy_background_down_weight_factor(cls, value: Any):
        if isinstance(value, dict) and 'background_down_weight_factor' in value:
            legacy_value = value['background_down_weight_factor']
            if isinstance(legacy_value, (int, float)):
                replacement = f'[1 / {legacy_value}, 1.0, ...]'
            else:
                replacement = str(legacy_value)
            raise ValueError(
                'infer.background_down_weight_factor was renamed to '
                'infer.segmentation_weights, and scalar background weighting is '
                'no longer supported. Use a vector with one value per segmentation '
                'output channel, including background. If the old value was a '
                f'scalar x, use [1 / x, 1.0, ...] (for this value: {replacement}). '
                'If the old value was already a vector, rename the key to '
                'infer.segmentation_weights and keep the vector values unchanged.'
            )
        return value

    @model_validator(mode='after')
    def _validate_minimum_inference_spacing(self):
        if self.minimum_inference_spacing is None:
            return self

        spacings = (
            (self.minimum_inference_spacing,)
            if isinstance(self.minimum_inference_spacing, (int, float))
            else self.minimum_inference_spacing
        )
        if any(
            not math.isfinite(spacing) or spacing <= 0
            for spacing in spacings
        ):
            raise ValueError(
                'infer.minimum_inference_spacing values must be finite and positive.')
        return self


class Config(ConfigBase):
    data: DataConfig
    net: NetConfig
    train: TrainConfig
    infer: InferenceConfig

    @property
    def output_segmentation_fnames(self) -> Tuple[str, ...]:
        return self.data.target_segmentation_fnames or self.data.segmentation_fnames

    @property
    def target_segmentation_fnames(self) -> Tuple[str, ...]:
        return self.output_segmentation_fnames

    @property
    def output_segmentation_label_indices(self) -> Tuple[int, ...]:
        return get_label_indices_from_fnames(
            self.data.segmentation_fnames,
            list(self.output_segmentation_fnames),
        )

    @property
    def target_segmentation_label_indices(self) -> Tuple[int, ...]:
        return self.output_segmentation_label_indices

    @property
    def num_segmentation_channels(self) -> int:
        return 1 if self.train.binary_mode else len(self.output_segmentation_fnames) + 1

    @property
    def num_output_channels(self) -> int:
        return self.num_segmentation_channels + self.net.auxiliary_output_channels

    @property
    def uses_context_patch_input(self) -> bool:
        return any(channel.is_context_patch_channel
                   for channel in self.net.additional_input_channels)

    @model_validator(mode='after')
    def _validate_binary_mode(self, info: ValidationInfo):
        context_channel_count = sum(
            channel.is_context_patch_channel
            for channel in self.net.additional_input_channels)
        if context_channel_count > 1:
            raise ValueError(
                'net.additional_input_channels may contain build_context_patch_channel only once.')
        if context_channel_count and self.data.context_patch_scale is None:
            raise ValueError(
                'net.additional_input_channels requests build_context_patch_channel, but '
                'data.context_patch_scale is null. Set context_patch_scale so preparation '
                'can generate context-image files.')
        if self.data.context_patch_scale is not None and not context_channel_count:
            import warnings
            warnings.warn(
                'data.context_patch_scale generates prepared context-image files but no '
                'build_context_patch_channel appears in net.additional_input_channels; '
                'the context input will not be used. Add '
                '["rsip.src.models.additional_input_channels", '
                '"build_context_patch_channel", {}] to enable it.',
                UserWarning,
                stacklevel=2,
            )
        if self.train.binary_mode and len(self.output_segmentation_fnames) != 1:
            raise ValueError(
                'train.binary_mode=True requires exactly one model output segmentation label. '
                'Set data.target_segmentation_fnames to one label, or provide exactly one entry in data.segmentation_fnames.')
        validate_prepared_training_data = True
        if info.context is not None:
            validate_prepared_training_data = info.context.get(
                'validate_prepared_training_data', True)

        is_cpmnet = self.net.net_type == 'CPMNetV2'
        is_detection = self.data.pipeline_kind == 'detection-based'
        segmentation_head = self.net.net_kwargs.get('segmentation_head')
        has_segmentation_head = segmentation_head is not None
        if has_segmentation_head and not isinstance(segmentation_head, dict):
            raise ValueError('net.net_kwargs.segmentation_head must be an object when configured.')
        detection_fields = {
            'data.instance_annotations': self.data.instance_annotations,
            'data.preprocessor': self.data.preprocessor,
            'train.instance_sampling': self.train.instance_sampling,
            'infer.sliding_window': self.infer.sliding_window,
            'infer.detection': self.infer.detection,
        }
        uses_instance_detection = (
            any(value is not None for value in detection_fields.values())
            or self.infer.mask_refinement is not None
        )
        has_scalar_loss = any(isinstance(weight, (int, float)) for weight, _ in self.train.losses)
        if is_detection:
            if not is_cpmnet:
                raise ValueError('data.pipeline_kind="detection-based" requires CPMNetV2.')
            if self.data.target_segmentation_fnames is not None:
                raise ValueError('Instance detection does not support data.target_segmentation_fnames; use data.segmentation_fnames for all detector classes.')
            required = detection_fields
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f'Instance detection requires all generic component fields; missing {missing}.')
            if self.data.spacing is None:
                raise ValueError('Instance detection requires an explicit data.spacing.')
            if self.train.binary_mode or self.net.auxiliary_output_channels:
                raise ValueError('Instance detection does not use binary_mode or auxiliary_output_channels.')
            scalar_losses = [
                loss for weight, (_, loss, _) in self.train.losses
                if isinstance(weight, (int, float))
            ]
            segmentation_losses = [
                (weight, loss) for weight, (_, loss, _) in self.train.losses
                if not isinstance(weight, (int, float))
            ]
            if not scalar_losses:
                raise ValueError('Instance detection requires at least one scalar CPMDetectionLoss entry.')
            from rsip.src.models.cpmnetv2 import CPMDetectionLoss, DetectionSegmentationConsistencyLoss
            if not any(isinstance(loss, CPMDetectionLoss) for loss in scalar_losses):
                raise ValueError('Instance detection requires at least one scalar CPMDetectionLoss entry.')
            if any(not isinstance(loss, (CPMDetectionLoss, DetectionSegmentationConsistencyLoss))
                   for loss in scalar_losses):
                raise ValueError(
                    'Scalar detection losses must instantiate CPMDetectionLoss or '
                    'DetectionSegmentationConsistencyLoss.')
            if (any(isinstance(loss, DetectionSegmentationConsistencyLoss) for loss in scalar_losses)
                    and not (is_cpmnet and has_segmentation_head)):
                raise ValueError(
                    'DetectionSegmentationConsistencyLoss requires CPMNetV2 with '
                    'net.net_kwargs.segmentation_head.')
            if has_segmentation_head:
                if self.infer.mask_refinement is None:
                    raise ValueError('CPMNetV2 segmentation_head requires infer.mask_refinement.')
                if not segmentation_losses:
                    raise ValueError(
                        'CPMNetV2 segmentation_head requires at least one class-vector segmentation loss.')
                expected_channels = len(self.data.segmentation_fnames) + 1
                for weights, _ in segmentation_losses:
                    if len(weights) != expected_channels:
                        raise ValueError(
                            'Detection-based segmentation loss vectors must match background plus '
                            f'data.segmentation_fnames ({expected_channels} channels).')
                if (self.infer.segmentation_weights is not None
                        and len(self.infer.segmentation_weights) != expected_channels):
                    raise ValueError(
                        'infer.segmentation_weights must match background plus '
                        f'data.segmentation_fnames ({expected_channels} channels).')
                if self.train.freeze_detection and not self.train.pretrained_experiment_name:
                    raise ValueError('train.freeze_detection=True requires train.pretrained_experiment_name.')
            else:
                if segmentation_losses:
                    raise ValueError(
                        'Detection-only CPMNetV2 does not accept class-vector segmentation losses; '
                        'configure net.net_kwargs.segmentation_head first.')
                if self.infer.mask_refinement is not None:
                    raise ValueError(
                        'infer.mask_refinement requires net.net_kwargs.segmentation_head.')
                if self.train.freeze_detection:
                    raise ValueError('train.freeze_detection requires net.net_kwargs.segmentation_head.')
            annotations = self.data.instance_annotations
            assert annotations is not None and self.infer.detection is not None and self.infer.sliding_window is not None
            classifier_classes = getattr(annotations.classifier_object, 'num_classes', None)
            if classifier_classes is not None and classifier_classes != len(self.data.segmentation_fnames):
                raise ValueError('Instance classifier class count must match data.segmentation_fnames.')
            self.infer.detection.score_thresholds(len(self.data.segmentation_fnames))
            sampler = self.train.instance_sampling[1] if self.train.instance_sampling is not None else None
            for field_name, overlap in {
                'train.instance_sampling.crop_grid_overlap': getattr(sampler, 'crop_grid_overlap', ()),
                'infer.sliding_window.overlap_size': self.infer.sliding_window.overlap_size,
            }.items():
                if any(value < 0 or value >= patch for value, patch in zip(overlap, self.data.patch_size)):
                    raise ValueError(f'{field_name} values must be non-negative and smaller than data.patch_size.')
            preprocessor = self.data.preprocessor[1]
            if len(tuple(preprocessor.required_filenames)) != 1:
                raise ValueError('The current detection preprocessor must expose exactly one required sibling filename.')
        else:
            if is_cpmnet:
                raise ValueError('net.net_type="CPMNetV2" requires data.pipeline_kind="detection-based".')
            if self.train.freeze_detection:
                raise ValueError('train.freeze_detection is supported only by detection-based CPMNetV2.')
            if uses_instance_detection:
                raise ValueError(
                    'data.pipeline_kind="segmentation" does not accept instance annotations, a detection preprocessor, '
                    'instance sampling, or detection inference settings.')
            if self.train.scheduler is not None or self.train.periodic_checkpoints is not None:
                raise ValueError('scheduler and periodic_checkpoints are currently detection-based training settings.')
            if has_scalar_loss:
                raise ValueError('Segmentation losses require per-output-channel weight vectors; scalar composite losses are detection-based only.')
        if is_cpmnet:
            first_stride = tuple(self.net.net_kwargs.get('first_stride', (2, 2, 2)))
            if len(first_stride) != 3 or any(not isinstance(value, int) or value <= 0 for value in first_stride):
                raise ValueError('CPMNetV2 net.net_kwargs.first_stride must contain three positive integers.')
            if any(patch % (stride * 8) for patch, stride in zip(self.data.patch_size, first_stride)):
                raise ValueError('CPMNetV2 data.patch_size must be divisible by first_stride * 8 on every axis.')
            downsample_rate = self.net.net_kwargs.get('downsample_rate', 4)
            if downsample_rate not in {1, 2, 4}:
                raise ValueError('CPMNetV2 net.net_kwargs.downsample_rate must be one of 1, 2, or 4.')
            # Old project configs and Lightning hparams predate this field.
            # Preserve their full-width rate-1 architecture by default.
            reduce_largest_feature_map_rate = self.net.net_kwargs.setdefault(
                'reduce_largest_feature_map_rate', 1.0)
            if not isinstance(reduce_largest_feature_map_rate, (int, float)) or not 0.0 < reduce_largest_feature_map_rate <= 1.0:
                raise ValueError(
                    'CPMNetV2 net.net_kwargs.reduce_largest_feature_map_rate '
                    'must be in (0, 1].')
        uses_edge_loss = any(
            getattr(loss, 'distance_map_key', None) == PLEURA_EDGE_DISTANCE_MAP
            for weight, (_, loss, _) in self.train.losses if not isinstance(weight, (int, float))
        )
        if validate_prepared_training_data and uses_edge_loss and not self.data.edt_maps.pleura_edge_distance_map:
            raise ValueError(
                'EdgeWeightedFNLoss requires data.edt_maps.pleura_edge_distance_map=True. Regenerate prepared data after enabling it.')

        prepared_distance_maps = {
            PLEURA_EDGE_DISTANCE_MAP: self.data.edt_maps.pleura_edge_distance_map,
            PLEURA_SIGNED_EDT_DISTANCE_MAP: self.data.edt_maps.pleura_signed_edt_distance_map,
            AIRWAY_SIGNED_EDT_DISTANCE_MAP: self.data.edt_maps.airway_signed_edt_distance_map,
            VESSEL_SIGNED_EDT_DISTANCE_MAP: self.data.edt_maps.vessel_signed_edt_distance_map,
        }

        for class_weights, (_, loss, loss_kwargs) in self.train.losses:
            if isinstance(class_weights, (int, float)):
                continue
            if self.net.auxiliary_output_channels > 0:
                expected_lengths = {
                    self.num_segmentation_channels, self.num_output_channels}
                if len(class_weights) not in expected_lengths:
                    raise ValueError(
                        'Loss class weight vectors must match either segmentation output channels or total output channels when auxiliary outputs are configured, '
                        f'got {len(class_weights)} weights for {self.num_segmentation_channels} segmentation outputs and {self.num_output_channels} total outputs.'
                    )

            distance_map_key = getattr(loss, 'distance_map_key', None)
            if distance_map_key is None:
                continue

            if validate_prepared_training_data and distance_map_key in prepared_distance_maps and not prepared_distance_maps[distance_map_key]:
                raise ValueError(
                    f'{loss.__class__.__name__} requires prepared EDT map {distance_map_key}. '
                    'Regenerate prepared data after enabling it.'
                )

            if isinstance(loss, AuxiliaryOutputLoss):
                if len(class_weights) != self.num_output_channels:
                    raise ValueError(
                        f'{loss.__class__.__name__} class weights must match total output channels, '
                        f'got {len(class_weights)} weights for {self.num_output_channels} outputs.'
                    )
                target_channels = list(
                    getattr(loss, 'target_channels', loss_kwargs.get('target_channels') or [0]))
                for channel in target_channels:
                    if channel < 0 or channel >= self.num_output_channels:
                        raise ValueError(
                            f'{loss.__class__.__name__} target channel {channel} is outside '
                            f'the configured output channels [0, {self.num_output_channels - 1}].'
                        )

        return self


# Update JSON schema every time this module gets imported
with Path(__file__).parents[1].joinpath('config', 'schema.json').open('wt') as f:
    json.dump(Config.model_json_schema(), f, indent=2)
