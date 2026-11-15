from typing import List, Tuple, Optional, Union, Any, Sequence
from typing_extensions import Self
from copy import deepcopy
import logging
import math
import time
from pathlib import Path
from pathlib import Path

from useful_types import StrPath
import torch
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage

from rsip.src.centerlines.enums_and_configs import EndpointMethod, TargetMethod

from rsip.src.typings import FileCache, TensorDict
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.memory_utils import clear_cupy_memory_pools
from rsip.src.config import Config
from rsip.src.data import (
    PRED_SEG_INDICES,
    AFFINE,
    FILENAME,
    IMG,
    PRED_SEG_PROBS,
    normalize_orientation,
    normalize_spacing_for_inference as normalize_spacing,
)
from rsip.src.models import SegmentationModule, CPMNetV2Module
from rsip.src.models.prediction import SegmentationWeights, predict_on_preprocessed_sample
from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.utils.volumes.intensity import standardize_HU_values
from rsip.src.utils.volumes.mask_ops import spacing_from_affine

from .postprocessing import post_process_segmentation
from .postprocessing import post_process_segmentation
from .multi_model_prediction_merge import LungBboxPlanner, ModelOutputMerger
from .typings import PipelineSample
from .cpmnetv2_prediction import CPMNetV2Predictor

ModelEntry = Tuple[torch.nn.Module, Config, str]
PredictedEDTSpec = Tuple[int, str]

HU_STANDARDIZED_ATTRIBUTE = '_hu_standardized'
MIN_CT_SLICES = 120
GT_LUNG_FILTER_DILATION_SHAPE = (9, 9, 9)


class SegmentationPipeline:
    def __init__(
            self,
            gpu: int,
            cache: Optional[FileCache] = None,
            purge_cache: bool | None = False,
            compute_centerlines: bool | None = None,
            split_lesions_to_ccs: bool | None = None,
            perform_postprocessing: bool = True,
            debug_outputs: bool = False,
            filter_with_lung_tissue_gt_fallback: bool = True) -> None:

        # Loaded models in execution order: (model_module, resolved_config, model_role_name)
        self._model_entries: List[ModelEntry] = []
        if isinstance(gpu, str) and gpu.startswith('cuda:'):
            self._device = gpu
        else:
            self._device = f'cuda:{gpu}'
        if isinstance(gpu, str) and gpu.startswith('cuda:'):
            self._device = gpu
        else:
            self._device = f'cuda:{gpu}'

        self._cache = cache
        self._read_cache = (self._cache is not None) and (not purge_cache)
        self._write_cache = (self._cache is not None)

        self._main_config = self._main_model = None
        self._main_config_kwargs = {}
        self._additional_model_specs: List[Tuple[Optional[Union[StrPath, Config]],
                                                 Optional[Union[SegmentationModule, CPMNetV2Module, StrPath]], Optional[str], dict[str, Any]]] = []
        self._output_merger = ModelOutputMerger()
        self._lung_bbox_planner = LungBboxPlanner(
            self._device, enabled=perform_postprocessing)
        self._detector_predictor = CPMNetV2Predictor(self._device)

        self.perform_postprocessing = perform_postprocessing
        self.debug_outputs = debug_outputs
        self.filter_with_lung_tissue_gt_fallback = filter_with_lung_tissue_gt_fallback
        self.debug_outputs = debug_outputs
        self.filter_with_lung_tissue_gt_fallback = filter_with_lung_tissue_gt_fallback
        self.compute_centerlines = compute_centerlines
        self._requested_split_lesions_to_ccs = split_lesions_to_ccs
        self._sync_post_processing_flags()

    def __call__(self, sample: PipelineSample) -> None:
        """Run every model in one shared, reoriented working geometry."""
        started = time.perf_counter()
        self._validate_input_sample(sample)
        self._ensure_models_loaded()
        self._configure_output_merger()
        self._ensure_models_on_device()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(torch.device(self._device))
        geometry_started = time.perf_counter()
        orientation = self._model_entries[0][1].data.orientation
        working, invert_orientation = normalize_orientation(
            {IMG: sample.volumes[IMG], AFFINE: sample.affine}, orientation)
        self._validate_reoriented_shape(working[IMG])
        original_working_spatial_shape = tuple(working[IMG].shape[-3:])
        minimum = getattr(self._model_entries[0][1].infer, 'minimum_inference_spacing', None)
        spacing = spacing_from_affine(working[AFFINE])
        target_spacing = None if minimum is None or spacing[-1] >= float(minimum) else (*spacing[:-1], float(minimum))
        if target_spacing is None:
            inverse_spacing = lambda tensor: tensor
        else:
            working, inverse_spacing = self._normalize_spacing(working, target_spacing)
        with log_duration('HU standardization'):
            working[IMG] = standardize_HU_values(working[IMG].squeeze(0).to(torch.int32), device=self._device).unsqueeze(0)
        logging.info(
            'Completed shared geometry/preprocessing in %.2fs; working shape=%s.',
            time.perf_counter() - geometry_started, tuple(working[IMG].shape))

        merged = None
        lesion_mask = torch.zeros_like(working[IMG], dtype=torch.bool)
        lesion_probability = torch.zeros_like(working[IMG], dtype=torch.float32)
        gt_lung_output_filter = None
        lung_mask = None
        bbox = None
        debug = {} if self.debug_outputs else None
        try:
            for model, cfg, name in self._model_entries:
                labels = self._target_segmentation_fnames_from_cfg(cfg)
                roi_slices = bbox if (bbox is not None and name != 'main' and not self._is_detection_config(cfg)) else tuple(slice(0, n) for n in working[IMG].shape[1:])
                if self._is_detection_config(cfg):
                    if lung_mask is None and gt_lung_output_filter is None:
                        gt_lung_output_filter = self._load_verified_gt_lung_filter(
                            sample, working, cfg)
                    indices, roi, records, probabilities = self._detector_predictor.predict(
                        model, cfg, PipelineSample(
                            volumes={IMG: working[IMG]}, affine=working[AFFINE],
                        ),
                        model_name=name, preceding_lung_mask=lung_mask,
                        return_probabilities=True)
                    if debug is not None:
                        debug[name] = {'detections': records}
                    lesion_channel = get_label_index_from_fnames(labels, 'lesion')
                    if lesion_channel is not None:
                        lesion_probability = torch.maximum(
                            lesion_probability,
                            probabilities[lesion_channel:lesion_channel + 1].to(
                                lesion_probability.device),
                        )
                else:
                    indices, _ = self._predict_on_bbox(model, working, roi_slices,
                        patch_size=cfg.data.patch_size, context_patch_scale=(
                            cfg.data.context_patch_scale if cfg.uses_context_patch_input else None),
                        min_blob_size_mmc=cfg.infer.min_blob_size_mmc,
                        segmentation_weights=cfg.infer.segmentation_weights,
                        binary_mode=getattr(cfg.train, 'binary_mode', False),
                        num_segmentation_channels=self._num_segmentation_channels_from_cfg(cfg, getattr(cfg.train, 'binary_mode', False), labels))[:2]
                    roi = torch.zeros_like(indices, dtype=torch.bool)
                    roi[(slice(None),) + roi_slices] = True
                lesion_mask |= self._output_merger.lesion_mask(indices, labels) & roi
                merged = self._output_merger.merge(merged, indices, labels, roi)
                del roi
                if name == 'main' and self.perform_postprocessing:
                    bbox, lung_mask = self._lung_bbox_planner.derive_from_main(indices, list(labels), working,
                        binary_mode=getattr(cfg.train, 'binary_mode', False))
                del indices
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    clear_cupy_memory_pools(self._cuda_device_index())
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            if torch.cuda.is_available():
                clear_cupy_memory_pools(self._cuda_device_index())
            raise MemoryError('GPU memory exhausted during segmentation prediction.') from exc
        if merged is None:
            raise RuntimeError('No model outputs were produced during prediction.')
        lesion_id = self._output_merger.label_id('lesion')
        if lesion_id is not None:
            merged[lesion_mask] = lesion_id
        del lesion_mask
        work_sample = PipelineSample(
            volumes={
                IMG: working[IMG],
                FILENAME: (sample.volumes.get(FILENAME)
                           or (sample.attributes or {}).get('_source_image_filename')),
                PRED_SEG_INDICES: merged,
                # Postprocessing uses the foreground confidence map for lesion
                # filtering.  CPM inference keeps that map separately while
                # merging labels, so rebuild the corresponding two-channel
                # background/lesion probability volume at this boundary.
                PRED_SEG_PROBS: torch.cat(
                    (1.0 - lesion_probability, lesion_probability), dim=0),
            },
            affine=working[AFFINE],
        )
        work_sample.segmentation_fnames = self._output_merger.labels
        if self.perform_postprocessing:
            postprocessing_started = time.perf_counter()
            post_process_segmentation(work_sample, self._output_merger.labels, self.split_lesions_to_ccs,
                                      precomputed_lung_mask=lung_mask, device=self._device)
            if torch.cuda.is_available():
                clear_cupy_memory_pools(self._cuda_device_index())
            logging.info('Completed postprocessing in %.2fs.', time.perf_counter() - postprocessing_started)
        self._cap_nodule_count(work_sample, self._output_merger.labels)
        if gt_lung_output_filter is not None:
            if gt_lung_output_filter.shape != work_sample.volumes[PRED_SEG_INDICES].shape:
                raise RuntimeError(
                    'Verified GT lung mask shape does not match postprocessed prediction.')
            work_sample.volumes[PRED_SEG_INDICES] *= gt_lung_output_filter.to(
                work_sample.volumes[PRED_SEG_INDICES].dtype)
            lesion_probability *= gt_lung_output_filter.to(lesion_probability.dtype)
        centerlines_started = time.perf_counter()
        self._compute_centerlines_safely(work_sample, self._output_merger.labels)
        if self.compute_centerlines:
            logging.info('Completed centerline stage in %.2fs.', time.perf_counter() - centerlines_started)
        final = work_sample.volumes[PRED_SEG_INDICES]
        if target_spacing is not None:
            final = self._restore_prediction_indices_to_original_spacing(
                final, denormalize_spacing=lambda t: self._denormalize_spacing(t, inverse_spacing),
                num_channels=len(self._output_merger.labels) + 1, binary_mode=False,
                original_spatial_shape=original_working_spatial_shape,
                dtype=final.dtype)
            lesion_probability = self._upsample_probability_fp8(
                lesion_probability, original_working_spatial_shape)
        else:
            lesion_probability = lesion_probability.to(torch.float8_e4m3fn)
        sample.volumes[PRED_SEG_INDICES] = invert_orientation(final)
        # Retain raw detector confidence, including scores for candidates
        # removed by postprocessing, so downstream threshold/debug analysis is
        # not constrained by the final label map.
        # PyTorch does not implement CPU flip for FP8, while MONAI's
        # orientation inversion uses flip internally.  The expensive restore
        # above remains FP8; use float16 only for this inexpensive axis
        # permutation/flip and return the stored pipeline map to FP8.
        sample.volumes[PRED_SEG_PROBS] = invert_orientation(
            lesion_probability.to(torch.float16)).to(torch.float8_e4m3fn)
        sample.segmentation_fnames = self._output_merger.labels
        sample.vessel_volume_trees = work_sample.vessel_volume_trees
        sample.debug_outputs = debug
        del final
        del working
        del work_sample
        del merged
        del lung_mask
        peak_gpu = ''
        if torch.cuda.is_available():
            peak_gpu = f'; peak GPU allocation={torch.cuda.max_memory_allocated(torch.device(self._device)) / 1024 ** 3:.2f}GiB'
        logging.info('Completed prediction pipeline in %.2fs%s', time.perf_counter() - started, peak_gpu)

    def _cuda_device_index(self) -> int:
        """Return the CUDA device index used by this pipeline."""
        device = torch.device(self._device)
        return torch.cuda.current_device() if device.index is None else device.index

    def _load_verified_gt_lung_filter(
            self,
            sample: PipelineSample,
            working: TensorDict,
            cfg: Config,
    ) -> torch.Tensor | None:
        """Load the optional sibling GT lung mask onto the working input grid.

        This is deliberately pipeline-level policy.  The detector sees only
        its input scan (and an optional *predicted* preceding lung ROI); the
        verified GT mask is applied after postprocessing to final outputs.
        """
        if not self.filter_with_lung_tissue_gt_fallback:
            return None
        source = (sample.attributes or {}).get('_source_image_filename')
        preprocessor = getattr(cfg.data, 'preprocessor', None)
        lung_mask_filename = (
            getattr(preprocessor[1], 'lung_mask_filename', None)
            if preprocessor is not None else None)
        sibling = Path(source).parent / lung_mask_filename if source and lung_mask_filename else None
        if sibling is None or not sibling.is_file():
            logging.info('GT lung fallback unavailable; sibling lung_tissue_seg.nii.gz was not found.')
            return None
        try:
            target_shape = tuple(working[IMG].shape[-3:])
            target_affine = working[AFFINE].detach().cpu().numpy()
            reoriented = resample_from_to(
                nib.load(sibling), (target_shape, target_affine), order=0)
            if (reoriented.shape != target_shape
                    or not np.allclose(reoriented.affine, target_affine, atol=1e-5)):
                raise ValueError('reoriented mask failed shape/affine verification.')
            mask_np = np.asanyarray(reoriented.dataobj) > 0
            # Expand in the verified working grid so a lesion immediately
            # adjacent to the manually drawn lung boundary is retained.  A
            # 9^3 structuring element extends the mask by four voxels on
            # each side of every axis.
            mask_np = ndimage.binary_dilation(
                mask_np, structure=np.ones(GT_LUNG_FILTER_DILATION_SHAPE, dtype=bool))
            mask = torch.from_numpy(mask_np).unsqueeze(0)
            logging.info(
                'Verified and dilated GT lung fallback %s on the working input grid '
                'with a %sx%sx%s box.',
                sibling.name, *GT_LUNG_FILTER_DILATION_SHAPE)
            return mask
        except Exception as exc:  # noqa: BLE001
            logging.warning(
                'Ignoring GT lung fallback that could not be verified on the input grid: %s (%s)',
                sibling, exc)
            return None

    def _compute_centerlines_safely(self, sample: PipelineSample, labels: Sequence[str]) -> None:
        if not self.compute_centerlines:
            sample.vessel_volume_trees = None
            return
        try:
            vessel, lung = get_label_index_from_fnames(labels, 'vessel'), get_label_index_from_fnames(labels, 'lung')
            if vessel is None or lung is None:
                sample.vessel_volume_trees = None
                return
            result = LungPathsFinder(target_map_boundary_dist=5.0, is_distance_in_voxels=True,
                endpoints_method=EndpointMethod.LOCAL_MAX_DIST, target_method=TargetMethod.LUNG_SEG,
                split_tree_to_ccs=True).run(sample.volumes[IMG].cpu().numpy()[0],
                sample.volumes[PRED_SEG_INDICES].cpu().numpy()[0] == vessel, sample.affine.cpu().numpy(),
                lung_seg=sample.volumes[PRED_SEG_INDICES].cpu().numpy()[0] == lung)
            sample.vessel_volume_trees = result['volume_tree']
        except Exception:
            logging.warning('Centerline computation failed; returning segmentation without centerlines.', exc_info=True)
            sample.vessel_volume_trees = None

    def set_main_model(self, main_config: Optional[Union[StrPath, Config]], main_model: Optional[Union[SegmentationModule, CPMNetV2Module, StrPath]], **kwargs) -> Self:
        self._main_config = main_config
        self._main_model = main_model
        self._main_config_kwargs = deepcopy(kwargs)

        return self

    def add_model(self,
                  config: Optional[Union[StrPath, Config]],
                  model: Optional[Union[SegmentationModule, CPMNetV2Module, StrPath]],
                  *,
                  name: Optional[str] = None,
                  **kwargs) -> Self:
        self._additional_model_specs.append(
            (config, model, name, deepcopy(kwargs)))
        return self

    def _sync_post_processing_flags(self) -> None:
        self.split_lesions_to_ccs = self._requested_split_lesions_to_ccs if self._requested_split_lesions_to_ccs is not None else False

        if not self.perform_postprocessing and self.split_lesions_to_ccs:
            logging.warning(
                "split_lesions_to_ccs is set to True while perform_postprocessing is set to False. Lesions will not be split to connected components.")

    @staticmethod
    def _target_segmentation_fnames_from_cfg(cfg: Config) -> Tuple[str, ...]:
        target_fnames = getattr(cfg, 'target_segmentation_fnames', None)
        if target_fnames is None:
            target_fnames = getattr(
                cfg.data, 'target_segmentation_fnames', None)
        if target_fnames is None:
            target_fnames = cfg.data.segmentation_fnames
        return tuple(target_fnames)

    @staticmethod
    def _num_segmentation_channels_from_cfg(cfg: Config, binary_mode: bool, target_fnames: Tuple[str, ...]) -> int:
        configured_channels = getattr(cfg, 'num_segmentation_channels', None)
        if configured_channels is not None:
            return int(configured_channels)
        return 1 if binary_mode else len(target_fnames) + 1

    @staticmethod
    def _cap_nodule_count(sample: PipelineSample, labels: Sequence[str], maximum: int = 125) -> None:
        lesion = get_label_index_from_fnames(labels, 'lesion')
        if lesion is None:
            return
        indices = sample.volumes[PRED_SEG_INDICES]
        mask = indices.detach().cpu().numpy()[0] == lesion
        components, count = ndimage.label(mask, structure=torch.ones((3, 3, 3), dtype=torch.uint8).numpy())
        if count <= maximum:
            return
        sizes = ndimage.sum(mask, components, range(1, count + 1))
        keep = set((sizes.argsort()[-maximum:] + 1).tolist())
        logging.warning('Detected %d nodules; retaining the %d largest and removing %d.', count, maximum, count - maximum)
        retained = torch.from_numpy(np.isin(components, list(keep))).to(indices.device)
        indices[0][(indices[0] == lesion) & ~retained] = 0

    def _configure_output_merger(self) -> None:
        """Freeze the output schema before a case is evaluated."""
        main_labels = self._target_segmentation_fnames_from_cfg(
            self._model_entries[0][1])
        self._output_merger = ModelOutputMerger(main_labels)
        for _, cfg, _ in self._model_entries[1:]:
            self._output_merger.register_labels(
                self._target_segmentation_fnames_from_cfg(cfg))

    @staticmethod
    def _validate_input_sample(sample: PipelineSample) -> None:
        image = sample.volumes.get(IMG)
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1:
            raise ValueError('CT must be a single 3D tensor with shape [1, D, H, W].')
        if not (image.is_floating_point() or image.dtype in {
                torch.int8, torch.int16, torch.int32, torch.int64,
                torch.uint8, torch.uint16, torch.uint32, torch.uint64}):
            raise TypeError('CT must have an integer or floating-point dtype.')
        if not torch.isfinite(image).all():
            raise ValueError('CT contains NaN or infinite values.')
        # PyTorch does not implement min/max reductions for every integer
        # storage dtype (notably UInt16 used by CTVolume).  This validation
        # must not mutate the input or force the full prediction path to a
        # different dtype.
        validation_image = image if image.is_floating_point() else image.to(torch.int32)
        if image.numel() == 0 or bool(validation_image.min() == validation_image.max()):
            raise ValueError('CT pixels must not all have the same value.')
        affine = sample.affine
        if not isinstance(affine, torch.Tensor) or tuple(affine.shape) != (4, 4):
            raise ValueError('CT affine must be a 4x4 tensor.')
        try:
            torch.linalg.inv(affine)
        except RuntimeError as exc:
            raise ValueError('CT affine must be invertible.') from exc
        spacing = spacing_from_affine(affine)
        if not all(math.isfinite(value) and value > 0 for value in spacing):
            raise ValueError(f'CT affine has invalid voxel spacing: {spacing}.')

    @staticmethod
    def _validate_reoriented_shape(image: torch.Tensor) -> None:
        if image.shape[-1] < MIN_CT_SLICES:
            raise ValueError(
                f'CT is too small for prediction: requires at least {MIN_CT_SLICES} I-S slices, got {image.shape[-1]}.')

    @staticmethod
    def _update_detection_survival(sample: PipelineSample, segmentation_fnames: Sequence[str]) -> None:
        if not sample.detections:
            return
        labelmap = sample.volumes[PRED_SEG_INDICES].squeeze(0)
        shape = torch.as_tensor(labelmap.shape)
        for record in sample.detections:
            if not record.survived_final_postprocessing:
                continue
            label = segmentation_fnames.index(record.class_name) + 1
            lower = torch.floor(torch.as_tensor(record.original_voxel_min)).long().clamp_min(0)
            upper = torch.ceil(torch.as_tensor(record.original_voxel_max)).long()
            upper = torch.minimum(upper, shape)
            slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper))
            record.survived_final_postprocessing = (
                all(sl.start < sl.stop for sl in slices)
                and bool((labelmap[slices] == label).any())
            )

    def _predict_on_bbox(self,
                         model: torch.nn.Module,
                         preprocessed_sample: TensorDict,
                         bbox_slices: Tuple[slice, slice, slice],
                         *,
                         patch_size: Tuple[int, int, int],
                         context_patch_scale: Optional[Tuple[float, float, float]],
                         min_blob_size_mmc: Optional[float],
                         segmentation_weights: SegmentationWeights,
                         binary_mode: bool,
                         num_segmentation_channels: Optional[int] = None,
                         signed_edt_output_specs: Tuple[PredictedEDTSpec, ...] = ()) -> Tuple[torch.Tensor, torch.Tensor, TensorDict]:
        cropped_sample = {
            IMG: preprocessed_sample[IMG][(slice(None),) + bbox_slices],
            AFFINE: preprocessed_sample[AFFINE],
        }

        context_location_offset = tuple(
            int(slc.start or 0) for slc in bbox_slices)
        prediction = predict_on_preprocessed_sample(
            model,
            cropped_sample,
            device=self._device,
            patch_size=patch_size,
            min_blob_size_mmc=min_blob_size_mmc,
            segmentation_weights=segmentation_weights,
            binary_mode=binary_mode,
            num_segmentation_channels=num_segmentation_channels,
            return_auxiliary_outputs=bool(signed_edt_output_specs),
            context_patch_scale=context_patch_scale,
            context_source=preprocessed_sample[IMG],
            context_location_offset=context_location_offset,
        )
        if signed_edt_output_specs:
            cropped_indices, cropped_probs, cropped_aux_outputs = prediction
        else:
            cropped_indices, cropped_probs = prediction
            cropped_aux_outputs = None

        pred_indices = torch.zeros_like(
            preprocessed_sample[IMG], dtype=cropped_indices.dtype)
        pred_indices[(slice(None),) + bbox_slices] = cropped_indices
        if cropped_probs.shape[1:] == preprocessed_sample[IMG].shape[1:]:
            pred_probs = cropped_probs
        else:
            pred_probs = torch.zeros((cropped_probs.size(
                0),) + tuple(preprocessed_sample[IMG].shape[1:]), dtype=cropped_probs.dtype)
            pred_probs[(slice(None),) + bbox_slices] = cropped_probs

        pred_edt_maps: TensorDict = {}
        if signed_edt_output_specs:
            if num_segmentation_channels is None:
                raise ValueError(
                    'num_segmentation_channels is required to map auxiliary EDT outputs.')
            if cropped_aux_outputs is None:
                raise RuntimeError(
                    'predict_on_preprocessed_sample did not return auxiliary outputs.')
            for output_channel, pred_key in signed_edt_output_specs:
                aux_channel = output_channel - num_segmentation_channels
                if aux_channel < 0 or aux_channel >= cropped_aux_outputs.shape[0]:
                    raise ValueError(
                        f'EDT output channel {output_channel} maps to auxiliary channel {aux_channel}, '
                        f'but only {cropped_aux_outputs.shape[0]} auxiliary channels were returned.'
                    )
                pred_edt = torch.zeros(
                    (1,) + tuple(preprocessed_sample[IMG].shape[1:]), dtype=cropped_aux_outputs.dtype)
                pred_edt[(
                    slice(None),) + bbox_slices] = cropped_aux_outputs[aux_channel:aux_channel + 1]
                pred_edt_maps[pred_key] = pred_edt

        return pred_indices, pred_probs, pred_edt_maps

    def _ensure_models_loaded(self) -> None:
        if self._model_entries:
            return

        with log_duration('Loading models and config'):
            if main_model_cfg := self._possibly_load_model_and_config(self._main_config, self._main_model, **self._main_config_kwargs):
                model, cfg = main_model_cfg
                self._model_entries.append((model, cfg, 'main'))

            for config, model, name, kwargs in self._additional_model_specs:
                if additional_model_cfg := self._possibly_load_model_and_config(config, model, **kwargs):
                    loaded_model, loaded_cfg = additional_model_cfg
                    display_name = name or f'additional-{len(self._model_entries)}'
                    self._model_entries.append(
                        (loaded_model, loaded_cfg, display_name))

        if not self._model_entries:
            raise TypeError(
                'SegmentationPipeline was initialized without any model+config paths.')

        minimum_spacing = getattr(
            self._model_entries[0][1].infer, 'minimum_inference_spacing', None)
        if minimum_spacing is not None and not isinstance(minimum_spacing, (int, float)):
            raise ValueError(
                'infer.minimum_inference_spacing must be a scalar because '
                'global resizing applies only to the I-S axis.')

        detection_positions = [index for index, (_, cfg, _) in enumerate(self._model_entries)
                               if self._is_detection_config(cfg)]
        if detection_positions and any(
                not self._is_detection_config(cfg)
                for _, cfg, _ in self._model_entries[min(detection_positions):]):
            raise ValueError(
                'Detection-based models must be configured after regular segmentation models so they can use '
                'the processed lung prediction as their ROI.')

        # Because preprocessing is shared across all segmentation models, they must agree on orientation.
        orientations = {cfg.data.orientation for _,
                        cfg, _ in self._model_entries}

        if len(orientations) > 1:
            raise ValueError(
                f'Using multiple models with different orientations is unsupported when using shared preprocessing: {orientations}.')

        spacings = {cfg.data.spacing for _, cfg, _ in self._model_entries if not self._is_detection_config(cfg)}
        if len(spacings) > 1:
            raise ValueError(
                f'Using multiple models with different spacing is unsupported when using shared preprocessing: {spacings}.')

        #minimum_inference_spacings = {
        #    self._minimum_inference_spacing_tuple(
        #        getattr(cfg.infer, 'minimum_inference_spacing', None))
        #    for _, cfg, _ in self._model_entries
        #}
        #if len(minimum_inference_spacings) > 1:
        #    raise ValueError(
        #        'Using multiple models with different minimum inference spacing is unsupported '
        #        f'when using shared preprocessing: {minimum_inference_spacings}.')

    @staticmethod
    def _preprocessing_spacing(
            affine: torch.Tensor,
            model_spacing: Optional[Tuple[float, float, float]],
            minimum_inference_spacing: Optional[Union[float, Tuple[float, float, float]]],
    ) -> Optional[Tuple[float, float, float]]:
        def current_spacing_info() -> Tuple[Tuple[float, float, float], bool]:
            current_spacing = spacing_from_affine(affine)
            return current_spacing, all(
                math.isfinite(spacing) and spacing > 0
                for spacing in current_spacing
            )

        if model_spacing is not None:
            if minimum_inference_spacing is not None:
                logging.warning(
                    'Ignoring infer.minimum_inference_spacing because data.spacing=%s is set.',
                    model_spacing,
                )
            target_spacing = SegmentationPipeline._spacing_tuple(model_spacing)
            current_spacing, current_spacing_is_valid = current_spacing_info()
            if current_spacing_is_valid and all(
                abs(float(target) - float(current)) <= 1e-6
                for target, current in zip(target_spacing, current_spacing)
            ):
                return None
            return target_spacing

        minimum_inference_spacing = SegmentationPipeline._minimum_inference_spacing_tuple(
            minimum_inference_spacing)
        if minimum_inference_spacing is None:
            return None

        current_spacing, current_spacing_is_valid = current_spacing_info()
        if not current_spacing_is_valid:
            logging.warning(
                'Skipping minimum inference spacing resample because current spacing is invalid: %s',
                current_spacing,
            )
            return None

        target_spacing = tuple(
            max(float(current), float(minimum))
            for current, minimum in zip(current_spacing, minimum_inference_spacing)
        )
        if all(abs(target - current) <= 1e-6
               for target, current in zip(target_spacing, current_spacing)):
            return None

        logging.info(
            'Resampling inference input from spacing %s to %s before prediction.',
            current_spacing,
            target_spacing,
        )
        return target_spacing

    @staticmethod
    def _spacing_tuple(
            spacing: Optional[Union[float, Tuple[float, float, float]]],
    ) -> Optional[Tuple[float, float, float]]:
        if spacing is None:
            return None
        if isinstance(spacing, (int, float)):
            return (float(spacing), float(spacing), float(spacing))
        if len(spacing) != 3:
            raise ValueError(
                'minimum_inference_spacing must be a scalar or exactly three '
                'spacing values.')
        return tuple(float(value) for value in spacing)

    @staticmethod
    def _minimum_inference_spacing_tuple(
            spacing: Optional[Union[float, Tuple[float, float, float]]],
    ) -> Optional[Tuple[float, float, float]]:
        if isinstance(spacing, (int, float)):
            return (0.0, 0.0, float(spacing))
        return SegmentationPipeline._spacing_tuple(spacing)

    def _spacing_restore_device(self) -> torch.device:
        target_device = torch.device(self._device)
        if target_device.type != 'cuda':
            return target_device

        try:
            device_index = target_device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            if (
                torch.cuda.is_available()
                and torch.cuda.device_count() > device_index
            ):
                return torch.device('cuda', device_index)
        except Exception:
            pass
        return torch.device('cpu')

    def _normalize_spacing(
            self,
            sample: TensorDict,
            spacing: Tuple[float, float, float],
    ) -> Tuple[TensorDict, Any]:
        spacing_device = self._spacing_restore_device()
        if spacing_device.type != 'cuda':
            return normalize_spacing(sample, spacing)

        sample_for_spacing = {
            key: value.to(spacing_device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in sample.items()
        }
        with torch.no_grad():
            preprocessed_sample, denormalize_spacing = normalize_spacing(
                sample_for_spacing, spacing)
        preprocessed_sample = {
            # The CPU copy is consumed immediately by HU standardization.  A
            # non-blocking CUDA-to-CPU copy can expose a partially transferred
            # tensor here, yielding stale/zero voxel values and invalid
            # percentiles.  Complete this boundary synchronously.
            key: value.to('cpu', non_blocking=False)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in preprocessed_sample.items()
        }
        return preprocessed_sample, denormalize_spacing

    def _denormalize_spacing(
            self,
            tensor: torch.Tensor,
            denormalize_spacing,
            *,
            return_to_cpu: bool = True,
    ) -> torch.Tensor:
        restore_device = self._spacing_restore_device()
        if tensor.device != restore_device:
            tensor_for_restore = tensor.to(restore_device, non_blocking=True)
        else:
            tensor_for_restore = tensor
        with torch.no_grad():
            restored = denormalize_spacing(tensor_for_restore)
        if restore_device.type == 'cuda' and return_to_cpu:
            return restored.to('cpu', non_blocking=True)
        return restored

    @staticmethod
    def _upsample_probability_fp8(
            probability: torch.Tensor,
            output_shape: Tuple[int, int, int],
    ) -> torch.Tensor:
        """Restore a probability map using FP8 nearest-neighbour indexing.

        PyTorch does not implement ``interpolate`` for FP8 tensors.  Indexing
        does, so this keeps the probability payload in FP8 throughout the
        upsampling operation without introducing a float32 interpolation
        buffer.  Nearest-neighbour restoration is appropriate for this
        per-detection confidence/debug map.
        """
        probability = probability.to(torch.float8_e4m3fn)
        for axis, target_size in enumerate(output_shape, start=1):
            source_size = probability.shape[axis]
            indices = torch.div(
                torch.arange(target_size, device=probability.device) * source_size,
                target_size,
                rounding_mode='floor',
            )
            probability = probability.index_select(axis, indices)
        return probability

    @staticmethod
    def _prediction_indices_from_one_hot(
            pred_one_hot: torch.Tensor,
            *,
            binary_mode: bool,
            dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        if binary_mode:
            return pred_one_hot.gt(0.5).to(dtype)
        return torch.argmax(pred_one_hot, dim=0, keepdim=True).to(dtype)

    @staticmethod
    def _prediction_one_hot_from_indices(
            pred_indices: torch.Tensor,
            *,
            num_channels: int,
            dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.nn.functional.one_hot(
            pred_indices.squeeze(0).to(torch.int64),
            num_classes=num_channels,
        ).permute(3, 0, 1, 2).to(dtype)

    @classmethod
    def _restore_prediction_indices_to_original_spacing(
            cls,
            pred_indices: torch.Tensor,
            *,
            denormalize_spacing,
            num_channels: int,
            binary_mode: bool,
            original_spatial_shape: Optional[Tuple[int, int, int]] = None,
            dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        if binary_mode:
            restored_pred_indices = denormalize_spacing(
                pred_indices.to(torch.float32))
            return cls._restore_binary_mask(restored_pred_indices, dtype=dtype)

        if original_spatial_shape is not None:
            # The shared inference geometry only changes voxel spacing after it
            # has been normalized to RAS.  Restore discrete labels directly
            # with nearest-neighbor interpolation rather than expanding to a
            # float32 one-hot volume, which can exceed GPU memory on thin-slice
            # scans.
            return torch.nn.functional.interpolate(
                pred_indices.unsqueeze(0).to(torch.float32),
                size=original_spatial_shape,
                mode='nearest',
            ).squeeze(0).to(dtype)

        restored_pred_one_hot = denormalize_spacing(
            cls._prediction_one_hot_from_indices(
                pred_indices,
                num_channels=num_channels,
            ))
        return cls._prediction_indices_from_one_hot(
            restored_pred_one_hot,
            binary_mode=False,
            dtype=dtype,
        )

    @staticmethod
    def _restore_binary_mask(
            mask: torch.Tensor,
            *,
            dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        return mask.gt(0.5).to(dtype)

    def _ensure_models_on_device(self) -> None:
        target_device = torch.device(self._device)

        for model, _, _ in self._model_entries:
            model_device = None
            first_param = next(model.parameters(), None)
            if first_param is not None:
                model_device = first_param.device

            if model_device != target_device:
                model.to(target_device)

    def _possibly_load_model_and_config(self, config: Optional[Union[StrPath, Config]], model: Optional[Union[SegmentationModule, CPMNetV2Module, StrPath]], **kwargs) -> Optional[Tuple[torch.nn.Module, Config]]:
        model_cfg = None

        if (model is not None) and (config is not None):
            if not isinstance(config, Config) and not isinstance(model, (SegmentationModule, CPMNetV2Module)):
                config_stem = Path(config).stem
                model_stem = Path(model).stem
                if config_stem != model_stem:
                    raise ValueError(
                        f'Config and weights filenames must match except for extension: '
                        f'{Path(config).name!r} != {Path(model).name!r}.')
            if not isinstance(config, Config):
                cfg = Config.from_path(
                    config,
                    validation_context={
                        'validate_prepared_training_data': False},
                    **kwargs,
                )
            else:
                cfg = config.replace(
                    validation_context={
                        'validate_prepared_training_data': False},
                    **kwargs,
                )

            if not isinstance(model, (SegmentationModule, CPMNetV2Module)):
                net_type = getattr(getattr(cfg, 'net', None), 'net_type', None)
                module_class = CPMNetV2Module if net_type == 'CPMNetV2' else SegmentationModule
                model = module_class.load_from_checkpoint(model, self._device, weights_only=False)

            model_cfg = model, cfg

        return model_cfg

    @staticmethod
    def _is_detection_config(cfg: Any) -> bool:
        return getattr(getattr(cfg, 'data', None), 'pipeline_kind', None) == 'detection-based'
