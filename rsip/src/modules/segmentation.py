from typing import List, Tuple, Optional, Union, Any, Sequence
from typing_extensions import Self
from copy import deepcopy
import logging
import math
import time

from useful_types import StrPath
import torch

from rsip.src.centerlines.enums_and_configs import EndpointMethod, TargetMethod

from rsip.src.typings import FileCache, TensorDict
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.memory_utils import PredictionMemoryTracker
from rsip.src.config import Config
from rsip.src.data import (
    PRED_SEG_INDICES,
    AFFINE,
    IMG,
    PRED_SEG_PROBS,
    PLEURA_SIGNED_EDT_DISTANCE_MAP,
    AIRWAY_SIGNED_EDT_DISTANCE_MAP,
    VESSEL_SIGNED_EDT_DISTANCE_MAP,
    PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP,
    PRED_AIRWAY_SIGNED_EDT_DISTANCE_MAP,
    PRED_VESSEL_SIGNED_EDT_DISTANCE_MAP,
    normalize_orientation,
    normalize_spacing,
)
from rsip.src.models import SegmentationModule, CPMNetV2Module
from rsip.src.models.prediction import SegmentationWeights, predict_on_preprocessed_sample
from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.utils.volumes.intensity import standardize_HU_values
from rsip.src.utils.volumes.mask_ops import spacing_from_affine

from .postprocessing import post_process_segmentation
from .multi_model_prediction_merge import LungBboxPlanner, ModelOutputMerger
from .typings import PipelineSample
from .cpmnetv2_prediction import CPMNetV2Predictor

ModelEntry = Tuple[torch.nn.Module, Config, str]
PredictedEDTSpec = Tuple[int, str]

SIGNED_EDT_PREDICTION_KEYS = {
    PLEURA_SIGNED_EDT_DISTANCE_MAP: PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP,
    AIRWAY_SIGNED_EDT_DISTANCE_MAP: PRED_AIRWAY_SIGNED_EDT_DISTANCE_MAP,
    VESSEL_SIGNED_EDT_DISTANCE_MAP: PRED_VESSEL_SIGNED_EDT_DISTANCE_MAP,
}


class SegmentationPipeline:
    def __init__(
            self,
            gpu: int | str,
            cache: Optional[FileCache] = None,
            purge_cache: bool | None = False,
            compute_centerlines: bool | None = None,
            split_lesions_to_ccs: bool | None = None,
            perform_postprocessing: bool = True) -> None:

        # Loaded models in execution order: (model_module, resolved_config, model_role_name)
        self._model_entries: List[ModelEntry] = []
        self._device = str(torch.device(gpu)) if isinstance(gpu, str) else f'cuda:{gpu}'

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
        self.compute_centerlines = compute_centerlines
        self._requested_split_lesions_to_ccs = split_lesions_to_ccs
        self._sync_post_processing_flags()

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
    def _signed_edt_output_specs_from_cfg(cfg: Config) -> Tuple[PredictedEDTSpec, ...]:
        num_segmentation_channels = getattr(
            cfg, 'num_segmentation_channels', None)
        num_output_channels = getattr(cfg, 'num_output_channels', None)
        if num_segmentation_channels is None or num_output_channels is None:
            return ()

        specs: dict[int, str] = {}
        # type: ignore[attr-defined]
        for _, loss_info in getattr(cfg.train, 'losses', ()):
            _, loss, _ = loss_info
            pred_key = SIGNED_EDT_PREDICTION_KEYS.get(
                getattr(loss, 'distance_map_key', None))
            if pred_key is None:
                continue
            # Signed EDT losses expose total output channels.
            for channel in getattr(loss, 'target_channels', ()):
                channel = int(channel)
                if num_segmentation_channels <= channel < num_output_channels:
                    specs[channel] = pred_key

        return tuple(sorted(specs.items()))

    def __call__(self, sample: PipelineSample) -> None:
        total_start = time.perf_counter()
        memory_tracker = PredictionMemoryTracker(self._device)

        # Load models on first cache miss
        self._ensure_models_loaded()
        self._ensure_models_on_device()
        memory_tracker.start_case()

        if any(self._is_detection_config(cfg) for _, cfg, _ in self._model_entries):
            self._call_with_detectors(sample)
            logging.info('Completed prediction pipeline in %.2fs', time.perf_counter() - total_start)
            return

        # Normalize inputs once because all configured models share orientation and spacing.
        orientation = self._model_entries[0][1].data.orientation
        result, denormalize_orientation = normalize_orientation(
            {**sample.volumes, AFFINE: sample.affine}, orientation)

        with log_duration('HU standardization'):
            # Standardize HU values by matching 5th and 95th percentiles to a set value, and fix outer extreme values
            result[IMG] = standardize_HU_values(
                result[IMG].squeeze(0),
                device=self._device,
            ).unsqueeze(0)
        memory_tracker.note_gpu_process_memory()

        with log_duration('Preprocessing'):
            preprocessing_spacing = self._preprocessing_spacing(
                result[AFFINE],
                self._model_entries[0][1].data.spacing,
                getattr(self._model_entries[0][1].infer,
                        'minimum_inference_spacing', None),
            )
            if preprocessing_spacing is None:
                preprocessed_sample = {IMG: result[IMG], AFFINE: result[AFFINE]}

                def denormalize_spacing(tensor: torch.Tensor) -> torch.Tensor:
                    return tensor
            else:
                preprocessed_sample, denormalize_spacing = self._normalize_spacing(
                    {IMG: result[IMG], AFFINE: result[AFFINE]}, preprocessing_spacing)
        memory_tracker.note_gpu_process_memory()

        full_infer_slices = tuple(slice(0, dim)
                                  for dim in preprocessed_sample[IMG].shape[1:])

        combined_indices: Optional[torch.Tensor] = None
        combined_probs: Optional[torch.Tensor] = None
        combined_segmentation_fnames: List[str] = []
        restrict_additional_to_lung_bbox = self.perform_postprocessing and len(
            self._additional_model_specs) > 0
        additional_infer_slices: Optional[Tuple[slice, slice, slice]] = None
        precomputed_lung_mask: Optional[torch.Tensor] = None
        predicted_edt_maps: TensorDict = {}

        for model_ind, (model, cfg, model_name) in enumerate(self._model_entries, start=1):
            model_start = time.perf_counter()
            binary_mode = getattr(cfg.train, 'binary_mode', False)
            target_segmentation_fnames = self._target_segmentation_fnames_from_cfg(
                cfg)
            num_segmentation_channels = self._num_segmentation_channels_from_cfg(
                cfg, binary_mode, target_segmentation_fnames)

            infer_slices = full_infer_slices if (
                additional_infer_slices is None or model_name == 'main') else additional_infer_slices
            edt_output_specs = self._signed_edt_output_specs_from_cfg(cfg)
            bbox_prediction = self._predict_on_bbox(
                model,
                preprocessed_sample,
                infer_slices,
                patch_size=cfg.data.patch_size,
                context_patch_scale=cfg.data.context_patch_scale,
                min_blob_size_mmc=cfg.infer.min_blob_size_mmc,
                segmentation_weights=cfg.infer.segmentation_weights,
                binary_mode=binary_mode,
                num_segmentation_channels=num_segmentation_channels,
                signed_edt_output_specs=edt_output_specs,
            )
            if len(bbox_prediction) == 2:
                pred_indices, pred_probs = bbox_prediction
                model_edt_maps = {}
            else:
                pred_indices, pred_probs, model_edt_maps = bbox_prediction
            predicted_edt_maps.update(model_edt_maps)

            combined_indices, combined_probs, combined_segmentation_fnames = self._output_merger.merge(
                combined_indices,
                combined_probs,
                combined_segmentation_fnames,
                pred_indices,
                pred_probs,
                list(target_segmentation_fnames),
            )

            if model_name == 'main' and restrict_additional_to_lung_bbox:
                additional_infer_slices, precomputed_lung_mask = self._lung_bbox_planner.derive_from_main(
                    pred_indices,
                    list(target_segmentation_fnames),
                    preprocessed_sample,
                    binary_mode=binary_mode,
                )
                if additional_infer_slices is None:
                    logging.warning(
                        'Unable to derive lung bounding box from main model; additional models will run on full scan.')
                else:
                    logging.info(
                        'Using postprocessed lung bounding box to restrict additional model inference.')

            elapsed = time.perf_counter() - model_start
            memory_tracker.note_gpu_process_memory()
            logging.info(
                'Completed model %d/%d (%s) in %.2fs',
                model_ind,
                len(self._model_entries),
                model_name,
                elapsed,
            )

        if combined_indices is None or combined_probs is None:
            raise RuntimeError(
                'No model outputs were produced during prediction.')

        sample.segmentation_fnames = tuple(combined_segmentation_fnames)

        pred_sample: TensorDict = {
            AFFINE: preprocessed_sample[AFFINE],
            IMG: preprocessed_sample[IMG],
            PRED_SEG_INDICES: combined_indices,
            PRED_SEG_PROBS: combined_probs,
            **predicted_edt_maps,
        }

        binary_mode = getattr(
            self._model_entries[0][1].train, 'binary_mode', False)
        restore_after_postprocessing = (
            preprocessing_spacing is not None
            and self.perform_postprocessing
            and self._model_entries[0][1].data.spacing is None
        )

        if preprocessing_spacing is not None:
            def restore_spacing(tensor: torch.Tensor) -> torch.Tensor:
                return self._denormalize_spacing(tensor, denormalize_spacing)
        else:
            restore_spacing = denormalize_spacing

        rebuild_indices_from_probs = (
            preprocessing_spacing is not None
            and not restore_after_postprocessing
            and len(self._model_entries) == 1
        )
        prediction_indices_dtype = combined_indices.dtype
        if preprocessing_spacing is not None:
            restore_device = self._spacing_restore_device()
            if restore_device.type == 'cuda':
                def restore_label_spacing(tensor: torch.Tensor) -> torch.Tensor:
                    return self._denormalize_spacing(
                        tensor, denormalize_spacing, return_to_cpu=False)
            else:
                restore_label_spacing = restore_spacing

        def restore_outputs_to_original(outputs: TensorDict) -> None:
            restored_probs = restore_spacing(outputs[PRED_SEG_PROBS])
            sample.volumes[PRED_SEG_PROBS] = denormalize_orientation(
                restored_probs)

            if rebuild_indices_from_probs:
                restored_scores = sample.volumes[PRED_SEG_PROBS]
                cfg = self._model_entries[0][1]
                if not binary_mode and cfg.infer.segmentation_weights is not None:
                    weights = torch.as_tensor(
                        cfg.infer.segmentation_weights,
                        dtype=restored_scores.dtype,
                        device=restored_scores.device,
                    ).reshape(-1, 1, 1, 1)
                    restored_scores = restored_scores * weights
                restored_indices = self._prediction_indices_from_one_hot(
                    restored_scores,
                    binary_mode=binary_mode,
                    dtype=prediction_indices_dtype,
                )
            else:
                restored_indices = outputs[PRED_SEG_INDICES]
                if preprocessing_spacing is not None:
                    if restore_device.type == 'cuda':
                        restored_indices = restored_indices.to(
                            restore_device, non_blocking=True)
                    restored_indices = self._restore_prediction_indices_to_original_spacing(
                        restored_indices,
                        denormalize_spacing=restore_label_spacing,
                        num_channels=restored_probs.shape[0],
                        binary_mode=binary_mode,
                        dtype=prediction_indices_dtype,
                    ).to('cpu')
                restored_indices = denormalize_orientation(restored_indices)
            sample.volumes[PRED_SEG_INDICES] = restored_indices

            sample.volumes[IMG] = denormalize_orientation(
                restore_spacing(outputs[IMG]))
            for key in predicted_edt_maps:
                sample.volumes[key] = denormalize_orientation(
                    restore_spacing(outputs[key]))

        postprocessing_lung_mask: Optional[torch.Tensor] = None
        if restore_after_postprocessing:
            postprocessing_sample = PipelineSample(
                volumes={
                    **sample.volumes,
                    **{key: value for key, value in pred_sample.items()
                       if key != AFFINE},
                },
                affine=pred_sample[AFFINE],
                attributes=sample.attributes,
                segmentation_fnames=sample.segmentation_fnames,
            )
            postprocessing_lung_mask = precomputed_lung_mask
        else:
            restore_outputs_to_original(pred_sample)
            postprocessing_sample = sample
            if precomputed_lung_mask is not None:
                if preprocessing_spacing is None:
                    postprocessing_lung_mask = precomputed_lung_mask
                else:
                    postprocessing_lung_mask = self._restore_binary_mask(
                        restore_spacing(precomputed_lung_mask.to(torch.float32)),
                        dtype=precomputed_lung_mask.dtype,
                    )
                postprocessing_lung_mask = denormalize_orientation(
                    postprocessing_lung_mask)

        # Proactively release GPU memory before CuPy postprocessing
        try:
            memory_tracker.note_gpu_process_memory()

            # Delete all intermediate GPU tensors that are no longer needed
            del pred_sample
            del combined_indices
            del combined_probs
            del preprocessed_sample
            if 'result' in locals():
                del result

            torch.cuda.empty_cache()
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            if torch.cuda.is_available():
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                allocated = torch.cuda.memory_allocated()
                reserved = torch.cuda.memory_reserved()
                pool_used = cp.get_default_memory_pool().used_bytes()
                logging.info(
                    'GPU memory before postprocessing: free=%.2fGB total=%.2fGB allocated=%.2fGB reserved=%.2fGB cupy_pool_used=%.2fGB',
                    free_bytes / (1024 ** 3),
                    total_bytes / (1024 ** 3),
                    allocated / (1024 ** 3),
                    reserved / (1024 ** 3),
                    pool_used / (1024 ** 3),
                )
        except Exception as e:
            logging.warning('Error during GPU memory cleanup: %s', e)

        # Post process segmentation
        if self.perform_postprocessing:
            with log_duration('Postprocessing'):
                postprocessing_sample = post_process_segmentation(
                    postprocessing_sample,
                    combined_segmentation_fnames,
                    self.split_lesions_to_ccs,
                    binary_mode,
                    precomputed_lung_mask=postprocessing_lung_mask,
                    device=self._device,
                )
            memory_tracker.note_gpu_process_memory()

        if restore_after_postprocessing:
            restore_outputs_to_original(postprocessing_sample.volumes)

        if self.compute_centerlines:
            with log_duration('computing centerlines'):
                vessels_ind = get_label_index_from_fnames(
                    combined_segmentation_fnames, 'vessel')

                vessels_pred_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[
                    0] == vessels_ind
                path_finder = LungPathsFinder(target_map_boundary_dist=5.0,
                                              is_distance_in_voxels=True,
                                              endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                                              target_method=TargetMethod.LUNG_SEG,
                                              split_tree_to_ccs=True)

                pleura_ind = get_label_index_from_fnames(
                    combined_segmentation_fnames, 'lung')
                lung_seg_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[
                    0] == pleura_ind
                results = path_finder.run(sample.volumes[IMG].detach().numpy()[0], vessels_pred_np, sample.affine.detach().numpy(),
                                          lung_seg=lung_seg_np)
                sample.vessel_volume_trees = results['volume_tree']

            memory_tracker.note_gpu_process_memory()
        total_elapsed = time.perf_counter() - total_start

        print(memory_tracker.format_summary())
        logging.info('Completed prediction pipeline in %.2fs', total_elapsed)

    def _call_with_detectors(self, sample: PipelineSample) -> None:
        """Append detector outputs after the unchanged regular-model pipeline."""
        regular_entries = [entry for entry in self._model_entries if not self._is_detection_config(entry[1])]
        detector_entries = [entry for entry in self._model_entries if self._is_detection_config(entry[1])]
        combined_indices = combined_probs = None
        combined_names: List[str] = []
        records = []

        if regular_entries:
            # Reuse the established regular pipeline instead of maintaining a
            # second normalization/FOV/cropping implementation for mixed runs.
            regular_sample = PipelineSample(
                volumes=dict(sample.volumes), affine=sample.affine, attributes=sample.attributes)
            regular_pipeline = SegmentationPipeline(
                self._device,
                perform_postprocessing=self.perform_postprocessing,
                compute_centerlines=False,
                split_lesions_to_ccs=self.split_lesions_to_ccs,
            )
            regular_pipeline._model_entries = regular_entries
            # Preserve the existing additional-model lung-bbox behavior.
            regular_pipeline._additional_model_specs = [None] * max(len(regular_entries) - 1, 0)
            regular_pipeline(regular_sample)
            combined_indices = regular_sample.volumes[PRED_SEG_INDICES]
            combined_probs = regular_sample.volumes[PRED_SEG_PROBS]
            combined_names = list(regular_sample.segmentation_fnames)

        for model, cfg, model_name in detector_entries:
            pred_indices, pred_probs, evaluated_roi, detections = self._detector_predictor.predict(
                model, cfg, sample, model_name=model_name, preceding_lung_mask=None)
            if self.perform_postprocessing:
                detector_sample = PipelineSample(
                    volumes={
                        **sample.volumes,
                        PRED_SEG_INDICES: pred_indices,
                        PRED_SEG_PROBS: pred_probs,
                    },
                    affine=sample.affine,
                    attributes=sample.attributes,
                    segmentation_fnames=cfg.data.segmentation_fnames,
                    detections=detections,
                )
                detector_sample = post_process_segmentation(
                    detector_sample,
                    cfg.data.segmentation_fnames,
                    self.split_lesions_to_ccs,
                    binary_mode=False,
                    precomputed_lung_mask=None,
                    device=self._device,
                )
                self._update_detection_survival(
                    detector_sample, cfg.data.segmentation_fnames)
                pred_indices = detector_sample.volumes[PRED_SEG_INDICES]
                pred_probs = detector_sample.volumes[PRED_SEG_PROBS]
            records.extend(detections)
            combined_indices, combined_probs, combined_names = self._output_merger.merge(
                combined_indices, combined_probs, combined_names,
                pred_indices, pred_probs, list(cfg.data.segmentation_fnames),
                evaluated_region=evaluated_roi,
            )

        if combined_indices is None or combined_probs is None:
            raise RuntimeError('No model outputs were produced during prediction.')
        sample.volumes[PRED_SEG_INDICES] = combined_indices
        sample.volumes[PRED_SEG_PROBS] = combined_probs
        sample.segmentation_fnames = tuple(combined_names)
        sample.detections = records

        if self.compute_centerlines:
            vessels_ind = get_label_index_from_fnames(combined_names, 'vessel')
            pleura_ind = get_label_index_from_fnames(combined_names, 'lung')
            if vessels_ind is not None and pleura_ind is not None:
                path_finder = LungPathsFinder(
                    target_map_boundary_dist=5.0,
                    is_distance_in_voxels=True,
                    endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                    target_method=TargetMethod.LUNG_SEG,
                    split_tree_to_ccs=True,
                )
                results = path_finder.run(
                    sample.volumes[IMG].detach().numpy()[0],
                    (sample.volumes[PRED_SEG_INDICES].detach().numpy()[0] == vessels_ind),
                    sample.affine.detach().numpy(),
                    lung_seg=(sample.volumes[PRED_SEG_INDICES].detach().numpy()[0] == pleura_ind),
                )
                sample.vessel_volume_trees = results['volume_tree']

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

    def _predict_segmentation_in_original_geometry(
        self,
        model: torch.nn.Module,
        cfg: Config,
        sample: PipelineSample,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        working, invert_orientation = normalize_orientation(
            {IMG: sample.volumes[IMG], AFFINE: sample.affine}, cfg.data.orientation)
        working[IMG] = standardize_HU_values(
            working[IMG].squeeze(0), device=self._device).unsqueeze(0)
        working, invert_spacing = normalize_spacing(working, cfg.data.spacing)
        slices = tuple(slice(0, size) for size in working[IMG].shape[1:])
        indices, probs = self._predict_on_bbox(
            model,
            working,
            slices,
            patch_size=cfg.data.patch_size,
            min_blob_size_mmc=cfg.infer.min_blob_size_mmc,
            background_down_weight_factor=cfg.infer.background_down_weight_factor,
            binary_mode=cfg.train.binary_mode,
            num_segmentation_channels=cfg.num_segmentation_channels,
        )
        return (
            invert_orientation(invert_spacing(indices)).round().long(),
            invert_orientation(invert_spacing(probs)).float(),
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
        pred_probs = torch.zeros((cropped_probs.size(
            0),) + tuple(preprocessed_sample[IMG].shape[1:]), dtype=cropped_probs.dtype)

        pred_indices[(slice(None),) + bbox_slices] = cropped_indices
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

        detection_positions = [index for index, (_, cfg, _) in enumerate(self._model_entries)
                               if self._is_detection_config(cfg)]
        if detection_positions and any(
                not self._is_detection_config(cfg)
                for _, cfg, _ in self._model_entries[min(detection_positions):]):
            raise ValueError(
                'Detection-based models must be configured after regular segmentation models so they can use '
                'the processed lung prediction as their ROI.')

        regular_configs = [
            cfg for _, cfg, _ in self._model_entries
            if not self._is_detection_config(cfg)
        ]
        # Regular segmentation models share preprocessing. Detectors preprocess independently.
        orientations = {cfg.data.orientation for cfg in regular_configs}

        if len(orientations) > 1:
            raise ValueError(
                f'Using multiple models with different orientations is unsupported when using shared preprocessing: {orientations}.')

        spacings = {cfg.data.spacing for cfg in regular_configs}
        if len(spacings) > 1:
            raise ValueError(
                f'Using multiple models with different spacing is unsupported when using shared preprocessing: {spacings}.')

        minimum_inference_spacings = {
            self._minimum_inference_spacing_tuple(
                getattr(cfg.infer, 'minimum_inference_spacing', None))
            for cfg in regular_configs
        }
        if len(minimum_inference_spacings) > 1:
            raise ValueError(
                'Using multiple models with different minimum inference spacing is unsupported '
                f'when using shared preprocessing: {minimum_inference_spacings}.')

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
            key: value.to('cpu', non_blocking=True)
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
            return restored.to('cpu')
        return restored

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
            dtype: torch.dtype = torch.uint8,
    ) -> torch.Tensor:
        if binary_mode:
            restored_pred_indices = denormalize_spacing(
                pred_indices.to(torch.float32))
            return cls._restore_binary_mask(restored_pred_indices, dtype=dtype)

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
