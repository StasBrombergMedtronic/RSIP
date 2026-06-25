from typing import List, Tuple, Optional, Union, Any
from typing_extensions import Self
from copy import deepcopy
import logging
import time

from useful_types import StrPath
import torch

from rsip.src.centerlines.enums_and_configs import EndpointMethod, TargetMethod

from rsip.src.typings import FileCache, TensorDict
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.memory_utils import PredictionMemoryTracker
from rsip.src.config import Config
from rsip.src.data import PRED_SEG_INDICES, AFFINE, IMG, PRED_SEG_PROBS, normalize_orientation, normalize_spacing
from rsip.src.models import SegmentationModule
from rsip.src.models.prediction import predict_on_preprocessed_sample
from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.utils.volumes.intensity import standardize_HU_values

from .postprocessing import post_process_segmentation
from .multi_model_prediction_merge import LungBboxPlanner, ModelOutputMerger
from .typings import PipelineSample

ModelEntry = Tuple[torch.nn.Module, Config, str]


class SegmentationPipeline:
    def __init__(
            self,
            gpu: int,
            cache: Optional[FileCache] = None,
            purge_cache: bool|None = False,
            compute_centerlines: bool|None = None,
            split_lesions_to_ccs:bool|None = None,
            perform_postprocessing: bool = True) -> None:

        # Loaded models in execution order: (model_module, resolved_config, model_role_name)
        self._model_entries: List[ModelEntry] = []
        self._device = f'cuda:{gpu}'

        self._cache = cache
        self._read_cache = (self._cache is not None) and (not purge_cache)
        self._write_cache = (self._cache is not None)

        self._main_config = self._main_model = None
        self._main_config_kwargs = {}
        self._additional_model_specs: List[Tuple[Optional[Union[StrPath, Config]], Optional[Union[SegmentationModule, StrPath]], Optional[str], dict[str, Any]]] = []
        self._output_merger = ModelOutputMerger()
        self._lung_bbox_planner = LungBboxPlanner(self._device, enabled=perform_postprocessing)

        self.perform_postprocessing = perform_postprocessing
        self.compute_centerlines = compute_centerlines
        self._requested_split_lesions_to_ccs = split_lesions_to_ccs
        self._sync_post_processing_flags()

    def set_main_model(self, main_config: Optional[Union[StrPath, Config]], main_model: Optional[Union[SegmentationModule, StrPath]], **kwargs) -> Self:
        self._main_config = main_config
        self._main_model = main_model
        self._main_config_kwargs = deepcopy(kwargs)

        return self

    def add_model(self,
                  config: Optional[Union[StrPath, Config]],
                  model: Optional[Union[SegmentationModule, StrPath]],
                  *,
                  name: Optional[str] = None,
                  **kwargs) -> Self:
        self._additional_model_specs.append((config, model, name, deepcopy(kwargs)))
        return self

    def _sync_post_processing_flags(self) -> None:
        self.split_lesions_to_ccs = self._requested_split_lesions_to_ccs if self._requested_split_lesions_to_ccs is not None else False

        if not self.perform_postprocessing and self.split_lesions_to_ccs:
            logging.warning("split_lesions_to_ccs is set to True while perform_postprocessing is set to False. Lesions will not be split to connected components.")

    def __call__(self, sample: PipelineSample) -> None:
        total_start = time.perf_counter()
        memory_tracker = PredictionMemoryTracker(self._device)

        # Load models on first cache miss
        self._ensure_models_loaded()
        self._ensure_models_on_device()
        memory_tracker.start_case()

        # Normalize inputs once because all configured models share orientation and spacing.
        orientation = self._model_entries[0][1].data.orientation
        result, denormalize_orientation = normalize_orientation({**sample.volumes, AFFINE: sample.affine}, orientation)
        
        with log_duration('HU standardization'):
            # Standardize HU values by matching 5th and 95th percentiles to a set value, and fix outer extreme values
            result[IMG] = standardize_HU_values(
                result[IMG].squeeze(0),
                device=self._device,
            ).unsqueeze(0)
        memory_tracker.note_gpu_process_memory()

        with log_duration('Preprocessing'):
            preprocessed_sample, denormalize_spacing = normalize_spacing({IMG: result[IMG], AFFINE: result[AFFINE]}, self._model_entries[0][1].data.spacing)
        memory_tracker.note_gpu_process_memory()

        full_infer_slices = tuple(slice(0, dim) for dim in preprocessed_sample[IMG].shape[1:])

        combined_indices: Optional[torch.Tensor] = None
        combined_probs: Optional[torch.Tensor] = None
        combined_segmentation_fnames: List[str] = []
        restrict_additional_to_lung_bbox = self.perform_postprocessing and len(self._additional_model_specs) > 0
        additional_infer_slices: Optional[Tuple[slice, slice, slice]] = None
        precomputed_lung_mask: Optional[torch.Tensor] = None

        for model_ind, (model, cfg, model_name) in enumerate(self._model_entries, start=1):
            model_start = time.perf_counter()
            binary_mode = getattr(cfg.train, 'binary_mode', False)
            num_segmentation_channels = cfg.num_segmentation_channels

            infer_slices = full_infer_slices if (additional_infer_slices is None or model_name == 'main') else additional_infer_slices
            pred_indices, pred_probs = self._predict_on_bbox(
                model,
                preprocessed_sample,
                infer_slices,
                patch_size=cfg.data.patch_size,
                min_blob_size_mmc=cfg.infer.min_blob_size_mmc,
                background_down_weight_factor=cfg.infer.background_down_weight_factor,
                binary_mode=binary_mode,
                num_segmentation_channels=num_segmentation_channels,
            )

            combined_indices, combined_probs, combined_segmentation_fnames = self._output_merger.merge(
                combined_indices,
                combined_probs,
                combined_segmentation_fnames,
                pred_indices,
                pred_probs,
                list(cfg.data.segmentation_fnames),
            )

            if model_name == 'main' and restrict_additional_to_lung_bbox:
                additional_infer_slices, precomputed_lung_mask = self._lung_bbox_planner.derive_from_main(
                    pred_indices,
                    list(cfg.data.segmentation_fnames),
                    preprocessed_sample,
                    binary_mode=binary_mode,
                )
                if additional_infer_slices is None:
                    logging.warning('Unable to derive lung bounding box from main model; additional models will run on full scan.')
                else:
                    logging.info('Using postprocessed lung bounding box to restrict additional model inference.')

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
            raise RuntimeError('No model outputs were produced during prediction.')

        sample.segmentation_fnames = tuple(combined_segmentation_fnames)

        pred_sample: TensorDict = {
            AFFINE: preprocessed_sample[AFFINE],
            IMG: preprocessed_sample[IMG],
            PRED_SEG_INDICES: combined_indices,
            PRED_SEG_PROBS: combined_probs,
        }

        pred_sample[IMG] = denormalize_spacing(pred_sample[IMG])
        pred_sample[PRED_SEG_INDICES] = denormalize_spacing(pred_sample[PRED_SEG_INDICES])
        pred_sample[PRED_SEG_PROBS] = denormalize_spacing(pred_sample[PRED_SEG_PROBS])

        postprocessing_lung_mask: Optional[torch.Tensor] = None
        if precomputed_lung_mask is not None:
            postprocessing_lung_mask = denormalize_spacing(precomputed_lung_mask)
            postprocessing_lung_mask = denormalize_orientation(postprocessing_lung_mask)

        # Return results to original orientation
        sample.volumes[PRED_SEG_INDICES] = denormalize_orientation(pred_sample[PRED_SEG_INDICES])
        sample.volumes[PRED_SEG_PROBS] = denormalize_orientation(pred_sample[PRED_SEG_PROBS])
        sample.volumes[IMG] = denormalize_orientation(pred_sample[IMG])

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
                binary_mode = getattr(self._model_entries[0][1].train, 'binary_mode', False)
                sample = post_process_segmentation(sample,
                                                   combined_segmentation_fnames,
                                                   self.split_lesions_to_ccs,
                                                   binary_mode,
                                                   precomputed_lung_mask=postprocessing_lung_mask,
                                                   device=self._device)
            memory_tracker.note_gpu_process_memory()

        if self.compute_centerlines:
            with log_duration('computing centerlines'):
                vessels_ind = get_label_index_from_fnames(combined_segmentation_fnames, 'vessel')
                
                vessels_pred_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]==vessels_ind
                path_finder = LungPathsFinder(target_map_boundary_dist=5.0,
                                            is_distance_in_voxels=True,
                                            endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                                            target_method=TargetMethod.LUNG_SEG,
                                            split_tree_to_ccs=True)
                
                pleura_ind = get_label_index_from_fnames(combined_segmentation_fnames, 'lung')
                lung_seg_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]==pleura_ind
                results = path_finder.run(sample.volumes[IMG].detach().numpy()[0], vessels_pred_np, sample.affine.detach().numpy(),
                                          lung_seg=lung_seg_np)
                sample.vessel_volume_trees = results['volume_tree']

            memory_tracker.note_gpu_process_memory()
        total_elapsed = time.perf_counter() - total_start

        print(memory_tracker.format_summary())
        logging.info('Completed prediction pipeline in %.2fs', total_elapsed)

    def _predict_on_bbox(self,
                         model: torch.nn.Module,
                         preprocessed_sample: TensorDict,
                         bbox_slices: Tuple[slice, slice, slice],
                         *,
                         patch_size: Tuple[int, int, int],
                         min_blob_size_mmc: Optional[float],
                         background_down_weight_factor: float,
                         binary_mode: bool,
                         num_segmentation_channels: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cropped_sample = {
            IMG: preprocessed_sample[IMG][(slice(None),) + bbox_slices],
            AFFINE: preprocessed_sample[AFFINE],
        }

        cropped_indices, cropped_probs = predict_on_preprocessed_sample(
            model,
            cropped_sample,
            device=self._device,
            patch_size=patch_size,
            min_blob_size_mmc=min_blob_size_mmc,
            background_down_weight_factor=background_down_weight_factor,
            binary_mode=binary_mode,
            num_segmentation_channels=num_segmentation_channels,
        )

        pred_indices = torch.zeros_like(preprocessed_sample[IMG], dtype=cropped_indices.dtype)
        pred_probs = torch.zeros((cropped_probs.size(0),) + tuple(preprocessed_sample[IMG].shape[1:]), dtype=cropped_probs.dtype)

        pred_indices[(slice(None),) + bbox_slices] = cropped_indices
        pred_probs[(slice(None),) + bbox_slices] = cropped_probs

        return pred_indices, pred_probs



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
                    self._model_entries.append((loaded_model, loaded_cfg, display_name))

        if not self._model_entries:
            raise TypeError('SegmentationPipeline was initialized without any model+config paths.')

        # Because preprocessing is shared across all segmentation models, they must agree on orientation.
        orientations = {cfg.data.orientation for _, cfg, _ in self._model_entries}

        if len(orientations) > 1:
            raise ValueError(f'Using multiple models with different orientations is unsupported when using shared preprocessing: {orientations}.')

        spacings = {cfg.data.spacing for _, cfg, _ in self._model_entries}
        if len(spacings) > 1:
            raise ValueError(f'Using multiple models with different spacing is unsupported when using shared preprocessing: {spacings}.')

    def _ensure_models_on_device(self) -> None:
        target_device = torch.device(self._device)

        for model, _, _ in self._model_entries:
            model_device = None
            first_param = next(model.parameters(), None)
            if first_param is not None:
                model_device = first_param.device

            if model_device != target_device:
                model.to(target_device)

    def _possibly_load_model_and_config(self, config: Optional[Union[StrPath, Config]], model: Optional[Union[SegmentationModule, StrPath]], **kwargs) -> Optional[Tuple[SegmentationModule, Config]]:
        model_cfg = None

        if (model is not None) and (config is not None):
            if not isinstance(config, Config):
                cfg = Config.from_path(config, **kwargs)
            else:
                cfg = config.replace(**kwargs)

            if not isinstance(model, SegmentationModule):
                model = SegmentationModule.load_from_checkpoint(model, self._device)

            model_cfg = model, cfg

        return model_cfg
