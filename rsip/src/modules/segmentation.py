from typing import List, Tuple, Optional, Union
from typing_extensions import Self
from copy import deepcopy
import logging

from useful_types import StrPath
import torch

from rsip.src.centerlines.enums_and_configs import EndpointMethod, TargetMethod

from rsip.src.typings import FileCache, TensorDict
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.loggers import log_duration
from rsip.src.config import Config
from rsip.src.data import PRED_SEG_INDICES, AFFINE, IMG, PRED_SEG_PROBS, normalize_orientation
from rsip.src.models import SegmentationModule, predict
from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.utils.volumes.intensity import standardize_HU_values

from .postprocessing import post_process_segmentation
from .typings import PipelineSample


class SegmentationPipeline:
    def __init__(
            self,
            gpu: int,
            cache: Optional[FileCache] = None,
            purge_cache: bool|None = False,
            compute_centerlines: bool|None = None,
            split_lesions_to_ccs:bool|None = None,
            perform_postprocessing: bool = True) -> None:

        self._models_cfgs: List[Tuple[torch.nn.Module, Config]] = []
        self._device = f'cuda:{gpu}'

        self._cache = cache
        self._read_cache = (self._cache is not None) and (not purge_cache)
        self._write_cache = (self._cache is not None)

        self._roi_config = self._roi_model = self._main_config = self._main_model = None
        self._roi_config_kwargs, self._main_config_kwargs = {}, {}

        self.perform_postprocessing = perform_postprocessing
        self.compute_centerlines = compute_centerlines
        self._requested_split_lesions_to_ccs = split_lesions_to_ccs
        self._sync_post_processing_flags()

    def set_main_model(self, main_config: Optional[Union[StrPath, Config]], main_model: Optional[Union[SegmentationModule, StrPath]], **kwargs) -> Self:
        self._main_config = main_config
        self._main_model = main_model
        self._main_config_kwargs = deepcopy(kwargs)

        return self

    def _sync_post_processing_flags(self) -> None:
        self.split_lesions_to_ccs = self._requested_split_lesions_to_ccs if self._requested_split_lesions_to_ccs is not None else False

        if not self.perform_postprocessing and self.split_lesions_to_ccs:
            logging.warning("split_lesions_to_ccs is set to True while perform_postprocessing is set to False. Lesions will not be split to connected components.")

    def __call__(self, sample: PipelineSample) -> None:
        # Load models on first cache miss
        self._ensure_models_loaded()

        # Normalize inputs' orientation and segment head (this is done once for both ROI and main models)
        orientation = self._models_cfgs[0][1].data.orientation
        result, denormalize_orientation = normalize_orientation({**sample.volumes, AFFINE: sample.affine}, orientation)
        
        with log_duration('HU standardization'):
            # Standardize HU values by matching 5th and 95th percentiles to a set value, and fix outer extreme values
            result[IMG] = standardize_HU_values(
                result[IMG].squeeze(0),
                device=self._device,
            ).unsqueeze(0)

        affine = result.pop(AFFINE)
        pred_sample: TensorDict = {**result, AFFINE: affine}

        # Apply models one after the other, use the previous model's output as an (optional) input for the next model
        for model, cfg in self._models_cfgs:
            binary_mode = getattr(cfg.train, 'binary_mode', False)
            predict(model, pred_sample,
                    device=self._device,
                    spacing=cfg.data.spacing,
                    patch_size=cfg.data.patch_size,
                    use_sliding_window=cfg.infer.use_sliding_window,
                    min_blob_size_mmc=cfg.infer.min_blob_size_mmc,
                    background_down_weight_factor=cfg.infer.background_down_weight_factor,
                    binary_mode=binary_mode)

        pred_seg_indices_np = pred_sample[PRED_SEG_INDICES].numpy()[0]
        pred_sample[PRED_SEG_INDICES] = torch.tensor(pred_seg_indices_np).unsqueeze(0)

        # Return results to original orientation
        sample.volumes[PRED_SEG_INDICES] = denormalize_orientation(pred_sample[PRED_SEG_INDICES])
        sample.volumes[PRED_SEG_PROBS] = denormalize_orientation(pred_sample[PRED_SEG_PROBS])
        sample.volumes[IMG] = denormalize_orientation(pred_sample[IMG])

        # Proactively release GPU memory before CuPy postprocessing
        try:
            del pred_sample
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
        except Exception:
            pass

        # Post process segmentation
        if self.perform_postprocessing:
            with log_duration('Postprocessing'):
                cfg = self._models_cfgs[0][1]
                seg_names = cfg.data.segmentation_fnames
                binary_mode = getattr(cfg.train, 'binary_mode', False)
                sample = post_process_segmentation(sample, seg_names, self.split_lesions_to_ccs, binary_mode)

        if self.compute_centerlines:
            with log_duration('computing centerlines'):
                vessels_ind = get_label_index_from_fnames(self._models_cfgs[0][1].data.segmentation_fnames, 'vessel')
                
                vessels_pred_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]==vessels_ind
                path_finder = LungPathsFinder(target_map_boundary_dist=5.0,
                                            is_distance_in_voxels=True,
                                            endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                                            target_method=TargetMethod.LUNG_SEG,
                                            split_tree_to_ccs=True)
                
                pleura_ind = get_label_index_from_fnames(self._models_cfgs[0][1].data.segmentation_fnames, 'lung')
                lung_seg_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]==pleura_ind
                results = path_finder.run(sample.volumes[IMG].detach().numpy()[0], vessels_pred_np, sample.affine.detach().numpy(),
                                          lung_seg=lung_seg_np)
                sample.vessel_volume_trees = results['volume_tree']



    def _ensure_models_loaded(self) -> None:
        if self._models_cfgs:
            return

        with log_duration('Loading models and config'):
            if roi_model_cfg := self._possibly_load_model_and_config(self._roi_config, self._roi_model, **self._roi_config_kwargs):
                self._models_cfgs.insert(0, roi_model_cfg)

            if main_model_cfg := self._possibly_load_model_and_config(self._main_config, self._main_model, **self._main_config_kwargs):
                self._models_cfgs.append(main_model_cfg)

        if not self._models_cfgs:
            raise TypeError('VesselSegmentation initialized with neither main nor ROI model+config paths.')

        # Because orientation is applied once for all segmentation algorithms we make sure they all expect the same orientation
        orientations = {cfg.data.orientation for _, cfg in self._models_cfgs}

        if len(orientations) > 1:
            raise ValueError(f'Using HeadAndVesselSegmentation with ROI and main models that use different orientations: {orientations}.')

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
