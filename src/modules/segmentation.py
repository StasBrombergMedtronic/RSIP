from typing import List, Tuple, Optional, Union
from typing_extensions import Self
from tempfile import TemporaryDirectory
from copy import deepcopy
import os

import numpy as np
from useful_types import StrPath
import torch
import torch.nn.functional as F
import nibabel as nib

from src.typings import FileCache, TensorDict
from src.utils.io import write_nifti, read_nifti
from src.utils.loggers import log_duration
from src.config import Config
from src.data import PRED_SEG_INDICES, INPUT_SEG_INDICES, AFFINE, IMG, LUNGS_SEG_INDICES, PRED_SEG_PROBS, normalize_orientation
from src.models import SegmentationModule, predict
from src.centerlines import LungPathsFinder, keep_large_connected_component_for_label

from .typings import PipelineSample


class SegmentationPipeline:
    def __init__(self, gpu: int, cache: Optional[FileCache] = None, purge_cache: bool = False):
        self._models_cfgs: List[Tuple[torch.nn.Module, Config]] = []
        self._device = f'cuda:{gpu}'

        self._cache = cache
        self._read_cache = (self._cache is not None) and (not purge_cache)
        self._write_cache = (self._cache is not None)

        self._roi_config = self._roi_model = self._main_config = self._main_model = None
        self._roi_config_kwargs, self._main_config_kwargs = {}, {}

    def set_main_model(self, main_config: Optional[Union[StrPath, Config]], main_model: Optional[Union[SegmentationModule, StrPath]], **kwargs) -> Self:
        self._main_config = main_config
        self._main_model = main_model
        self._main_config_kwargs = deepcopy(kwargs)

        return self

    def __call__(self, sample: PipelineSample) -> None:
        # Load models on first cache miss
        self._ensure_models_loaded()

        # Normalize inputs' orientation and segment head (this is done once for both ROI and main models)
        orientation = self._models_cfgs[0][1].data.orientation
        result, denormalize_orientation = normalize_orientation({**sample.volumes, AFFINE: sample.affine}, orientation)
        affine = result.pop(AFFINE)
        pred_sample: TensorDict = {**result, AFFINE: affine}

        # Apply models one after the other, use the previous model's output as an (optional) input for the next model
        for model, cfg in self._models_cfgs:
            predict(model, pred_sample,
                    device=self._device,
                    spacing=cfg.data.spacing,
                    patch_size=cfg.data.patch_size,
                    use_sliding_window=cfg.infer.use_sliding_window,
                    min_blob_size_mmc=cfg.infer.min_blob_size_mmc,
                    background_down_weight_factor=cfg.infer.background_down_weight_factor)

        pred_seg_indices_np = pred_sample[PRED_SEG_INDICES].numpy()[0]
        pred_sample[PRED_SEG_INDICES] = torch.tensor(pred_seg_indices_np).unsqueeze(0)

        # Return results to original orientation
        sample.volumes[PRED_SEG_INDICES] = denormalize_orientation(pred_sample[PRED_SEG_INDICES])
        sample.volumes[PRED_SEG_PROBS] = denormalize_orientation(pred_sample[PRED_SEG_PROBS])
        sample.volumes[IMG] = denormalize_orientation(pred_sample[IMG])
        # Post process segmentation
        sample = self._post_process_segmentation(sample)

        vessels_ind = next(
            i for i, x in enumerate(self._models_cfgs[0][1].data.segmentation_fnames) if 'vessels' in x) + 1  # +1 because of BG

        vessels_pred_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]==vessels_ind
        path_finder = LungPathsFinder()
        results = path_finder.run(sample.volumes[IMG].detach().numpy()[0], vessels_pred_np, sample.affine.detach().numpy())
        sample.vessel_volume_tree = results['volume_tree']

    def _post_process_segmentation(self, sample: PipelineSample) -> PipelineSample:
        #post process - create a non BG mask, close it, keep only largest CC and remove anything outside the mask
        bg_mask = sample.volumes[PRED_SEG_INDICES]==0
        non_bg_mask = ~bg_mask
        non_bg_mask_np = non_bg_mask.squeeze().cpu().numpy().astype(np.uint8)
        #keep largest CC after closing
        cleaned_non_bg_mask_np = keep_large_connected_component_for_label(non_bg_mask_np, closing_size=9)
        cleaned_non_bg_mask = torch.tensor(cleaned_non_bg_mask_np).unsqueeze(0).to(non_bg_mask.device)
        final_mask = cleaned_non_bg_mask
        #apply final mask
        sample.volumes[PRED_SEG_INDICES] = sample.volumes[PRED_SEG_INDICES]*final_mask
        sample.volumes[PRED_SEG_PROBS] = sample.volumes[PRED_SEG_PROBS]*final_mask.unsqueeze(1)
        return sample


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

