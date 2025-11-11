from typing import List, Tuple, Optional, Union
from typing_extensions import Self
from copy import deepcopy

from useful_types import StrPath
import torch
from scipy import ndimage as ndi

from rsip.src.typings import FileCache, TensorDict
from rsip.src.utils.loggers import log_duration
from rsip.src.config import Config
from rsip.src.data import PRED_SEG_INDICES, AFFINE, IMG, PRED_SEG_PROBS, normalize_orientation
from rsip.src.models import SegmentationModule, predict
from rsip.src.centerlines import LungPathsFinder, keep_large_connected_component_binary

from .typings import PipelineSample


class SegmentationPipeline:
    def __init__(self, gpu: int, cache: Optional[FileCache] = None, purge_cache: bool = False, compute_centerlines: bool = True) -> None:
        self._models_cfgs: List[Tuple[torch.nn.Module, Config]] = []
        self._device = f'cuda:{gpu}'

        self._cache = cache
        self._read_cache = (self._cache is not None) and (not purge_cache)
        self._write_cache = (self._cache is not None)

        self._roi_config = self._roi_model = self._main_config = self._main_model = None
        self._roi_config_kwargs, self._main_config_kwargs = {}, {}

        self.compute_centerlines = compute_centerlines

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
        with log_duration('Postprocessing'):
            sample = self._post_process_segmentation(sample)

        if self.compute_centerlines:
            with log_duration('Postprocessing'):
                vessels_ind = next(
                    i for i, x in enumerate(self._models_cfgs[0][1].data.segmentation_fnames) if 'vessels' in x) + 1  # +1 because of BG

                vessels_pred_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]==vessels_ind
                path_finder = LungPathsFinder()
                results = path_finder.run(sample.volumes[IMG].detach().numpy()[0], vessels_pred_np, sample.affine.detach().numpy())
                sample.vessel_volume_tree = results['volume_tree']


    def _post_process_segmentation(self, sample: PipelineSample) -> PipelineSample:
        #post process - create a non BG mask, close it, keep only largest CC and remove anything outside the mask
        pred_np = sample.volumes[PRED_SEG_INDICES].detach().numpy()[0]
        bg_mask = pred_np==0
        non_bg_mask = ~bg_mask
        #keep largest CC after closing
        cleaned_non_bg_mask = keep_large_connected_component_binary(non_bg_mask, closing_size=9)

        pred_np[cleaned_non_bg_mask==0] = 0  # set to BG anything outside the cleaned mask

        #find label of lesion
        lesion_ind = next(i for i, x in enumerate(self._models_cfgs[0][1].data.segmentation_fnames) if 'lesion' in x) + 1  # +1 because of BG
        lesions_seg = pred_np==lesion_ind
        #split lesions to connected components
        ccs, num_components = ndi.label(lesions_seg)
        pred_np[lesions_seg>0] = ccs[lesions_seg>0] + lesion_ind-1

        cleaned_non_bg_mask = torch.tensor(cleaned_non_bg_mask).unsqueeze(0).to(sample.volumes[PRED_SEG_INDICES].device)
        #apply final mask
        sample.volumes[PRED_SEG_INDICES] = torch.tensor(pred_np).unsqueeze(0).to(sample.volumes[PRED_SEG_INDICES].device)
        sample.volumes[PRED_SEG_PROBS] = sample.volumes[PRED_SEG_PROBS]*cleaned_non_bg_mask.unsqueeze(1)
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

