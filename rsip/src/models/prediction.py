from typing import Optional, Tuple
from functools import partial

import torch
from monai.data.utils import affine_to_spacing
from monai.transforms.utils import remove_small_objects

from rsip.src.typings import TensorDict
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.pytorch import evaluating
from rsip.src.utils.volumes.inference import infer_patchwise
from rsip.src.data import AFFINE, IMG


@torch.no_grad()
def predict_on_preprocessed_sample(module: torch.nn.Module,
                                   sample_for_preprocess: TensorDict,
                                   *,
                                   device: str,
                                   patch_size: Tuple[int, int, int],
                                   min_blob_size_mmc: Optional[float],
                                   background_down_weight_factor: float,
                                   binary_mode: bool = False,
                                   num_segmentation_channels: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:

    infer_keys = [IMG]

    with log_duration('Predicting'), evaluating(module):
        sample_for_infer = {key: sample_for_preprocess[key].unsqueeze(
            0).to(device) for key in infer_keys}
        module = partial(forward_and_discard_deep_supervision_heads, module)
        pred_logits = infer_patchwise(
            infer_keys, module, sample_for_infer, patch_size)
        del sample_for_infer
        pred_logits = pred_logits.squeeze(0)
        if num_segmentation_channels is not None:
            if num_segmentation_channels <= 0 or num_segmentation_channels > pred_logits.shape[0]:
                raise ValueError(
                    'num_segmentation_channels must be in [1, output_channels], '
                    f'got {num_segmentation_channels} for logits shape {tuple(pred_logits.shape)}')
            pred_logits = pred_logits[:num_segmentation_channels]

        if binary_mode:
            pred_probs = torch.sigmoid(pred_logits)
        else:
            pred_probs = torch.nn.functional.softmax(pred_logits, dim=0)
            empty = pred_probs.eq(0.0).all(dim=0)
            pred_probs[0, empty] = 1.0
        del pred_logits

    with log_duration('Calculating prediction indices'):
        if binary_mode:
            prob_thresh = 0.5
            pred_indices = (pred_probs > prob_thresh).to(torch.uint8)
        else:
            weights = torch.ones(pred_probs.size(0), 1, 1, 1).to(pred_probs)
            weights[0, ...] = 1.0 / background_down_weight_factor
            down_weighted_pred_probs = pred_probs * weights
            pred_indices = torch.argmax(
                down_weighted_pred_probs, dim=0, keepdim=True).to(torch.uint8)
            del down_weighted_pred_probs

        if min_blob_size_mmc is not None:
            spacing = affine_to_spacing(sample_for_preprocess[AFFINE])
            pred_indices = remove_small_objects(
                pred_indices, min_blob_size_mmc, by_measure=True, pixdim=spacing)

    return pred_indices.to('cpu'), pred_probs.to('cpu')


def forward_and_discard_deep_supervision_heads(module: torch.nn.Module, x: TensorDict) -> torch.Tensor:
    logits: torch.Tensor = module(x)

    # If there is an extra dimension for deep supervision, take only the main head (at index 0)
    if logits.dim() == 6:
        logits = logits[:, 0, ...]

    return logits
