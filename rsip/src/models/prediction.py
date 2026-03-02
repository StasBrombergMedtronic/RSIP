from typing import Optional, Tuple
from functools import partial

import torch
from monai.data.utils import affine_to_spacing
from monai.transforms.utils import remove_small_objects

from rsip.src.typings import TensorDict
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.pytorch import evaluating
from rsip.src.utils.volumes.inference import infer_patchwise
from rsip.src.data import AFFINE, PRED_SEG_INDICES, PRED_SEG_PROBS, IMG, INPUT_SEG_INDICES, normalize_spacing


@torch.no_grad()
def predict_on_preprocessed_sample(module: torch.nn.Module,
                                   sample_for_preprocess: TensorDict,
                                   *,
                                   device: str,
                                   patch_size: Tuple[int, int, int],
                                   use_sliding_window: bool,
                                   min_blob_size_mmc: Optional[float],
                                   background_down_weight_factor: float,
                                   binary_mode: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    infer_keys = [IMG]

    if INPUT_SEG_INDICES in sample_for_preprocess:
        infer_keys.append(INPUT_SEG_INDICES)

    with log_duration('Predicting'), evaluating(module):
        sample_for_infer = {key: sample_for_preprocess[key].unsqueeze(0).to(device) for key in infer_keys}
        module = partial(forward_and_discard_deep_supervision_heads, module)
        pred_logits = infer_patchwise(infer_keys, module, sample_for_infer, patch_size, use_sliding_window, mask_key=INPUT_SEG_INDICES)
        pred_logits = pred_logits.squeeze(0)

        if binary_mode:
            pred_probs = torch.sigmoid(pred_logits)
        else:
            pred_probs = torch.nn.functional.softmax(pred_logits, dim=0)
            empty = pred_probs.eq(0.0).all(dim=0)
            pred_probs[0, empty] = 1.0

    with log_duration('Calculating prediction indices'):
        if binary_mode:
            prob_thresh = 0.5
            pred_indices = (pred_probs > prob_thresh).to(torch.uint8)
        else:
            weights = torch.ones(pred_probs.size(0), 1, 1, 1).to(pred_probs)
            weights[0, ...] = 1.0 / background_down_weight_factor
            down_weighted_pred_probs = pred_probs * weights
            pred_indices = torch.argmax(down_weighted_pred_probs.to(device), dim=0, keepdim=True).to(torch.uint8)

        if min_blob_size_mmc is not None:
            spacing = affine_to_spacing(sample_for_preprocess[AFFINE])
            pred_indices = remove_small_objects(pred_indices, min_blob_size_mmc, by_measure=True, pixdim=spacing)

    return pred_indices.to('cpu'), pred_probs.to('cpu')


@torch.no_grad()
def predict(module: torch.nn.Module, sample: TensorDict, *, device: str, spacing: Optional[Tuple[float, float, float]], patch_size: Tuple[int, int, int], use_sliding_window: bool, min_blob_size_mmc: Optional[float], background_down_weight_factor: float, binary_mode: bool = False) -> None:
    # We need to be mindful about which tensors we pass where
    # preprocessing needs image, affine and possibly input-seg, while inference does not need affine.
    preprocess_keys = [IMG, AFFINE]
    if INPUT_SEG_INDICES in sample:
        preprocess_keys.append(INPUT_SEG_INDICES)

    with log_duration('Preprocessing'):
        sample_for_preprocess = {key: sample[key] for key in preprocess_keys}
        sample_for_preprocess, denormalize_spacing = normalize_spacing(sample_for_preprocess, spacing)

    pred_indices, pred_probs = predict_on_preprocessed_sample(
        module,
        sample_for_preprocess,
        device=device,
        patch_size=patch_size,
        use_sliding_window=use_sliding_window,
        min_blob_size_mmc=min_blob_size_mmc,
        background_down_weight_factor=background_down_weight_factor,
        binary_mode=binary_mode,
    )

    pred_probs = denormalize_spacing(pred_probs)
    pred_indices = denormalize_spacing(pred_indices)

    sample[PRED_SEG_INDICES] = pred_indices
    sample[PRED_SEG_PROBS] = pred_probs


def forward_and_discard_deep_supervision_heads(module: torch.nn.Module, x: TensorDict) -> torch.Tensor:
    logits: torch.Tensor = module(x)

    # If there is an extra dimension for deep supervision, take only the main head (at index 0)
    if logits.dim() == 6:
        logits = logits[:, 0, ...]

    return logits


# Removed duplicate function - now using erode_mask_mm from mask_ops
# Previously named: erode_by_measure

def axially_partition_mask(mask: torch.Tensor, mid_point: int) -> Tuple[torch.Tensor, torch.Tensor]:
    lower = torch.zeros_like(mask)
    lower_indices = list(range(0, mid_point))
    lower[..., lower_indices] = mask[..., lower_indices]

    upper = torch.zeros_like(mask)
    upper_indices = list(range(mid_point, mask.shape[-1]))
    upper[..., upper_indices] = mask[..., upper_indices]

    return lower, upper
