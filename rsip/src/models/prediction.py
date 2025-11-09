from typing import Optional, Tuple
from functools import partial

import torch
from monai.data.utils import affine_to_spacing
from monai.transforms.utils import remove_small_objects

from rsip.src.typings import TensorDict
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.pytorch import evaluating
from rsip.src.utils.volumes import infer_patchwise
from rsip.src.data import AFFINE, PRED_SEG_INDICES, PRED_SEG_PROBS, IMG, INPUT_SEG_INDICES, normalize_spacing


@torch.no_grad()
def predict(module: torch.nn.Module, sample: TensorDict, *, device: str, spacing: Optional[Tuple[float, float, float]], patch_size: Tuple[int, int, int], use_sliding_window: bool, min_blob_size_mmc: Optional[float], background_down_weight_factor: float) -> None:
    # We need to be mindful about which tensors we pass where
    # preprocessing needs image, affine and possibly input-seg, while inference does not need affine.
    preprocess_keys = [IMG, AFFINE]
    infer_keys = [IMG]

    if INPUT_SEG_INDICES in sample:
        preprocess_keys.append(INPUT_SEG_INDICES)
        infer_keys.append(INPUT_SEG_INDICES)

    with log_duration('Preprocessing'):
        sample_for_preprocess = {key: sample[key] for key in preprocess_keys}
        sample_for_preprocess, denormalize_spacing = normalize_spacing(sample_for_preprocess, spacing)

    with log_duration('Predicting'), evaluating(module):
        sample_for_infer = {key: sample_for_preprocess[key].unsqueeze(0).to(device) for key in infer_keys}
        module = partial(forward_and_discard_deep_supervision_heads, module)
        pred_probs = infer_patchwise(infer_keys, module, sample_for_infer, patch_size, use_sliding_window, mask_key=INPUT_SEG_INDICES)
        pred_probs = pred_probs.squeeze(0)

        # Some voxels might have not been visited by any patches (because they are considered background a-priori)
        # In this case their probabilities would be zero for all classes so we need to manually set the background probability to 1
        # If we don't do this the argmax would still give the expected result, but the probability map has other uses later so
        # its channels should sum to one.
        empty = pred_probs.eq(0.0).all(dim=0)
        pred_probs[0, empty] = 1.0

    with log_duration('Calculating prediction indices'):
        # Apply argmax to probabilities map after background channel has been down weighted
        weights = torch.ones(pred_probs.size(0), 1, 1, 1).to(pred_probs)
        weights[0, ...] = 1.0 / background_down_weight_factor
        down_weighted_pred_probs = pred_probs * weights
        pred_indices = torch.argmax(down_weighted_pred_probs.to('cuda'), dim=0, keepdim=True).to(torch.uint8)

        pred_probs = denormalize_spacing(pred_probs.to('cpu'))
        pred_indices = denormalize_spacing(pred_indices.to('cpu'))



        if min_blob_size_mmc is not None:
            spacing = affine_to_spacing(sample[AFFINE])
            pred_indices = remove_small_objects(pred_indices, min_blob_size_mmc, by_measure=True, pixdim=spacing)

    sample[PRED_SEG_INDICES] = pred_indices
    sample[PRED_SEG_PROBS] = pred_probs


def forward_and_discard_deep_supervision_heads(module: torch.nn.Module, x: TensorDict) -> torch.Tensor:
    y_pred: torch.Tensor = module(x)

    # If there is an extra dimension for deep supervision, take only the main head (at index 0)
    if y_pred.dim() == 6:
        y_pred = y_pred[:, 0, ...]

    return y_pred


def erode_by_measure(mask: torch.Tensor, affine: torch.Tensor, size_mm: float) -> torch.Tensor:
    spacing = affine_to_spacing(affine)
    filter_size = torch.div(size_mm, spacing).int()
    filter_size = filter_size // 2 * 2 + 1  # Nearest odd

    # ChatGPT with small changes:

    # Ensure the input tensor is binary (0 or 1)
    mask = mask.bool()
    in_channels = mask.size(0)

    # Create a kernel for the erosion operation
    kernel: torch.Tensor = torch.ones(1, in_channels, *filter_size, dtype=torch.bool, device=mask.device)

    # Perform binary erosion using the dilation of the negated input tensor
    mask = torch.nn.functional.conv3d(mask.unsqueeze(0).float(), kernel.float(), padding='same')

    # Apply erosion: Set values to 1 where the convolution result equals the number of elements in the kernel
    mask = (mask == (kernel.numel() // in_channels)).float().squeeze(0)

    return mask


def axially_partition_mask(mask: torch.Tensor, mid_point: int) -> Tuple[torch.Tensor, torch.Tensor]:
    lower = torch.zeros_like(mask)
    lower_indices = list(range(0, mid_point))
    lower[..., lower_indices] = mask[..., lower_indices]

    upper = torch.zeros_like(mask)
    upper_indices = list(range(mid_point, mask.shape[-1]))
    upper[..., upper_indices] = mask[..., upper_indices]

    return lower, upper
