from typing import Optional, Sequence, Tuple, Union
from functools import partial
from time import perf_counter
import logging

import torch
from monai.data.utils import affine_to_spacing
from monai.transforms.utils import remove_small_objects

from rsip.src.typings import TensorDict
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.pytorch import evaluating
from rsip.src.utils.volumes.inference import infer_patchwise
from rsip.src.data import AFFINE, IMG, CONTEXT_IMG

SegmentationWeights = Optional[Sequence[float]]
"""Optional per-channel segmentation probability multipliers."""


@torch.no_grad()
def predict_on_preprocessed_sample(module: torch.nn.Module,
                                   sample_for_preprocess: TensorDict,
                                   *,
                                   device: str,
                                   patch_size: Tuple[int, int, int],
                                   min_blob_size_mmc: Optional[float],
                                   segmentation_weights: SegmentationWeights,
                                   binary_mode: bool = False,
                                   num_segmentation_channels: Optional[int] = None,
                                   return_auxiliary_outputs: bool = False,
                                   context_patch_scale: Optional[Tuple[float,
                                                                       float, float]] = None,
                                   context_source: Optional[torch.Tensor] = None,
                                   context_location_offset: Tuple[int, int, int] = (0, 0, 0),
                                   stream_patches_from_cpu: bool = False,
                                   index_chunk_depth: Optional[int] = 16) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Predict labels and retain the complete CPU probability map.

    Label selection uses bounded GPU blocks by default. Pass
    ``index_chunk_depth=None`` to use the full-volume reduction instead.
    """

    if index_chunk_depth is not None and index_chunk_depth < 1:
        raise ValueError('index_chunk_depth must be positive')

    if not binary_mode:
        _validate_segmentation_weights(
            segmentation_weights, num_segmentation_channels)

    infer_keys = [IMG]

    with log_duration('Predicting'), evaluating(module):
        input_device = 'cpu' if stream_patches_from_cpu else device
        sample_for_infer = {key: sample_for_preprocess[key].unsqueeze(
            0).to(input_device) for key in infer_keys}
        context_source_for_infer = None
        if context_patch_scale is not None:
            context_source_for_infer = sample_for_preprocess[
                IMG] if context_source is None else context_source
            if context_source_for_infer.ndim == 4:
                context_source_for_infer = context_source_for_infer.unsqueeze(
                    0)
            context_source_for_infer = context_source_for_infer.to(input_device)

        module = partial(forward_and_discard_deep_supervision_heads, module)
        pred_logits = infer_patchwise(
            infer_keys,
            module,
            sample_for_infer,
            patch_size,
            context_patch_scale=context_patch_scale,
            context_source=context_source_for_infer,
            context_location_offset=context_location_offset,
            context_key=CONTEXT_IMG,
            patch_device=device if stream_patches_from_cpu else None,
        )
        del sample_for_infer
        pred_logits = pred_logits.squeeze(0)
        auxiliary_outputs = None
        segmentation_logits = pred_logits
        if num_segmentation_channels is not None:
            if num_segmentation_channels <= 0 or num_segmentation_channels > pred_logits.shape[0]:
                raise ValueError(
                    'num_segmentation_channels must be in [1, output_channels], '
                    f'got {num_segmentation_channels} for logits shape {tuple(pred_logits.shape)}')
            segmentation_logits = pred_logits[:num_segmentation_channels]
            if return_auxiliary_outputs:
                auxiliary_outputs = pred_logits[num_segmentation_channels:]
        elif return_auxiliary_outputs:
            auxiliary_outputs = pred_logits[:0]

        if binary_mode:
            pred_probs = torch.sigmoid(segmentation_logits)
        else:
            pred_probs = torch.nn.functional.softmax(
                segmentation_logits, dim=0)
            empty = pred_probs.eq(0.0).all(dim=0)
            pred_probs[0, empty] = 1.0
        del pred_logits
        del segmentation_logits

    index_device = torch.device(device)
    use_cuda_timing = index_device.type == 'cuda' and torch.cuda.is_available()
    if use_cuda_timing:
        torch.cuda.synchronize(index_device)
        cuda_start = torch.cuda.Event(enable_timing=True)
        cuda_end = torch.cuda.Event(enable_timing=True)
        cuda_start.record()
    wall_start = perf_counter()
    # Keep the CPU probabilities: index selection does not modify them.
    cpu_pred_probs = pred_probs.to('cpu')
    with log_duration('Calculating prediction indices'):
        # Reduce bounded GPU blocks while retaining the complete CPU probability
        # map for callers that merge confidences from multiple models. None
        # explicitly selects the legacy full-volume reduction.
        if index_chunk_depth is not None:
            output_shape = cpu_pred_probs.shape if binary_mode else (1, *cpu_pred_probs.shape[1:])
            pred_indices = torch.empty(output_shape, dtype=torch.uint8, device='cpu')
            weights = None if binary_mode else _channel_prediction_weights(
                cpu_pred_probs, segmentation_weights).to(device)
            for start in range(0, cpu_pred_probs.shape[1], index_chunk_depth):
                block_slice = (slice(None), slice(start, start + index_chunk_depth))
                block = cpu_pred_probs[block_slice].to(device)
                labels = (block > .5) if binary_mode else (block * weights).argmax(dim=0, keepdim=True)
                pred_indices[block_slice] = labels.to(device='cpu', dtype=torch.uint8)
                del block, labels
        else:
            pred_probs = pred_probs.to(device, non_blocking=True)
            if binary_mode:
                prob_thresh = 0.5
                pred_indices = (pred_probs > prob_thresh).to(torch.uint8)
            else:
                weights = _channel_prediction_weights(
                    pred_probs, segmentation_weights)
                down_weighted_pred_probs = pred_probs * weights
                pred_indices = torch.argmax(
                    down_weighted_pred_probs, dim=0, keepdim=True).to(torch.uint8)
                del down_weighted_pred_probs

        if min_blob_size_mmc is not None:
            spacing = affine_to_spacing(sample_for_preprocess[AFFINE])
            pred_indices = remove_small_objects(
                pred_indices.to(device), min_blob_size_mmc, by_measure=True, pixdim=spacing)
    if use_cuda_timing:
        cuda_end.record()
        torch.cuda.synchronize(index_device)
        gpu_elapsed_ms = cuda_start.elapsed_time(cuda_end)
    else:
        gpu_elapsed_ms = None
    wall_end = perf_counter()
    logging.info(
        'Prediction-index reduction finished on %s at %.6f; wall %.3fs%s.',
        index_device, wall_end, wall_end - wall_start,
        '' if gpu_elapsed_ms is None else f'; GPU {gpu_elapsed_ms / 1000:.3f}s',
    )

    if return_auxiliary_outputs:
        if auxiliary_outputs is None:
            auxiliary_outputs = pred_probs.new_empty(
                (0,) + tuple(pred_probs.shape[1:]))
        return pred_indices.to('cpu'), cpu_pred_probs, auxiliary_outputs.to('cpu')

    return pred_indices.to('cpu'), cpu_pred_probs


def _validate_segmentation_weights(segmentation_weights: SegmentationWeights,
                                   num_segmentation_channels: Optional[int]) -> None:
    """Validate segmentation_weights eagerly, before running (costly) inference."""
    if segmentation_weights is None:
        return

    if isinstance(segmentation_weights, (int, float)):
        raise TypeError(
            'segmentation_weights must be a vector with one value per '
            'segmentation channel. Scalar background_down_weight_factor values '
            'are no longer supported. Convert old scalar x to [1 / x, 1.0, ...].'
        )

    num_weights = len(segmentation_weights)
    if num_segmentation_channels is not None and num_weights != num_segmentation_channels:
        raise ValueError(
            'segmentation_weights vector length must match prediction channels, '
            f'got {num_weights} weights for {num_segmentation_channels} channels')


def _channel_prediction_weights(pred_probs: torch.Tensor,
                                segmentation_weights: SegmentationWeights) -> torch.Tensor:
    if segmentation_weights is None:
        return torch.ones(pred_probs.size(0), 1, 1, 1).to(pred_probs)

    weights = torch.as_tensor(
        segmentation_weights, dtype=pred_probs.dtype, device=pred_probs.device)
    if weights.numel() != pred_probs.size(0):
        raise ValueError(
            'segmentation_weights vector length must match prediction channels, '
            f'got {weights.numel()} weights for {pred_probs.size(0)} channels')

    return weights.reshape(-1, 1, 1, 1)


def forward_and_discard_deep_supervision_heads(module: torch.nn.Module, x: TensorDict) -> torch.Tensor:
    logits: torch.Tensor = module(x)

    # If there is an extra dimension for deep supervision, take only the main head (at index 0)
    if logits.dim() == 6:
        logits = logits[:, 0, ...]

    return logits
