from math import ceil
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


ContextPatchScale = Union[float, Sequence[float]]


def normalize_context_patch_scale(value: Optional[ContextPatchScale]) -> Optional[Tuple[float, float, float]]:
    if value is None:
        return None

    if isinstance(value, bool):
        raise TypeError('context_patch_scale must be a number or a sequence of three numbers.')

    if isinstance(value, (int, float)):
        scale = (float(value),) * 3
    elif isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise ValueError('context_patch_scale must be a scalar or contain exactly three values.')
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            raise TypeError('context_patch_scale entries must be numbers.')
        scale = tuple(float(item) for item in value)
    else:
        raise TypeError('context_patch_scale must be a number or a sequence of three numbers.')

    if any(item < 1.0 for item in scale):
        raise ValueError('context_patch_scale values must be >= 1.')
    if all(item == 1.0 for item in scale):
        raise ValueError('context_patch_scale must enlarge at least one spatial dimension.')

    return scale


def context_patch_size_from_scale(
    patch_size: Sequence[int],
    context_patch_scale: Sequence[float],
) -> Tuple[int, int, int]:
    if len(patch_size) != 3:
        raise ValueError('patch_size must contain exactly three values.')
    if len(context_patch_scale) != 3:
        raise ValueError('context_patch_scale must contain exactly three values.')

    return tuple(int(ceil(size * scale)) for size, scale in zip(patch_size, context_patch_scale))


def crop_and_downsample_context_patch(
    volume: torch.Tensor,
    center: Sequence[int],
    patch_size: Sequence[int],
    context_patch_scale: Sequence[float],
    *,
    pad_value: float = -1000.0,
) -> torch.Tensor:
    context_patch_size = context_patch_size_from_scale(patch_size, context_patch_scale)
    context_patch = crop_centered_spatial(volume, center, context_patch_size, pad_value=pad_value)
    return resize_3d(context_patch, tuple(int(size) for size in patch_size))


def crop_centered_spatial(
    tensor: torch.Tensor,
    center: Sequence[int],
    spatial_size: Sequence[int],
    *,
    pad_value: float = 0.0,
) -> torch.Tensor:
    if tensor.ndim < 4:
        raise ValueError(f'Expected tensor with at least one channel and three spatial dimensions, got shape {tuple(tensor.shape)}.')
    if len(center) != 3:
        raise ValueError('center must contain exactly three values.')
    if len(spatial_size) != 3:
        raise ValueError('spatial_size must contain exactly three values.')

    spatial_size = tuple(int(size) for size in spatial_size)
    center = tuple(int(coord) for coord in center)
    spatial_shape = tuple(int(size) for size in tensor.shape[-3:])
    starts = tuple(coord - size // 2 for coord, size in zip(center, spatial_size))
    ends = tuple(start + size for start, size in zip(starts, spatial_size))

    output = tensor.new_full((*tensor.shape[:-3], *spatial_size), pad_value)
    source_slices = []
    target_slices = []

    for start, end, dim_size in zip(starts, ends, spatial_shape):
        source_start = max(start, 0)
        source_end = min(end, dim_size)
        if source_start >= source_end:
            return output

        target_start = source_start - start
        target_end = target_start + (source_end - source_start)
        source_slices.append(slice(source_start, source_end))
        target_slices.append(slice(target_start, target_end))

    output[(..., *target_slices)] = tensor[(..., *source_slices)]
    return output


def resize_3d(tensor: torch.Tensor, spatial_size: Tuple[int, int, int]) -> torch.Tensor:
    if tuple(tensor.shape[-3:]) == tuple(spatial_size):
        return tensor
    if tensor.ndim == 4:
        return F.interpolate(
            tensor.unsqueeze(0),
            size=spatial_size,
            mode='trilinear',
            align_corners=False,
        ).squeeze(0)
    if tensor.ndim == 5:
        return F.interpolate(
            tensor,
            size=spatial_size,
            mode='trilinear',
            align_corners=False,
        )
    raise ValueError(f'Expected a 4D or 5D tensor for trilinear resizing, got shape {tuple(tensor.shape)}.')
