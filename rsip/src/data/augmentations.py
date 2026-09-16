from typing import Callable, List, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from monai.networks.layers import GaussianFilter
from monai.transforms import RandFlipd, RandGaussianNoised, RandGaussianSmoothd, RandAdjustContrastd
from monai.transforms.spatial.array import RandAffine, Rand3DElastic, Resample
from monai.transforms.utils import create_grid

from rsip.src.typings import TensorDict
from rsip.src.utils.volumes import reduce_contrast_where_masked
from rsip.src.utils.volumes.context import context_patch_size_from_scale

from .keys import IMG, CONTEXT_IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP


SPATIAL_AUG_KEYS = [IMG, CONTEXT_IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP]
SPATIAL_AUG_MODES = ['bilinear', 'bilinear', 'nearest', 'nearest', 'bilinear', 'bilinear', 'bilinear', 'bilinear']
LOCAL_SPATIAL_AUG_KEYS = [IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP]
LOCAL_SPATIAL_AUG_MODES = ['bilinear', 'nearest', 'nearest', 'bilinear', 'bilinear', 'bilinear', 'bilinear']
CT_INTENSITY_AUG_KEYS = [IMG, CONTEXT_IMG]


def reduce_vessel_contrast(inp: TensorDict, **kwargs) -> None:
    # Operate only on the vessels (label 1 is the aaorta)
    inp[IMG] = reduce_contrast_where_masked(inp[IMG], (inp[TRUE_SEG_INDICES].to(torch.int16) > 1), **kwargs)


def subvoxel_translation(
    inp: TensorDict,
    context_patch_scale: Optional[Tuple[float, float, float]] = None,
) -> None:
    out = _apply_rand_affine_to_batch(
        inp,
        context_patch_scale=context_patch_scale,
        translate_range=[[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
    )
    inp.update(out)


def rand_3d_elastic(
    inp: TensorDict,
    sigma_range: Tuple[float, float] = (1.0, 2.0),
    magnitude_range: Tuple[float, float] = (1.0, 2.0),
    context_patch_scale: Optional[Tuple[float, float, float]] = None,
    **kwargs,
) -> None:
    kwargs.setdefault("sigma_range", sigma_range)
    kwargs.setdefault("magnitude_range", magnitude_range)
    out = _apply_rand_3d_elastic_to_batch(
        inp,
        context_patch_scale=context_patch_scale,
        **kwargs,
    )
    inp.update(out)


def rand_flip(
    inp: TensorDict,
    context_patch_scale: Optional[Tuple[float, float, float]] = None,
    **kwargs,
) -> None:
    transform = RandFlipd(
        SPATIAL_AUG_KEYS,
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def rand_gaussian_noise(inp: TensorDict, **kwargs) -> None:
    transform = RandGaussianNoised(
        CT_INTENSITY_AUG_KEYS,
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp, used_keys=[IMG])
    inp.update(out)


def rand_gaussian_smooth(inp: TensorDict, **kwargs) -> None:
    transform = RandGaussianSmoothd(
        CT_INTENSITY_AUG_KEYS,
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp, used_keys=[IMG])
    inp.update(out)


def rand_adjust_contrast(inp: TensorDict, **kwargs) -> None:
    transform = RandAdjustContrastd(
        CT_INTENSITY_AUG_KEYS,
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp, used_keys=[IMG])
    inp.update(out)


def simulate_low_resolution(
    inp: TensorDict,
    scale_range: Tuple[float, float] = (0.5, 0.8),
    spatial_axes: Tuple[int, ...] = (0, 1, 2),
) -> None:
    for key in CT_INTENSITY_AUG_KEYS:
        if key not in inp:
            continue
        inp[key] = _simulate_low_resolution_tensor(
            inp[key],
            scale_range=scale_range,
            spatial_axes=spatial_axes,
            key=key,
        )


def _simulate_low_resolution_tensor(
    img: torch.Tensor,
    *,
    scale_range: Tuple[float, float],
    spatial_axes: Tuple[int, ...],
    key: str,
) -> torch.Tensor:
    if img.ndim != 5:
        raise ValueError(f'Expected {key} to be a 5D tensor: [B, C, D, H, W].')

    batch_size = img.shape[0]
    out = []
    for i in range(batch_size):
        scale = float(torch.empty(1, device=img.device).uniform_(scale_range[0], scale_range[1]).item())
        spatial = img.shape[-3:]
        down_spatial = list(spatial)
        for axis in spatial_axes:
            down_spatial[axis] = max(1, int(spatial[axis] * scale))
        down_spatial = tuple(down_spatial)
        down = F.interpolate(img[i:i+1], size=down_spatial, mode='trilinear', align_corners=False)
        up = F.interpolate(down, size=spatial, mode='trilinear', align_corners=False)
        out.append(up)

    return torch.cat(out, dim=0)


def _apply_rand_affine_to_batch(
    batch: TensorDict,
    *,
    context_patch_scale: Optional[Tuple[float, float, float]],
    rotate_range=None,
    shear_range=None,
    translate_range=None,
    scale_range=None,
    spatial_size=None,
    padding_mode: str = 'reflection',
    cache_grid: bool = False,
    device: Optional[torch.device] = None,
) -> TensorDict:
    def build_grid(spatial_shape: Tuple[int, int, int], sample_device: torch.device):
        transform_device = sample_device if device is None else device
        transform = RandAffine(
            prob=1.0,
            rotate_range=rotate_range,
            shear_range=shear_range,
            translate_range=translate_range,
            scale_range=scale_range,
            spatial_size=spatial_size,
            cache_grid=cache_grid,
            device=transform_device,
        )
        sp_size = _resolve_spatial_size(transform.spatial_size, spatial_shape)
        transform.randomize()
        grid = transform.get_identity_grid(sp_size, lazy=False)
        if transform._do_transform:
            grid = transform.rand_affine_grid(
                sp_size, grid=grid, randomize=False, lazy=False)
        return grid, transform.resampler

    return _apply_random_grid_to_batch(
        batch,
        build_grid,
        context_patch_scale=context_patch_scale,
        padding_mode=padding_mode,
    )


def _apply_rand_3d_elastic_to_batch(
    batch: TensorDict,
    *,
    context_patch_scale: Optional[Tuple[float, float, float]],
    sigma_range: Tuple[float, float],
    magnitude_range: Tuple[float, float],
    spatial_size=None,
    rotate_range=None,
    shear_range=None,
    translate_range=None,
    scale_range=None,
    padding_mode: str = 'reflection',
    device: Optional[torch.device] = None,
) -> TensorDict:
    def build_grid(spatial_shape: Tuple[int, int, int], sample_device: torch.device):
        transform_device = sample_device if device is None else device
        transform = Rand3DElastic(
            sigma_range=sigma_range,
            magnitude_range=magnitude_range,
            prob=1.0,
            rotate_range=rotate_range,
            shear_range=shear_range,
            translate_range=translate_range,
            scale_range=scale_range,
            spatial_size=spatial_size,
            device=transform_device,
        )
        sp_size = _resolve_spatial_size(transform.spatial_size, spatial_shape)
        transform.randomize(sp_size)

        grid = create_grid(
            spatial_size=sp_size, device=transform_device, backend='torch')
        if transform._do_transform:
            gaussian = GaussianFilter(
                spatial_dims=3, sigma=transform.sigma, truncated=3.0).to(transform_device)
            offset = torch.as_tensor(
                transform.rand_offset, device=transform_device).unsqueeze(0)
            grid[:3] += gaussian(offset)[0] * transform.magnitude
            grid = transform.rand_affine_grid(grid=grid, randomize=False)
        return grid, transform.resampler

    return _apply_random_grid_to_batch(
        batch,
        build_grid,
        context_patch_scale=context_patch_scale,
        padding_mode=padding_mode,
    )


def _apply_random_grid_to_batch(
    batch: TensorDict,
    build_grid: Callable[[Tuple[int, int, int], torch.device], Tuple[torch.Tensor, Resample]],
    *,
    context_patch_scale: Optional[Tuple[float, float, float]],
    padding_mode: str,
) -> TensorDict:
    tensor_keys = [key for key, value in batch.items() if torch.is_tensor(value)]
    if not tensor_keys:
        raise ValueError("Expected at least one tensor in batch for augmentation.")

    batch_size = batch[tensor_keys[0]].shape[0]
    outputs: List[TensorDict] = []

    for sample in _unbatch_tensors(batch, tensor_keys, batch_size):
        reference_tensor = _first_present_tensor(sample, LOCAL_SPATIAL_AUG_KEYS)
        if reference_tensor is None:
            reference_tensor = _first_present_tensor(sample, [CONTEXT_IMG])
        if reference_tensor is None:
            raise ValueError("Expected at least one spatial tensor in batch for augmentation.")

        spatial_shape = tuple(int(size) for size in reference_tensor.shape[1:])
        grid, resampler = build_grid(spatial_shape, reference_tensor.device)
        out = dict(sample)

        for key, mode in zip(LOCAL_SPATIAL_AUG_KEYS, LOCAL_SPATIAL_AUG_MODES):
            if key in sample:
                out[key] = resampler(
                    sample[key], grid, mode=mode, padding_mode=padding_mode)

        if CONTEXT_IMG in sample:
            context_grid = grid
            if context_patch_scale is not None:
                context_grid = _context_grid_from_local_grid(
                    grid,
                    context_patch_scale,
                    resampler,
                    padding_mode=padding_mode,
                )
            out[CONTEXT_IMG] = resampler(
                sample[CONTEXT_IMG],
                context_grid,
                mode='bilinear',
                padding_mode=padding_mode,
            )

        outputs.append(out)

    return _stack_batched_outputs(batch, outputs, tensor_keys)


def _context_grid_from_local_grid(
    local_grid: torch.Tensor,
    context_patch_scale: Sequence[float],
    resampler: Resample,
    *,
    padding_mode: str,
) -> torch.Tensor:
    spatial_shape = tuple(int(size) for size in local_grid.shape[1:])
    effective_scale = _effective_context_scale(
        spatial_shape,
        context_patch_scale,
        device=local_grid.device,
        dtype=local_grid.dtype,
    )
    scale = effective_scale.reshape(3, 1, 1, 1)

    identity_grid = create_grid(
        spatial_size=spatial_shape, device=local_grid.device, backend='torch').to(local_grid)
    displacement = local_grid[:3] - identity_grid[:3]

    context_query_grid = identity_grid.clone()
    context_query_grid[:3] = identity_grid[:3] * scale
    context_displacement = resampler(
        displacement,
        context_query_grid,
        mode='bilinear',
        padding_mode=padding_mode,
    )

    context_grid = identity_grid.clone()
    context_grid[:3] = identity_grid[:3] + context_displacement / scale
    return context_grid


def _effective_context_scale(
    patch_size: Sequence[int],
    context_patch_scale: Sequence[float],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    context_size = context_patch_size_from_scale(patch_size, context_patch_scale)
    scale = [context / patch for context, patch in zip(context_size, patch_size)]
    return torch.as_tensor(scale, device=device, dtype=dtype)


def _resolve_spatial_size(spatial_size, spatial_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if spatial_size is None:
        return tuple(int(size) for size in spatial_shape)
    if isinstance(spatial_size, int):
        spatial_size = (spatial_size,) * 3
    if len(spatial_size) != 3:
        raise ValueError('spatial_size must contain exactly three values.')
    return tuple(
        int(original_size) if int(size) <= 0 else int(size)
        for size, original_size in zip(spatial_size, spatial_shape)
    )


def _first_present_tensor(sample: TensorDict, keys: Sequence[str]) -> Optional[torch.Tensor]:
    for key in keys:
        value = sample.get(key)
        if torch.is_tensor(value):
            return value
    return None


def _unbatch_tensors(batch: TensorDict, tensor_keys: Sequence[str], batch_size: int) -> List[TensorDict]:
    unbatched: List[TensorDict] = [{} for _ in range(batch_size)]
    for key in tensor_keys:
        for i, unbatched_tensor in enumerate(torch.unbind(batch[key], dim=0)):
            unbatched[i][key] = unbatched_tensor
    return unbatched


def _stack_batched_outputs(batch: TensorDict, outputs: Sequence[TensorDict], tensor_keys: Sequence[str]) -> TensorDict:
    stacked: Dict[str, List[torch.Tensor]] = {key: [] for key in tensor_keys}
    for output in outputs:
        for key in tensor_keys:
            stacked[key].append(output[key])

    updated: TensorDict = dict(batch)
    for key, tensors in stacked.items():
        updated[key] = torch.stack(tensors, dim=0)
    return updated

def _apply_to_batch(
    transform: Callable[[TensorDict], TensorDict],
    batch: TensorDict,
    used_keys: Optional[Sequence[str]] = None,
) -> TensorDict:
    # Convert from dict of batched tensors to a list of dicts of unbatched tensors
    tensor_keys = [
        key for key, value in batch.items()
        if torch.is_tensor(value) and (used_keys is None or key in used_keys)
    ]
    if not tensor_keys:
        raise ValueError("Expected at least one tensor in batch for augmentation.")
    batch_size = batch[tensor_keys[0]].shape[0]
    unbatched = [{} for _ in range(batch_size)]

    for key in tensor_keys:
        batched_tensor = batch[key]
        for i, unbatched_tensor in enumerate(torch.unbind(batched_tensor, dim=0)):
            unbatched[i][key] = unbatched_tensor

    # Apply transform to each dict of unbatched tensors in the list
    outputs = [transform(inp) for inp in unbatched]

    # Convert back to dict of batched tensors
    stacked: Dict[str, List[torch.Tensor]] = {key: [] for key in tensor_keys}

    for output in outputs:
        for key, tensor in output.items():
            stacked[key].append(tensor)

    updated: TensorDict = dict(batch)
    for key, tensors in stacked.items():
        updated[key] = torch.stack(tensors, dim=0)

    return updated
