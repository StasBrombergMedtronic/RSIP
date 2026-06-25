from typing import Callable, List, Dict, Tuple

import torch
import torch.nn.functional as F
from monai.transforms import RandAffined, Rand3DElasticd, RandFlipd, RandGaussianNoised, RandGaussianSmoothd, RandAdjustContrastd

from rsip.src.typings import TensorDict
from rsip.src.utils.volumes import reduce_contrast_where_masked

from .keys import IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP


SPATIAL_AUG_KEYS = [IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP]
SPATIAL_AUG_MODES = ['bilinear', 'nearest', 'nearest', 'bilinear', 'bilinear', 'bilinear']


def reduce_vessel_contrast(inp: TensorDict, **kwargs) -> None:
    # Operate only on the vessels (label 1 is the aaorta)
    inp[IMG] = reduce_contrast_where_masked(inp[IMG], (inp[TRUE_SEG_INDICES].to(torch.int16) > 1), **kwargs)


def subvoxel_translation(inp: TensorDict) -> None:
    transform = RandAffined(SPATIAL_AUG_KEYS, prob=1.0, allow_missing_keys=True, mode=SPATIAL_AUG_MODES, translate_range=[[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def rand_3d_elastic(
    inp: TensorDict,
    sigma_range: Tuple[float, float] = (1.0, 2.0),
    magnitude_range: Tuple[float, float] = (1.0, 2.0),
    **kwargs,
) -> None:
    kwargs.setdefault("sigma_range", sigma_range)
    kwargs.setdefault("magnitude_range", magnitude_range)
    transform = Rand3DElasticd(
        SPATIAL_AUG_KEYS,
        prob=1.0,
        allow_missing_keys=True,
        mode=SPATIAL_AUG_MODES,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def rand_flip(inp: TensorDict, **kwargs) -> None:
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
        [IMG],
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def rand_gaussian_smooth(inp: TensorDict, **kwargs) -> None:
    transform = RandGaussianSmoothd(
        [IMG],
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def rand_adjust_contrast(inp: TensorDict, **kwargs) -> None:
    transform = RandAdjustContrastd(
        [IMG],
        prob=1.0,
        allow_missing_keys=True,
        **kwargs,
    )
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def simulate_low_resolution(
    inp: TensorDict,
    scale_range: Tuple[float, float] = (0.5, 0.8),
    spatial_axes: Tuple[int, ...] = (0, 1, 2),
) -> None:
    img = inp[IMG]
    if img.ndim != 5:
        raise ValueError('Expected IMG to be a 5D tensor: [B, C, D, H, W].')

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

    inp[IMG] = torch.cat(out, dim=0)


def _apply_to_batch(transform: Callable[[TensorDict], TensorDict], batch: TensorDict) -> TensorDict:
    # Convert from dict of batched tensors to a list of dicts of unbatched tensors
    tensor_keys = [key for key, value in batch.items() if torch.is_tensor(value)]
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
