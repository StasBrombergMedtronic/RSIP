from typing import Any, Mapping, Sequence, Tuple

import torch

from rsip.src.utils.pytorch.vesselness_torch import frangi_multiscale_gpu


def build_context_patch_channel(batch: Mapping[str, Any], tensor: torch.Tensor) -> torch.Tensor:
    """Return the prepared downsampled context CT patch as one input channel."""
    from rsip.src.data import CONTEXT_IMG
    from rsip.src.utils.volumes import normalize_ct_intensities

    if CONTEXT_IMG not in batch:
        raise ValueError('Configured context-patch additional input is missing context-image.')
    context = batch[CONTEXT_IMG].clone().to(torch.float32)
    if context.shape != tensor.shape:
        raise ValueError(
            'Context patch input must match the local CT patch shape, '
            f'got {tuple(context.shape)} and {tuple(tensor.shape)}.')
    context[:, 0, ...] = normalize_ct_intensities(context[:, 0, ...])
    return context


def build_ct_mip_channel(_batch: Mapping[str, Any], tensor: torch.Tensor,
                         mip_dimensions: Sequence[int] = (2,),
                         mip_kernel_size: int = 3) -> torch.Tensor:
    if tensor.ndim != 5:
        raise ValueError('ct_mip additional input requires tensors shaped (B, C, D, H, W).')
    if not mip_dimensions:
        raise ValueError('mip_dimensions must contain at least one entry.')
    if any(dim not in (0, 1, 2) for dim in mip_dimensions):
        raise ValueError('mip_dimensions entries must be in {0, 1, 2}.')
    if mip_kernel_size < 1:
        raise ValueError('mip_kernel_size must be >= 1.')
    if mip_kernel_size % 2 == 0:
        raise ValueError('mip_kernel_size must be an odd number to keep spatial dims unchanged.')

    ct_channel = tensor[:, 0:1, ...]
    mip_channels = []
    for dim in mip_dimensions:
        kernel = _mip_kernel_from_dimension(dim, mip_kernel_size)
        padding = tuple(k // 2 for k in kernel)
        mip = torch.nn.functional.max_pool3d(ct_channel, kernel_size=kernel, stride=1, padding=padding)
        mip_channels.append(mip)

    # A builder contributes exactly one input-sized tensor.  Combine requested
    # projections instead of changing the channel count.
    return torch.amax(torch.stack(mip_channels, dim=0), dim=0)


def _mip_kernel_from_dimension(dim: int, kernel_size: int) -> Tuple[int, int, int]:
    kernel = [1, 1, 1]
    kernel[dim] = kernel_size
    return tuple(kernel)


def build_frangi_channel(_batch: Mapping[str, Any], tensor: torch.Tensor,
                          frangi_sigmas: Sequence[float] = (1.0, 2.0),
                          frangi_invert_output: bool = False,
                          frangi_black_vesselness: bool = False) -> torch.Tensor:
    if tensor.ndim != 5:
        raise ValueError('frangi_vesselness additional input requires tensors shaped (B, C, D, H, W).')
    if not frangi_sigmas:
        raise ValueError('sigmas must contain at least one value.')
    if any(sigma <= 0 for sigma in frangi_sigmas):
        raise ValueError('sigma values must be > 0.')

    ct_channel = tensor[:, 0, ...]
    device = tensor.device
    frangi_maps = []
    with torch.no_grad():
        for sample in ct_channel:
            vesselness = frangi_multiscale_gpu(sample,
                                               sigmas=tuple(frangi_sigmas),
                                               device=device,
                                               black_vesselness=frangi_black_vesselness,
                                               invert_output=frangi_invert_output,
                                               verbose=False)
            frangi_maps.append(vesselness)

    return torch.stack(frangi_maps, dim=0).unsqueeze(1)


# Older Lightning checkpoints pickle these callables as the ``channel_count``
# attributes of their configured builders.  Keep the module-level names and
# attributes so those checkpoints remain loadable after the builder API gained
# the batch argument.
def _ct_mip_channel_count(*, mip_dimensions: Sequence[int] = (2,), **_: Any) -> int:
    return len(tuple(mip_dimensions))


def _frangi_channel_count(**_: Any) -> int:
    return 1


build_ct_mip_channel.channel_count = _ct_mip_channel_count  # type: ignore[attr-defined]
build_frangi_channel.channel_count = _frangi_channel_count  # type: ignore[attr-defined]
