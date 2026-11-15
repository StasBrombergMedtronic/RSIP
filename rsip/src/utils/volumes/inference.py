from typing import Callable, Tuple, Sequence, Any, Optional

import torch
from monai.utils import ensure_tuple_size
from monai.inferers import PatchInferer, SlidingWindowSplitter, AvgMerger, Splitter

from rsip.src.typings import TensorDict
from rsip.src.utils.volumes.context import crop_and_downsample_context_patch


class GaussianMerger(AvgMerger):
    def __init__(self, *args, sigma: float, **kwargs):
        super().__init__(*args, count_dtype=torch.float32, **kwargs)

        self._inv_cov = torch.eye(3, dtype=torch.float32) / (sigma ** 2)

    def aggregate(self, values: torch.Tensor, location: Sequence[int]) -> None:
        # Create Gaussian weights map (the same spatial shape as values)
        ranges = [torch.arange(- size // 2, size // 2).to(values) for size in values.shape[-3:]]
        coords = torch.meshgrid(*ranges, indexing='xy')
        coords = torch.stack(coords, dim=-1).unsqueeze(-1)
        gauss = torch.exp(- coords.swapaxes(-1, -2) @ self._inv_cov.to(coords) @ coords).squeeze(-1).squeeze(-1)
        gauss = gauss / gauss.max()

        # START: Copied from base class
        if self.is_finalized:
            raise ValueError("`GaussianMerger` is already finalized. Please instantiate a new object to aggregate.")
        patch_size = values.shape[2:]
        map_slice = tuple(slice(loc, loc + size) for loc, size in zip(location, patch_size))
        map_slice = ensure_tuple_size(map_slice, values.ndim, pad_val=slice(None), pad_from_start=True)
        # END

        self.values[map_slice] += gauss * values
        self.counts[map_slice] += gauss


class CenterCropSafeAvgMerger(AvgMerger):
    """Same as AvgMerger except for:
    
    1. Handles voxels where self.counts is zero because they have not been covered by any patches.
    2. Uses int16 for the counts by default to avoid possible overflow.
    3. Does the merged_shape to cropped_shape cropping using center-cropping instead of start-cropping.
    """
    def __init__(self, *args, count_dtype: torch.dtype = torch.int16, **kwargs):  # uint16 causes RuntimeError: "add_stub" not implemented for 'UInt16'
        super().__init__(*args, count_dtype=count_dtype, **kwargs)

    def finalize(self) -> torch.Tensor:
        # guard against multiple call to finalize
        if not self.is_finalized:
            # use in-place division to save space
            self.counts = torch.where(self.counts.bool(), self.counts, 1)
            self.values.div_(self.counts)
            # finalize the shape (center crop)
            pad_size = [int((m-c)/2) for m, c in zip(self.merged_shape[2:], self.cropped_shape[2:])]
            slices = 2 * [slice(None, None)] + [slice(pad, -pad) for pad in pad_size]
            self.values = self.values[tuple(slices)]
            # set finalize flag to protect performing in-place division again
            self.is_finalized = True

        return self.values


class PatchInfererd(PatchInferer):
    """Dictionary-based version of monai.inferers.PatchInferer
    """
    def __init__(self, keys: Sequence[str], *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._keys = keys

    def __call__(self, inputs: TensorDict, network: Callable[[TensorDict], torch.Tensor | Sequence[torch.Tensor] | dict[Any, torch.Tensor]], *args: Any, **kwargs: Any) -> Any:
        channels = []
        inputs_ = []

        for key in self._keys:
            input_ = inputs[key]
            channels.append(input_.size(1))
            inputs_.append(input_)

        inputs = torch.cat(inputs_, dim=1)

        def network_tensor_to_tensordict_adapter(patch, *args_, **kwargs_):
            patch = torch.split(patch, channels, dim=1)
            patch = dict(zip(self._keys, patch))

            return network(patch, *args_, **kwargs_)

        return super().__call__(inputs, network_tensor_to_tensordict_adapter, *args, **kwargs)


class ContextPatchSplitter(Splitter):
    def __init__(
        self,
        splitter: SlidingWindowSplitter,
        patch_size: Tuple[int, int, int],
        context_patch_scale: Tuple[float, float, float],
        context_source: torch.Tensor,
        location_offset: Tuple[int, int, int],
    ) -> None:
        super().__init__(patch_size, device=splitter.device)
        self._splitter = splitter
        self._patch_size = tuple(int(size) for size in patch_size)
        self._context_patch_scale = tuple(float(scale) for scale in context_patch_scale)
        self._context_source = context_source
        self._location_offset = tuple(int(offset) for offset in location_offset)

    def __call__(self, inputs: torch.Tensor):
        if self._context_source.shape[0] != inputs.shape[0]:
            raise ValueError(
                'context_source batch size must match inputs batch size, '
                f'got {self._context_source.shape[0]} and {inputs.shape[0]}.'
            )

        for patch, location in self._splitter(inputs):
            center = tuple(
                int(loc) + offset + size // 2
                for loc, offset, size in zip(location, self._location_offset, self._patch_size)
            )
            context_patch = crop_and_downsample_context_patch(
                self._context_source,
                center,
                self._patch_size,
                self._context_patch_scale,
                pad_value=-1000.0,
            ).to(device=patch.device, dtype=patch.dtype)
            yield torch.cat([patch, context_patch], dim=1), location

    def get_input_shape(self, inputs: Any) -> tuple:
        return self._splitter.get_input_shape(inputs)

    def get_padded_shape(self, inputs: Any) -> tuple:
        return self._splitter.get_padded_shape(inputs)


def infer_patchwise(
    keys: Sequence[str],
    model: Callable[[TensorDict], torch.Tensor],
    inp: TensorDict,
    patch_size: Tuple[int, int, int],
    *,
    context_patch_scale: Optional[Tuple[float, float, float]] = None,
    context_source: Optional[torch.Tensor] = None,
    context_location_offset: Tuple[int, int, int] = (0, 0, 0),
    context_key: Optional[str] = None,
    patch_device: Optional[str] = None,
) -> torch.Tensor:
    """Run sliding-window inference, optionally transferring only each patch.

    With CPU inputs and ``patch_device='cuda:0'``, the volume and merger remain
    on CPU while the network receives CUDA patches. Context uses the same grid.
    """

    channels = []
    inputs_ = []
    infer_keys = list(keys)

    for key in keys:
        input_ = inp[key]
        channels.append(input_.size(1))
        inputs_.append(input_)

    inputs = torch.cat(inputs_, dim=1)
    splitter: Any = SlidingWindowSplitter(patch_size, overlap=0.5, pad_value=-1000)

    if context_patch_scale is not None:
        if context_source is None:
            raise ValueError('context_source is required when context_patch_scale is provided.')
        if context_key is None:
            raise ValueError('context_key is required when context_patch_scale is provided.')
        if context_source.ndim == 4:
            context_source = context_source.unsqueeze(0)
        if context_source.ndim != 5:
            raise ValueError(f'context_source must be shaped (B, C, D, H, W), got {tuple(context_source.shape)}.')
        channels.append(context_source.size(1))
        infer_keys.append(context_key)
        splitter = ContextPatchSplitter(
            splitter,
            patch_size,
            context_patch_scale,
            context_source,
            context_location_offset,
        )

    def network_tensor_to_tensordict_adapter(patch, *args_, **kwargs_):
        if patch_device is not None:
            patch = patch.to(patch_device)
        patch = torch.split(patch, channels, dim=1)
        patch = dict(zip(infer_keys, patch))
        return model(patch, *args_, **kwargs_)

    inferer = PatchInferer(splitter, AvgMerger, postprocessing=lambda patch: patch.to('cpu'), device='cpu')
    result = inferer(inputs, network_tensor_to_tensordict_adapter)

    return result
