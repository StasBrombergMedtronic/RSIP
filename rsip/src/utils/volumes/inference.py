from typing import Callable, Tuple, Sequence, Any

import torch
from monai.utils import ensure_tuple_size
from monai.inferers import PatchInferer, SlidingWindowSplitter, AvgMerger

from rsip.src.typings import TensorDict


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


def infer_patchwise(
    keys: Sequence[str],
    model: Callable[[TensorDict], torch.Tensor],
    inp: TensorDict,
    patch_size: Tuple[int, int, int],
) -> torch.Tensor:
    """Run patch inference using the only supported sliding-window strategy."""

    splitter = SlidingWindowSplitter(patch_size, overlap=0.5, pad_value=-1000)
    inferer = PatchInfererd(keys, splitter, AvgMerger, postprocessing=lambda patch: patch.to('cpu'), device='cpu')
    result = inferer(inp, model)

    return result
