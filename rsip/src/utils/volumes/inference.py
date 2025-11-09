from typing import Callable, Tuple, Sequence, Any, Iterable

import numpy as np
import torch
from monai.transforms.utility.array import convert_to_tensor
from monai.utils import ensure_tuple_size
from monai.inferers import PatchInferer, SlidingWindowSplitter, AvgMerger, Splitter

from rsip.src.typings import TensorDict
from rsip.src.utils.geometry import iter_patch_centers_covering_segmentation


class MaskCoverSplitter(Splitter):
    def __init__(self, mask: torch.Tensor, patch_size: Sequence[int] | int, device: torch.device | str | None = None, pad_mode: str | None = 'constant', pad_value: float | int = 0) -> None:
        self.patch_size = tuple(patch_size)
        self.device = device
        self._orig_mask = mask.clone().squeeze(0).squeeze(0)
        self.pad_mode = pad_mode
        self.pad_value = pad_value

    def get_input_shape(self, inputs: torch.Tensor) -> tuple:
        input_shape = tuple(inputs.shape[2:])

        if input_shape != tuple(self._orig_mask.shape):
            raise ValueError(f'{input_shape = } must equal the mask_shape = {tuple(self._orig_mask.shape)}')

        return input_shape

    def get_padded_shape(self, inputs: torch.Tensor) -> tuple:
        return tuple(i_dim + 2*(p_dim//2 + 1) for i_dim, p_dim in zip(self.get_input_shape(inputs), self.patch_size))

    def __call__(self, inputs: torch.Tensor) -> Iterable[tuple[torch.Tensor, Sequence[int]]]:
        # Pad the inputs and mask by half a patch size on each side
        pad_size = []

        for size in self.patch_size:
            half_size = size // 2 + 1
            pad_size.extend([half_size, half_size])

        inputs = torch.nn.functional.pad(inputs, pad_size[::-1], mode=self.pad_mode, value=self.pad_value)
        mask = torch.nn.functional.pad(self._orig_mask, pad_size[::-1], mode='constant', value=0)

        # Splitting
        for center in iter_patch_centers_covering_segmentation(mask.unsqueeze(0), self.patch_size):
            corner = np.asarray(center) - np.asarray(self.patch_size) // 2
            corner = corner.tolist()
            slices = (slice(None),) * 2 + tuple(slice(loc, loc + ps) for loc, ps in zip(corner, self.patch_size))
            patch = inputs[slices]
            patch = convert_to_tensor(patch, device=self.device)
            # correct the location with respect to original inputs (remove starting pads)
            # corner = tuple(loc - p for loc, p in zip(corner, pad_size[1::2]))

            yield patch, corner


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


def infer_patchwise(keys: Sequence[str], model: Callable[[TensorDict], torch.Tensor], inp: TensorDict, patch_size: Tuple[int, int, int], use_sliding_window: bool, mask_key: str) -> torch.Tensor:
    if use_sliding_window:
        splitter = SlidingWindowSplitter(patch_size, overlap=0.5, pad_value=-1000)
        Merger = AvgMerger
    else:
        splitter = MaskCoverSplitter(inp[mask_key], patch_size, pad_value=-1000)
        Merger = CenterCropSafeAvgMerger

    inferer = PatchInfererd(keys, splitter, Merger, postprocessing=lambda patch: patch.to('cpu'), device='cpu')
    result = inferer(inp, model)

    return result
