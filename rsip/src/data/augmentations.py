from typing import Callable, List, Dict

import torch
from monai.transforms import RandAffined

from rsip.src.typings import TensorDict
from rsip.src.utils.volumes import reduce_contrast_where_masked

from .keys import IMG, TRUE_SEG_INDICES, INPUT_SEG_INDICES


def reduce_vessel_contrast(inp: TensorDict, **kwargs) -> None:
    # Operate only on the vessels (label 1 is the aaorta)
    inp[IMG] = reduce_contrast_where_masked(inp[IMG], (inp[TRUE_SEG_INDICES].to(torch.int16) > 1), **kwargs)


def subvoxel_translation(inp: TensorDict) -> None:
    transform = RandAffined([IMG, TRUE_SEG_INDICES, INPUT_SEG_INDICES], prob=1.0, allow_missing_keys=True, mode=['bilinear', 'nearest', 'nearest'], translate_range=[[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    out = _apply_to_batch(transform, inp)
    inp.update(out)


def _apply_to_batch(transform: Callable[[TensorDict], TensorDict], batch: TensorDict) -> TensorDict:
    # Convert from dict of batched tensors to a list of dicts of unbatched tensors
    batch_size = next(iter(batch.values())).shape[0]
    unbatched = [{} for _ in range(batch_size)]

    for key, batched_tensor in batch.items():
        for i, unbatched_tensor in enumerate(torch.unbind(batched_tensor, dim=0)):
            unbatched[i][key] = unbatched_tensor

    # Apply transform to each dict of unbatched tensors in the list
    outputs = [transform(inp) for inp in unbatched]

    # Convert back to dict of batched tensors
    batch: Dict[str, List[torch.Tensor]] = {key: [] for key in batch}

    for output in outputs:
        for key, tensor in output.items():
            batch[key].append(tensor)

    for key, tensors in batch.items():
        batch[key] = torch.stack(tensors, dim=0)

    return batch
