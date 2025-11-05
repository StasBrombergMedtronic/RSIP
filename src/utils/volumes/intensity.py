from typing import List, Tuple

import numpy as np
from skimage import measure
import scipy.ndimage as ndi
import torch


def remove_small_components(image, threshold):
    # Label the connected components
    labeled_image = measure.label(image)

    # Get the properties of the labeled components
    properties = measure.regionprops(labeled_image)

    # Create a new labeled image where small components are removed
    for region in properties:
        if region.area < threshold:
            # Set pixels of small components to 0
            labeled_image[labeled_image == region.label] = 0

    return labeled_image


def mask_to_box(mask: torch.Tensor) -> List[Tuple[int, int]]:
    mask = mask.squeeze(0)
    all_dims = list(range(mask.ndim))
    box = []

    for dim in all_dims:
        dims = all_dims.copy()
        dims.pop(dim)
        mask_1d = mask.any(dim=tuple(dims)).float()
        lb = mask_1d.argmax().item()  # For a binary array, argmax would return the index of the first non-zero value
        ub = mask.shape[dim] - torch.flip(mask_1d, dims=[0]).argmax().item() - 1  # Same operation on the reversed array would return the index of the last non-zero value
        box.append((lb, ub))

    return box


def keep_touching_components(volume: torch.Tensor, mask: torch.Tensor, min_size=10) -> torch.Tensor:
    volume = volume.bool().squeeze(0).numpy()
    mask = mask.bool().squeeze(0).numpy()

    # Label connected components in the volume
    labeled_volume, num_features = ndi.label(volume)

    # Get bounding boxes of connected components
    slices = ndi.find_objects(labeled_volume)

    # Initialize output array
    output = np.zeros_like(volume)

    # Iterate over connected components
    for i, sl in enumerate(slices, start=1):
        if sl is not None:
            # Extract sub-volume of the component
            component = (labeled_volume[sl] == i)
            mask_overlap = mask[sl] & component

            # If component touches the mask and is larger than min_size, retain it
            if np.any(mask_overlap) and np.sum(component) >= min_size:
                output[sl][component] = 1

    return torch.as_tensor(output).unsqueeze(0)
