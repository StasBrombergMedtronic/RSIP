from typing import Sequence, List, Tuple

import torch
import torch.nn.functional as F


def reduce_contrast_where_masked(image: torch.Tensor, segmentation: torch.Tensor, resize_factor: int = 8, mask_density: float = 0.1, local_mean_kernel_size: int = 5, power_factor: float = 0.35) -> torch.Tensor:
    '''
    Vessel contrast reduction augmentation. This augmentation is used to make the vessel less visible in the image.
    params:
        image: torch.Tensor, image tensor
        seg: torch.Tensor, segmentation tensor
        resize_factor: int, blob size in the mask
        mask_density: float, the value below which the random mask is set to zero
        local_mean_kernel_size: int, kernel size for local mean calculation
        power_factor: float, smoothness of the transition from the local mean to the blood vessel values
    return:
        augmented: torch.Tensor, augmented image tensor
    '''
    # Create a random mask tensor
    image_spatial_shape = tuple(dim for dim in image.shape[-3:])
    mask_spatial_shape = tuple(dim//resize_factor for dim in image.shape[-3:])
    mask_shape = tuple(image.shape[:-3]) + mask_spatial_shape
    mask = torch.rand(*mask_shape, device=image.device)
    mask = mask*(mask>(1-mask_density)) #highest values are kept

    # Resize mask back to original size using interpolation. This transfomrs the points to blobs
    mask = F.interpolate(mask, size=image_spatial_shape, mode='trilinear', align_corners=False)

    # Mask should effect only on the regions of the segmentation
    mask = mask * segmentation.float()

    kernel = torch.ones((1, 1, local_mean_kernel_size, local_mean_kernel_size, local_mean_kernel_size), device=image.device) / (local_mean_kernel_size**3)
    local_mean_img = F.conv3d(image.float(), kernel, padding=2)
    local_mean_img = local_mean_img

    # amplify high mask values
    mask = mask**power_factor

    # Combine local mean with original scan
    augmented = local_mean_img * mask + image * (1 - mask)
    return augmented


def random_affine_perturbation(image: torch.Tensor, segmetation: torch.Tensor, affine: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    # Sample a random affine transformation
    theta = torch.zeros(3, 4)
    theta[:3, :3] = torch.eye(3)[:3, :3] + (torch.rand(3, 3) - 1) * 0.1
    theta[:, -1] = (torch.rand(3) - 0.5) * 0.2
    theta = theta.view(-1, 3, 4)

    # Add batch and channel dimensions as `F.grid_sample()` expects
    image = image.unsqueeze(0).unsqueeze(0)
    segmetation = segmetation.unsqueeze(0).unsqueeze(0)

    # Apply the random affine transformation. Finally, remove the dimensions added before
    grid = F.affine_grid(theta, image.size(), align_corners=True)
    image = F.grid_sample(image, grid, align_corners=True)
    image = image.squeeze(0).squeeze(0)
    segmetation = F.grid_sample(segmetation, grid, align_corners=True, mode='nearest')
    segmetation = segmetation.squeeze(0).squeeze(0).int()

    return image, segmetation
