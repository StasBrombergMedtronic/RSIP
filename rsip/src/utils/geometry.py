from typing import Annotated, List, Tuple, Mapping, Iterable
from rsip.src.utils.volumes.mask_ops import remove_small_cc
import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree
import torch

def world_to_image_coordinates(coords: Annotated[torch.Tensor, (..., 'd')], inv_affine: Annotated[torch.Tensor, (..., 'd + 1', 'd + 1')]) -> Annotated[torch.Tensor, (..., 'd')]:
    inv_affine = inv_affine.to(torch.float32)

    if coords.ndim == 1:
        squeeze = True
        coords = torch.unsqueeze(coords, dim=-2)
    else:
        squeeze = False

    ones_shape = list(coords.size())
    ones_shape[-1] = 1
    ones = torch.ones(ones_shape, dtype=coords.dtype, device=coords.device)
    coords = torch.cat([coords, ones], dim=-1)
    coords = torch.swapaxes(coords, -1, -2)
    coords = inv_affine @ coords
    coords = torch.swapaxes(coords, -1, -2)
    coords = coords[..., : -1].round().to(torch.int32)

    if squeeze:
        coords = torch.squeeze(coords, dim=-2)

    return coords


def world_to_image_size(size: Annotated[torch.Tensor, (..., 'd')], inv_affine: Annotated[torch.Tensor, (..., 'd + 1', 'd + 1')]) -> Annotated[torch.Tensor, (..., 'd')]:
    inv_affine = inv_affine.clone()
    inv_affine[:-1, -1] = 0.0
    return torch.abs(world_to_image_coordinates(size, inv_affine))


def roi_centers(patch_size: tuple[int, int, int], overlap: tuple[int, int, int], img_shape: tuple[int, int, int], offset: tuple[int,int,int]=[0,0,0]) -> list[tuple[int, int, int]]:
    if offset[0]>0:
        print('adding offset')
    img_shape = np.asarray(img_shape)
    roi_size = np.asarray(patch_size) - overlap
    #x_centers = np.arange(roi_size[0] // 2, img_shape[0] - patch_size[0] // 2 + 1, roi_size[0]) + offset[0]
    #y_centers = np.arange(roi_size[1] // 2, img_shape[1] - patch_size[1] // 2 + 1, roi_size[1]) + offset[1]
    #z_centers = np.arange(roi_size[2] // 2, img_shape[2] - patch_size[2] // 2 + 1, roi_size[2]) + offset[2]

    x_centers = np.arange(img_shape[0] - patch_size[0] // 2, roi_size[0] // 2, -roi_size[0]) + offset[0]
    y_centers = np.arange(img_shape[1] - patch_size[1] // 2, roi_size[1] // 2, -roi_size[1]) + offset[1]
    z_centers = np.arange(img_shape[2] - patch_size[2] // 2, roi_size[2] // 2, -roi_size[2]) + offset[2]

    grid_x, grid_y, grid_z = np.meshgrid(x_centers, y_centers, z_centers, indexing='ij')
    roi_centers = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T
    return [tuple(center) for center in roi_centers]


def sample_points_on_segmentation(seg: torch.Tensor,
                                  num_points: Mapping[int, int],
                                  random_displacement:int|tuple=0,
                                  min_voxel_count:int=0) -> List[Tuple[int, int, int]]:
    seg = seg.squeeze(0)
    result = []

    for label, num_points_ in num_points.items():
        mask = seg == label + 1

        if min_voxel_count > 0:
            valid_mask=remove_small_cc(mask.detach().cpu().numpy(), min_voxel_count)
            mask = torch.from_numpy(valid_mask).to(mask.device, dtype=torch.bool)

        points = torch.nonzero(mask)

        if len(points) == 0:
            continue

        if len(points) > num_points_:
            indices = torch.randperm(len(points))[: num_points_]
            points = points[indices]

        if type(random_displacement)==int:
            random_displacement = (random_displacement, random_displacement, random_displacement)

        #create random vector with shape of points and values between -random_displacement to +random_displacement
        displacement = torch.stack([torch.randint(-d, d+1, size=(len(points),), device=points.device) for d in random_displacement], dim=1)
        points = points + displacement
        #clip points to be within seg shape
        points = torch.clamp(points, min=torch.Tensor([0,0,0]), max=torch.tensor(seg.shape, device=points.device)-1)

        result.extend(points.numpy().tolist())

    result = list(map(tuple, result))

    return result


def iter_patch_centers_covering_segmentation(seg: torch.Tensor, patch_size: Tuple[int, int, int]) -> Iterable[Tuple[int, int, int]]:
    points = torch.nonzero(seg.squeeze(0)).detach().cpu().numpy()
    radius = min(patch_size) // 2

    while points.size:
        tree = KDTree(points, balanced_tree=False)
        point = tuple(points[0])

        yield point

        neighbor_indices = tree.query_ball_point(point, radius)
        keep = np.ones(points.shape[0], dtype=bool)
        keep[neighbor_indices] = False
        keep[0] = False
        points = points[keep]
