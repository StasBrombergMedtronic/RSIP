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


def sample_points_in_lower_anatomical_region(image_shape: Tuple[int, int, int],
                                              num_points: int,
                                              lower_anatomical_fraction: float,
                                              affine: torch.Tensor) -> List[Tuple[int, int, int]]:
    """Sample uniformly from the inferior part of an image volume."""
    shape = torch.tensor(image_shape)
    inferior_axis = torch.abs(affine[2, :3]).argmax().item()
    inferior_size = max(1, round(shape[inferior_axis].item() * lower_anatomical_fraction))
    points = torch.stack([torch.randint(size.item(), (num_points,)) for size in shape], dim=1)
    lower_start = 0 if affine[2, inferior_axis] >= 0 else shape[inferior_axis] - inferior_size
    points[:, inferior_axis] = lower_start + torch.randint(inferior_size, (num_points,))
    return list(map(tuple, points.tolist()))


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
