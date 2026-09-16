import torch

from rsip.src.data.augmentations import (
    SPATIAL_AUG_KEYS,
    SPATIAL_AUG_MODES,
    _apply_to_batch,
    rand_3d_elastic,
    rand_flip,
    simulate_low_resolution,
    subvoxel_translation,
)
from rsip.src.data.keys import AIRWAY_SIGNED_EDT_DISTANCE_MAP, CONTEXT_IMG, FINE_STRUCTURE_MASK, IMG, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, TRUE_SEG_INDICES, VESSEL_SIGNED_EDT_DISTANCE_MAP
from rsip.src.utils.volumes.context import context_patch_size_from_scale


def _make_spatial_batch(batch_size: int = 2):
    batch = {
        IMG: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        CONTEXT_IMG: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        TRUE_SEG_INDICES: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        FINE_STRUCTURE_MASK: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        PLEURA_EDGE_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        PLEURA_SIGNED_EDT_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        AIRWAY_SIGNED_EDT_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        VESSEL_SIGNED_EDT_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
    }
    coords = [(1, 2, 3), (3, 4, 5)]
    for sample_idx, coord in enumerate(coords[:batch_size]):
        batch[IMG][sample_idx, 0, coord[0], coord[1], coord[2]] = 10.0
        batch[CONTEXT_IMG][sample_idx, 0, coord[0], coord[1], coord[2]] = 20.0
        batch[TRUE_SEG_INDICES][sample_idx, 0, coord[0], coord[1], coord[2]] = 2.0
        batch[FINE_STRUCTURE_MASK][sample_idx, 0, coord[0], coord[1], coord[2]] = 1.0
        batch[PLEURA_EDGE_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 2.5
        batch[PLEURA_SIGNED_EDT_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 3.0
        batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 3.5
        batch[VESSEL_SIGNED_EDT_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 4.5
    return batch


def _active_spatial_coords(tensor: torch.Tensor):
    return [tuple(coord.tolist()) for coord in torch.nonzero(tensor[:, 0] > 0, as_tuple=False)]


def test_spatial_augmentation_keys_and_modes_stay_in_lockstep():
    assert SPATIAL_AUG_KEYS == [IMG, CONTEXT_IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP]
    assert SPATIAL_AUG_MODES == ["bilinear", "bilinear", "nearest", "nearest", "bilinear", "bilinear", "bilinear", "bilinear"]
    assert len(SPATIAL_AUG_KEYS) == len(SPATIAL_AUG_MODES)


def test_apply_to_batch_can_limit_the_tensors_given_to_the_transform():
    boxes = torch.zeros((2, 7), dtype=torch.float32)
    batch = {
        IMG: torch.zeros((1, 1, 5, 6, 7), dtype=torch.float32),
        'detection-boxes': boxes,
    }

    updated = _apply_to_batch(
        lambda sample: {IMG: sample[IMG] + 1},
        batch,
        used_keys=[IMG],
    )

    assert torch.equal(updated[IMG], torch.ones_like(batch[IMG]))
    assert updated['detection-boxes'] is boxes


def test_rand_flip_applies_the_same_spatial_transform_to_true_seg_and_fine_mask():
    batch = _make_spatial_batch()

    rand_flip(batch, spatial_axis=0)

    assert _active_spatial_coords(batch[IMG]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[CONTEXT_IMG]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[TRUE_SEG_INDICES]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[FINE_STRUCTURE_MASK]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[PLEURA_EDGE_DISTANCE_MAP]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[PLEURA_SIGNED_EDT_DISTANCE_MAP]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[VESSEL_SIGNED_EDT_DISTANCE_MAP]) == [(0, 3, 2, 3), (1, 1, 4, 5)]


def test_subvoxel_translation_keeps_true_seg_and_fine_mask_nearest_neighbor_aligned():
    torch.manual_seed(7)
    batch = _make_spatial_batch()

    subvoxel_translation(batch)

    assert torch.equal(batch[TRUE_SEG_INDICES] > 0, batch[FINE_STRUCTURE_MASK] > 0)
    assert set(batch[TRUE_SEG_INDICES].unique().tolist()) <= {0.0, 2.0}
    assert set(batch[FINE_STRUCTURE_MASK].unique().tolist()) <= {0.0, 1.0}
    assert torch.isfinite(batch[PLEURA_EDGE_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[PLEURA_SIGNED_EDT_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[VESSEL_SIGNED_EDT_DISTANCE_MAP]).all()
    assert batch[PLEURA_EDGE_DISTANCE_MAP].max().item() > 0.0
    assert batch[PLEURA_SIGNED_EDT_DISTANCE_MAP].max().item() > 0.0
    assert batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP].max().item() > 0.0
    assert batch[VESSEL_SIGNED_EDT_DISTANCE_MAP].max().item() > 0.0


def _weighted_spatial_center(tensor: torch.Tensor) -> torch.Tensor:
    values = tensor[0, 0].to(torch.float32)
    total = values.sum()
    if total <= 0:
        raise AssertionError('Expected a non-empty landmark tensor.')

    coords = torch.meshgrid(
        *[torch.arange(size, dtype=values.dtype, device=values.device)
          for size in values.shape],
        indexing='ij',
    )
    return torch.stack([(coord * values).sum() / total for coord in coords])


def _physical_landmark_offset(
    tensor: torch.Tensor,
    effective_scale=(1.0, 1.0, 1.0),
) -> torch.Tensor:
    spatial_shape = tensor.shape[-3:]
    center = torch.as_tensor(
        [(size - 1) / 2 for size in spatial_shape], dtype=torch.float32)
    scale = torch.as_tensor(effective_scale, dtype=torch.float32)
    return (_weighted_spatial_center(tensor) - center) * scale


def test_subvoxel_translation_keeps_scaled_context_landmark_physically_aligned():
    context_patch_scale = (2.0, 3.0, 2.0)
    spatial_shape = (11, 11, 11)
    local_center = torch.as_tensor([5, 5, 5])
    local_offset = torch.as_tensor([2, 3, -2])
    context_offset = torch.as_tensor([1, 1, -1])

    batch = {
        IMG: torch.zeros((1, 1, *spatial_shape), dtype=torch.float32),
        CONTEXT_IMG: torch.zeros((1, 1, *spatial_shape), dtype=torch.float32),
    }
    local_coord = tuple((local_center + local_offset).tolist())
    context_coord = tuple((local_center + context_offset).tolist())
    batch[IMG][(0, 0, *local_coord)] = 1.0
    batch[CONTEXT_IMG][(0, 0, *context_coord)] = 1.0

    subvoxel_translation(batch, context_patch_scale=context_patch_scale)

    context_size = context_patch_size_from_scale(
        spatial_shape, context_patch_scale)
    effective_context_scale = tuple(
        context / patch for context, patch in zip(context_size, spatial_shape))
    local_physical_offset = _physical_landmark_offset(batch[IMG])
    context_physical_offset = _physical_landmark_offset(
        batch[CONTEXT_IMG], effective_context_scale)

    assert torch.allclose(
        local_physical_offset,
        context_physical_offset,
        atol=0.08,
    )


def test_rand_3d_elastic_keeps_scaled_context_landmark_physically_aligned():
    context_patch_scale = (2.0, 3.0, 2.0)
    spatial_shape = (11, 11, 11)
    local_center = torch.as_tensor([5, 5, 5])
    local_offset = torch.as_tensor([2, 3, -2])
    context_offset = torch.as_tensor([1, 1, -1])

    batch = {
        IMG: torch.zeros((1, 1, *spatial_shape), dtype=torch.float32),
        CONTEXT_IMG: torch.zeros((1, 1, *spatial_shape), dtype=torch.float32),
    }
    local_coord = tuple((local_center + local_offset).tolist())
    context_coord = tuple((local_center + context_offset).tolist())
    batch[IMG][(0, 0, *local_coord)] = 1.0
    batch[CONTEXT_IMG][(0, 0, *context_coord)] = 1.0

    rand_3d_elastic(
        batch,
        sigma_range=(4.0, 4.0),
        magnitude_range=(0.25, 0.25),
        context_patch_scale=context_patch_scale,
    )

    context_size = context_patch_size_from_scale(
        spatial_shape, context_patch_scale)
    effective_context_scale = tuple(
        context / patch for context, patch in zip(context_size, spatial_shape))
    local_physical_offset = _physical_landmark_offset(batch[IMG])
    context_physical_offset = _physical_landmark_offset(
        batch[CONTEXT_IMG], effective_context_scale)

    assert torch.allclose(
        local_physical_offset,
        context_physical_offset,
        atol=0.05,
    )


def test_rand_3d_elastic_accepts_the_fine_mask_spatial_key():
    torch.manual_seed(7)
    batch = _make_spatial_batch()

    rand_3d_elastic(batch, sigma_range=(1.0, 1.0), magnitude_range=(0.0, 0.0))

    assert torch.equal(batch[TRUE_SEG_INDICES] > 0, batch[FINE_STRUCTURE_MASK] > 0)
    assert set(batch[TRUE_SEG_INDICES].unique().tolist()) <= {0.0, 2.0}
    assert set(batch[FINE_STRUCTURE_MASK].unique().tolist()) <= {0.0, 1.0}
    assert torch.isfinite(batch[PLEURA_EDGE_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[PLEURA_SIGNED_EDT_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[VESSEL_SIGNED_EDT_DISTANCE_MAP]).all()


def test_spatial_augmentations_allow_missing_fine_mask_for_configs_without_it():
    batch = _make_spatial_batch()
    batch.pop(FINE_STRUCTURE_MASK)
    batch.pop(PLEURA_EDGE_DISTANCE_MAP)
    batch.pop(PLEURA_SIGNED_EDT_DISTANCE_MAP)
    batch.pop(AIRWAY_SIGNED_EDT_DISTANCE_MAP)
    batch.pop(VESSEL_SIGNED_EDT_DISTANCE_MAP)

    rand_3d_elastic(batch, sigma_range=(1.0, 1.0), magnitude_range=(0.0, 0.0))

    assert FINE_STRUCTURE_MASK not in batch
    assert PLEURA_EDGE_DISTANCE_MAP not in batch
    assert PLEURA_SIGNED_EDT_DISTANCE_MAP not in batch
    assert AIRWAY_SIGNED_EDT_DISTANCE_MAP not in batch
    assert VESSEL_SIGNED_EDT_DISTANCE_MAP not in batch
    assert batch[IMG].shape == (2, 1, 5, 6, 7)
    assert batch[CONTEXT_IMG].shape == (2, 1, 5, 6, 7)
    assert batch[TRUE_SEG_INDICES].shape == (2, 1, 5, 6, 7)


def test_simulate_low_resolution_updates_context_image_when_present():
    batch = _make_spatial_batch(batch_size=1)
    original_context = batch[CONTEXT_IMG].clone()

    simulate_low_resolution(batch, scale_range=(0.5, 0.5))

    assert batch[IMG].shape == (1, 1, 5, 6, 7)
    assert batch[CONTEXT_IMG].shape == (1, 1, 5, 6, 7)
    assert torch.isfinite(batch[CONTEXT_IMG]).all()
    assert not torch.equal(batch[CONTEXT_IMG], original_context)
