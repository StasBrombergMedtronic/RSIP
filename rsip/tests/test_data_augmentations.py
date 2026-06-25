import torch

from rsip.src.data.augmentations import (
    SPATIAL_AUG_KEYS,
    SPATIAL_AUG_MODES,
    rand_3d_elastic,
    rand_flip,
    subvoxel_translation,
)
from rsip.src.data.keys import AIRWAY_SIGNED_EDT_DISTANCE_MAP, FINE_STRUCTURE_MASK, IMG, PLEURA_EDGE_DISTANCE_MAP, TRUE_SEG_INDICES, VESSEL_SIGNED_EDT_DISTANCE_MAP


def _make_spatial_batch(batch_size: int = 2):
    batch = {
        IMG: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        TRUE_SEG_INDICES: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        FINE_STRUCTURE_MASK: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        PLEURA_EDGE_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        AIRWAY_SIGNED_EDT_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
        VESSEL_SIGNED_EDT_DISTANCE_MAP: torch.zeros((batch_size, 1, 5, 6, 7), dtype=torch.float32),
    }
    coords = [(1, 2, 3), (3, 4, 5)]
    for sample_idx, coord in enumerate(coords[:batch_size]):
        batch[IMG][sample_idx, 0, coord[0], coord[1], coord[2]] = 10.0
        batch[TRUE_SEG_INDICES][sample_idx, 0, coord[0], coord[1], coord[2]] = 2.0
        batch[FINE_STRUCTURE_MASK][sample_idx, 0, coord[0], coord[1], coord[2]] = 1.0
        batch[PLEURA_EDGE_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 2.5
        batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 3.5
        batch[VESSEL_SIGNED_EDT_DISTANCE_MAP][sample_idx, 0, coord[0], coord[1], coord[2]] = 4.5
    return batch


def _active_spatial_coords(tensor: torch.Tensor):
    return [tuple(coord.tolist()) for coord in torch.nonzero(tensor[:, 0] > 0, as_tuple=False)]


def test_spatial_augmentation_keys_and_modes_stay_in_lockstep():
    assert SPATIAL_AUG_KEYS == [IMG, TRUE_SEG_INDICES, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP]
    assert SPATIAL_AUG_MODES == ["bilinear", "nearest", "nearest", "bilinear", "bilinear", "bilinear"]
    assert len(SPATIAL_AUG_KEYS) == len(SPATIAL_AUG_MODES)


def test_rand_flip_applies_the_same_spatial_transform_to_true_seg_and_fine_mask():
    batch = _make_spatial_batch()

    rand_flip(batch, spatial_axis=0)

    assert _active_spatial_coords(batch[IMG]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[TRUE_SEG_INDICES]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[FINE_STRUCTURE_MASK]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
    assert _active_spatial_coords(batch[PLEURA_EDGE_DISTANCE_MAP]) == [(0, 3, 2, 3), (1, 1, 4, 5)]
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
    assert torch.isfinite(batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[VESSEL_SIGNED_EDT_DISTANCE_MAP]).all()
    assert batch[PLEURA_EDGE_DISTANCE_MAP].max().item() > 0.0
    assert batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP].max().item() > 0.0
    assert batch[VESSEL_SIGNED_EDT_DISTANCE_MAP].max().item() > 0.0


def test_rand_3d_elastic_accepts_the_fine_mask_spatial_key():
    torch.manual_seed(7)
    batch = _make_spatial_batch()

    rand_3d_elastic(batch, sigma_range=(1.0, 1.0), magnitude_range=(0.0, 0.0))

    assert torch.equal(batch[TRUE_SEG_INDICES] > 0, batch[FINE_STRUCTURE_MASK] > 0)
    assert set(batch[TRUE_SEG_INDICES].unique().tolist()) <= {0.0, 2.0}
    assert set(batch[FINE_STRUCTURE_MASK].unique().tolist()) <= {0.0, 1.0}
    assert torch.isfinite(batch[PLEURA_EDGE_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[AIRWAY_SIGNED_EDT_DISTANCE_MAP]).all()
    assert torch.isfinite(batch[VESSEL_SIGNED_EDT_DISTANCE_MAP]).all()


def test_spatial_augmentations_allow_missing_fine_mask_for_configs_without_it():
    batch = _make_spatial_batch()
    batch.pop(FINE_STRUCTURE_MASK)
    batch.pop(PLEURA_EDGE_DISTANCE_MAP)
    batch.pop(AIRWAY_SIGNED_EDT_DISTANCE_MAP)
    batch.pop(VESSEL_SIGNED_EDT_DISTANCE_MAP)

    rand_3d_elastic(batch, sigma_range=(1.0, 1.0), magnitude_range=(0.0, 0.0))

    assert FINE_STRUCTURE_MASK not in batch
    assert PLEURA_EDGE_DISTANCE_MAP not in batch
    assert AIRWAY_SIGNED_EDT_DISTANCE_MAP not in batch
    assert VESSEL_SIGNED_EDT_DISTANCE_MAP not in batch
    assert batch[IMG].shape == (2, 1, 5, 6, 7)
    assert batch[TRUE_SEG_INDICES].shape == (2, 1, 5, 6, 7)
