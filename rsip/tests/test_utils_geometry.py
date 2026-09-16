import pytest
import torch

pytest.importorskip("cupy")

from rsip.src.utils.geometry import (
    iter_patch_centers_covering_segmentation,
    sample_points_in_lower_anatomical_region,
    sample_points_on_segmentation,
    world_to_image_coordinates,
    world_to_image_size,
)


def test_world_to_image_coordinates_rounds_and_preserves_shape():
    coords = torch.tensor([1.2, 2.7, 3.4])
    inv_affine = torch.eye(4)

    result = world_to_image_coordinates(coords, inv_affine)

    assert torch.equal(result, torch.tensor([1, 3, 3], dtype=torch.int32))


def test_world_to_image_coordinates_supports_batched_inputs():
    coords = torch.tensor([[0.49, 0.51, 1.51], [3.49, 4.51, 5.49]])
    inv_affine = torch.eye(4)

    result = world_to_image_coordinates(coords, inv_affine)

    expected = torch.tensor([[0, 1, 2], [3, 5, 5]], dtype=torch.int32)
    assert torch.equal(result, expected)


def test_world_to_image_size_ignores_translation_and_returns_absolute_size():
    size = torch.tensor([4.0, 6.0, 8.0])
    inv_affine = torch.tensor(
        [
            [2.0, 0.0, 0.0, 100.0],
            [0.0, -3.0, 0.0, -50.0],
            [0.0, 0.0, 4.0, 25.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    result = world_to_image_size(size, inv_affine)

    assert torch.equal(result, torch.tensor([8, 18, 32], dtype=torch.int32))


def test_sample_points_on_segmentation_returns_all_points_when_request_exceeds_count():
    seg = torch.zeros((1, 3, 3, 3), dtype=torch.int64)
    seg[0, 0, 0, 0] = 1
    seg[0, 1, 1, 1] = 1

    result = sample_points_on_segmentation(seg, num_points={0: 10}, random_displacement=0)

    assert sorted(result) == [(0, 0, 0), (1, 1, 1)]


def test_sample_points_on_segmentation_filters_small_components():
    seg = torch.zeros((1, 5, 5, 5), dtype=torch.int64)
    seg[0, 0, 0, 0] = 1
    seg[0, 2:4, 2:4, 2:4] = 1

    result = sample_points_on_segmentation(
        seg,
        num_points={0: 20},
        random_displacement=0,
        min_voxel_count=2,
    )

    assert (0, 0, 0) not in result
    assert len(result) == 8


def test_sample_points_on_segmentation_skips_empty_labels_and_subsamples(monkeypatch):
    seg = torch.zeros((1, 3, 3, 3), dtype=torch.int64)
    seg[0, 0, 0, 0] = 1
    seg[0, 1, 1, 1] = 1

    monkeypatch.setattr(torch, "randperm", lambda n: torch.tensor([1, 0]))

    result = sample_points_on_segmentation(
        seg,
        num_points={0: 1, 1: 2},
        random_displacement=(0, 0, 0),
    )

    assert result == [(1, 1, 1)]


@pytest.mark.parametrize(
    ('affine_scale', 'expected_range'),
    [(1, range(0, 2)), (-1, range(4, 6))],
)
def test_sample_points_in_lower_anatomical_region_respects_inferior_direction(
        affine_scale, expected_range):
    torch.manual_seed(0)
    affine = torch.eye(4)
    affine[2, 2] = affine_scale

    result = sample_points_in_lower_anatomical_region(
        image_shape=(4, 5, 6),
        num_points=10,
        lower_anatomical_fraction=1 / 3,
        affine=affine,
    )

    assert all(point[2] in expected_range for point in result)


def test_iter_patch_centers_covering_segmentation_yields_sparse_covering_points():
    seg = torch.zeros((1, 5, 5, 5), dtype=torch.int64)
    seg[0, 0, 0, 0] = 1
    seg[0, 0, 0, 1] = 1
    seg[0, 4, 4, 4] = 1

    result = list(iter_patch_centers_covering_segmentation(seg, patch_size=(2, 2, 2)))

    assert result == [(0, 0, 0), (4, 4, 4)]
