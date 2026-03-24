import pytest
import torch

pytest.importorskip("cupy")

from rsip.src.utils.geometry import (
    iter_patch_centers_covering_segmentation,
    roi_centers,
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


def test_roi_centers_returns_expected_grid():
    result = roi_centers((4, 4, 4), (2, 2, 2), (8, 8, 8))

    assert result == [
        (6, 6, 6),
        (6, 6, 4),
        (6, 6, 2),
        (6, 4, 6),
        (6, 4, 4),
        (6, 4, 2),
        (6, 2, 6),
        (6, 2, 4),
        (6, 2, 2),
        (4, 6, 6),
        (4, 6, 4),
        (4, 6, 2),
        (4, 4, 6),
        (4, 4, 4),
        (4, 4, 2),
        (4, 2, 6),
        (4, 2, 4),
        (4, 2, 2),
        (2, 6, 6),
        (2, 6, 4),
        (2, 6, 2),
        (2, 4, 6),
        (2, 4, 4),
        (2, 4, 2),
        (2, 2, 6),
        (2, 2, 4),
        (2, 2, 2),
    ]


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


def test_iter_patch_centers_covering_segmentation_yields_sparse_covering_points():
    seg = torch.zeros((1, 5, 5, 5), dtype=torch.int64)
    seg[0, 0, 0, 0] = 1
    seg[0, 0, 0, 1] = 1
    seg[0, 4, 4, 4] = 1

    result = list(iter_patch_centers_covering_segmentation(seg, patch_size=(2, 2, 2)))

    assert result == [(0, 0, 0), (4, 4, 4)]


if __name__ == '__main__':
    test_roi_centers_returns_expected_grid()
