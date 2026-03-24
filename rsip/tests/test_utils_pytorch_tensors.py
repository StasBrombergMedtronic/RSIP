import pytest
import torch

from rsip.src.utils.pytorch.tensors import binarize, get_non_empty_channels_mask


def test_get_non_empty_channels_mask_returns_present_classes_with_background():
    indices = torch.tensor(
        [[[[[0, 1], [2, 0]], [[1, 0], [0, 2]]]]],
        dtype=torch.int64,
    )

    result = get_non_empty_channels_mask(indices, num_classes=3, include_background=True)

    assert torch.equal(result, torch.tensor([[True, True, True]]))


def test_get_non_empty_channels_mask_excludes_background_when_requested():
    indices = torch.tensor(
        [[[[[0, 1], [1, 0]], [[1, 0], [0, 1]]]]],
        dtype=torch.int64,
    )

    result = get_non_empty_channels_mask(indices, num_classes=3, include_background=False)

    assert torch.equal(result, torch.tensor([[False, True, False]]))


def test_get_non_empty_channels_mask_supports_batched_inputs():
    indices = torch.tensor(
        [
            [[[[0, 1], [0, 0]], [[0, 0], [0, 0]]]],
            [[[[2, 2], [0, 0]], [[0, 0], [0, 0]]]],
        ],
        dtype=torch.int64,
    )

    result = get_non_empty_channels_mask(indices, num_classes=3, include_background=True)

    expected = torch.tensor(
        [
            [True, True, False],
            [True, False, True],
        ]
    )
    assert torch.equal(result, expected)


def test_get_non_empty_channels_mask_rejects_one_hot_like_input():
    indices = torch.zeros((1, 2, 2, 2, 2), dtype=torch.int64)

    with pytest.raises(ValueError, match="expects index tensors"):
        get_non_empty_channels_mask(indices, num_classes=3, include_background=True)


def test_binarize_uses_custom_threshold_and_output_values():
    tensor = torch.tensor([-1.0, 0.0, 0.5, 2.0])

    result = binarize(tensor, threshold=0.5, value_above=7, value_below=-3)

    assert torch.equal(result, torch.tensor([-3, -3, -3, 7]))
