import pytest
import torch

from rsip.src.utils.pytorch.metrics import (
    REDUCTION_NONE,
    compute_dice,
    compute_masked_dice,
)


def test_compute_masked_dice_is_one_for_perfect_overlap():
    y_pred = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    y_true = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    mask = torch.ones_like(y_pred)

    result = compute_masked_dice(y_pred, y_true, mask)

    assert torch.isclose(result, torch.tensor(1.0))


def test_compute_masked_dice_is_near_zero_for_no_overlap():
    y_pred = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.float32)
    y_true = torch.tensor([[[0, 1], [0, 0]]], dtype=torch.float32)
    mask = torch.ones_like(y_pred)

    result = compute_masked_dice(y_pred, y_true, mask)

    assert result < 1e-4


def test_compute_masked_dice_ignores_values_outside_mask():
    y_pred = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.float32)
    y_true = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    mask = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.float32)

    result = compute_masked_dice(y_pred, y_true, mask)

    assert torch.isclose(result, torch.tensor(1.0))


def test_compute_dice_returns_one_for_identical_binary_inputs():
    y_pred = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)
    y_true = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)

    result = compute_dice(y_pred, y_true, num_classes=2)

    assert result == 1.0


def test_compute_dice_reduction_none_returns_tensor():
    y_pred = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)
    y_true = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)

    result = compute_dice(y_pred, y_true, num_classes=2, reduction=REDUCTION_NONE)

    assert isinstance(result, torch.Tensor)
    assert torch.allclose(result, torch.ones_like(result))


def test_compute_dice_rejects_unknown_reduction():
    y_pred = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)
    y_true = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)

    with pytest.raises(ValueError, match="Unknown reduction mode"):
        compute_dice(y_pred, y_true, num_classes=2, reduction="invalid")
