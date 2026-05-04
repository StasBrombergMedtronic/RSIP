import numpy as np
import pytest
import torch

from rsip.src.models.metrics import LesionDetectionMetric
from rsip.src.models.metrics.lesion_detection_metric import LESION_CLASS_LABEL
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


def test_lesion_detection_metric_uses_shared_eligibility_filter():
    gt = np.zeros((24, 24, 24), dtype=np.uint8)
    gt[2:6, 2:6, 2:6] = 1
    gt[10:18, 10:11, 10:11] = 1

    pred = np.zeros_like(gt)
    pred[2:6, 2:6, 2:6] = LESION_CLASS_LABEL
    pred[10:18, 10:11, 10:11] = LESION_CLASS_LABEL

    result = LesionDetectionMetric().evaluate(pred, gt, spacing=(1.0, 1.0, 1.0))

    assert result.gt_lesions_total == 2
    assert result.gt_lesions_evaluated == 1
    assert result.pred_lesions_total == 2
    assert result.pred_lesions_evaluated == 1
    assert result.tp == 1
    assert result.fn == 0
    assert result.fp == 0
