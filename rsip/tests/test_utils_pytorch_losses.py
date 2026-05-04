import torch
from monai.losses import TverskyLoss

from rsip.src.utils.pytorch.losses import FocalTverskyLoss


def test_focal_tversky_loss_uses_monai_softmax_activation():
    logits = torch.tensor([[[[[3.0, -3.0]]], [[[-3.0, 3.0]]]]])
    y_true = torch.tensor([[[[[1.0, 0.0]]], [[[0.0, 1.0]]]]])

    loss = FocalTverskyLoss(include_background=True, softmax=True, focal_gamma=1.75, epsilon=1e-6)
    expected_base = TverskyLoss(include_background=True, reduction='none', softmax=True, alpha=0.3, beta=0.7)(logits, y_true)
    expected = torch.pow(expected_base.view(1, 2, 1, 1, 1) + 1e-6, 1.75)

    result = loss(logits, y_true)

    assert torch.allclose(result, expected, atol=1e-6)


def test_focal_tversky_loss_uses_monai_sigmoid_activation():
    logits = torch.tensor([[[[[3.0, -3.0, 0.0]]]]])
    y_true = torch.tensor([[[[[1.0, 0.0, 1.0]]]]])

    loss = FocalTverskyLoss(include_background=True, sigmoid=True, focal_gamma=1.75, epsilon=1e-6)
    expected_base = TverskyLoss(include_background=True, reduction='none', sigmoid=True, alpha=0.3, beta=0.7)(logits, y_true)
    expected = torch.pow(expected_base.view(1, 1, 1, 1, 1) + 1e-6, 1.75)

    result = loss(logits, y_true)

    assert torch.allclose(result, expected, atol=1e-6)