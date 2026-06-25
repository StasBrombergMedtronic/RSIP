import pytest
import torch
from monai.losses import TverskyLoss

from rsip.src.data.keys import AIRWAY_SIGNED_EDT_DISTANCE_MAP, PLEURA_EDGE_DISTANCE_MAP
from rsip.src.utils.pytorch.losses import (
    AirwaySignedEDTSmoothL1Loss,
    EdgeWeightedFNLoss,
    FbetaPlusFocalLoss,
    FocalTverskyLoss,
    SensitivitySpecificityPlusFocalLoss,
    TverskyPlusFocalLoss,
    WeightedLossWrapper,
)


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


def _make_pleura_cube_target() -> torch.Tensor:
    y_true = torch.zeros(1, 2, 7, 7, 7)
    y_true[:, 0] = 1.0
    y_true[:, 1, 1:6, 1:6, 1:6] = 1.0
    y_true[:, 0, 1:6, 1:6, 1:6] = 0.0
    return y_true


def _make_pleura_edge_distance_batch() -> dict[str, torch.Tensor]:
    edge_dist = torch.zeros(1, 1, 7, 7, 7)
    edge_dist[:, :, 2:5, 2:5, 2:5] = 1.0
    edge_dist[:, :, 3, 3, 3] = 2.0
    return {PLEURA_EDGE_DISTANCE_MAP: edge_dist}


def test_edge_weighted_fn_loss_empty_target_returns_finite_zero():
    y_pred = torch.full((1, 2, 4, 4, 4), 0.5)
    y_true = torch.zeros_like(y_pred)
    batch = {PLEURA_EDGE_DISTANCE_MAP: torch.zeros(1, 1, 4, 4, 4)}

    loss = EdgeWeightedFNLoss(target_channels=[1])
    result = loss(y_pred, y_true, batch=batch)

    assert result.shape == (1, 2, 1, 1, 1)
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result) == 0


def test_edge_weighted_fn_loss_warns_when_target_channel_is_not_predicted():
    y_pred = torch.full((1, 1, 4, 4, 4), 0.5)
    y_true = torch.zeros_like(y_pred)
    batch = {PLEURA_EDGE_DISTANCE_MAP: torch.zeros(1, 1, 4, 4, 4)}

    loss = EdgeWeightedFNLoss(target_channels=[1])
    with pytest.warns(RuntimeWarning, match='outside prediction channels'):
        result = loss(y_pred, y_true, batch=batch)

    assert result.shape == (1, 1, 1, 1, 1)
    assert torch.count_nonzero(result) == 0


def test_edge_weighted_fn_loss_penalizes_boundary_fn_more_than_interior_fn():
    y_true = _make_pleura_cube_target()
    boundary_pred = torch.full_like(y_true, 0.99)
    interior_pred = boundary_pred.clone()

    boundary_pred[:, 1, 1, 3, 3] = 0.1
    interior_pred[:, 1, 3, 3, 3] = 0.1

    loss = EdgeWeightedFNLoss(target_channels=[1], sigma=1.0, edge_weight=5.0)
    batch = _make_pleura_edge_distance_batch()
    boundary_loss = loss(boundary_pred, y_true, batch=batch)[0, 1, 0, 0, 0]
    interior_loss = loss(interior_pred, y_true, batch=batch)[0, 1, 0, 0, 0]

    assert boundary_loss > interior_loss


def test_edge_weighted_fn_loss_is_compatible_with_weighted_loss_wrapper():
    y_true = _make_pleura_cube_target()
    y_pred = torch.full_like(y_true, 0.9)
    loss = EdgeWeightedFNLoss(target_channels=[1])
    wrapper = WeightedLossWrapper([([0.0, 0.1], loss)])
    wrapper.set_batch(_make_pleura_edge_distance_batch())

    result = wrapper(y_pred, y_true)

    assert result.dim() == 0
    assert torch.isfinite(result)


def test_edge_weighted_fn_loss_softmax_accepts_logits():
    y_true = _make_pleura_cube_target()
    logits = torch.zeros_like(y_true)

    loss = EdgeWeightedFNLoss(target_channels=[1], softmax=True)
    result = loss(logits, y_true, batch=_make_pleura_edge_distance_batch())

    assert result.shape == (1, 2, 1, 1, 1)
    assert torch.isfinite(result).all()
    assert result[0, 1, 0, 0, 0] > 0


def test_edge_weighted_fn_loss_requires_precomputed_distance_map():
    y_true = _make_pleura_cube_target()
    y_pred = torch.full_like(y_true, 0.9)
    loss = EdgeWeightedFNLoss(target_channels=[1])

    try:
        loss(y_pred, y_true)
    except ValueError as exc:
        assert PLEURA_EDGE_DISTANCE_MAP in str(exc)
    else:
        raise AssertionError('Expected missing distance map to raise ValueError.')



def _make_airway_signed_edt_batch() -> dict[str, torch.Tensor]:
    signed_edt = torch.full((1, 1, 5, 5, 5), -2.0)
    signed_edt[:, :, 2, 2, 2] = 1.0
    return {AIRWAY_SIGNED_EDT_DISTANCE_MAP: signed_edt}


def test_airway_signed_edt_smooth_l1_loss_requires_precomputed_distance_map():
    y_pred = torch.zeros(1, 1, 5, 5, 5)
    y_true = torch.zeros_like(y_pred)
    loss = AirwaySignedEDTSmoothL1Loss(target_channels=[0])

    with pytest.raises(ValueError, match=AIRWAY_SIGNED_EDT_DISTANCE_MAP):
        loss(y_pred, y_true)


def test_airway_signed_edt_smooth_l1_loss_regresses_signed_map_with_weights():
    y_pred = torch.zeros(1, 1, 5, 5, 5)
    y_true = torch.zeros_like(y_pred)
    loss = AirwaySignedEDTSmoothL1Loss(target_channels=[0], distance_weight=2.0, sigma=1.0)

    result = loss(y_pred, y_true, batch=_make_airway_signed_edt_batch())

    assert result.shape == (1, 1, 1, 1, 1)
    assert torch.isfinite(result).all()
    assert result[0, 0, 0, 0, 0] > 0


class _ChannelCheckingLoss(torch.nn.Module):
    def __init__(self, expected_channels: int):
        super().__init__()
        self.expected_channels = expected_channels

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        assert y_pred.shape[1] == self.expected_channels
        assert y_true.shape[1] == self.expected_channels
        return torch.ones_like(y_pred)


def test_weighted_loss_wrapper_hides_auxiliary_channels_from_segmentation_losses():
    y_pred = torch.zeros(1, 4, 3, 3, 3)
    y_true = torch.zeros(1, 2, 3, 3, 3)
    loss = _ChannelCheckingLoss(expected_channels=2)
    wrapper = WeightedLossWrapper(
        [([1.0, 1.0, 0.0, 0.0], loss)],
        segmentation_channel_count=2,
    )

    result = wrapper(y_pred, y_true)

    assert result.dim() == 0
    assert torch.isfinite(result)


def test_weighted_loss_wrapper_keeps_auxiliary_channels_for_signed_edt_loss():
    y_pred = torch.zeros(1, 3, 5, 5, 5)
    y_true = torch.zeros(1, 2, 5, 5, 5)
    loss = AirwaySignedEDTSmoothL1Loss(target_channels=[2])
    wrapper = WeightedLossWrapper(
        [([0.0, 0.0, 1.0], loss)],
        segmentation_channel_count=2,
    )
    wrapper.set_batch(_make_airway_signed_edt_batch())

    result = wrapper(y_pred, y_true)

    assert result.dim() == 0
    assert torch.isfinite(result)
    assert result > 0


def _soft_dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = tuple(range(2, logits.dim()))
    tp = (probs * target).sum(dim=dims)
    fp = (probs * (1.0 - target)).sum(dim=dims)
    fn = ((1.0 - probs) * target).sum(dim=dims)
    return 1.0 - (2.0 * tp) / (2.0 * tp + fp + fn + eps)


@pytest.mark.parametrize(
    'loss',
    [
        FbetaPlusFocalLoss(beta=1.5),
        TverskyPlusFocalLoss(fp_weight=0.3, fn_weight=0.7),
        SensitivitySpecificityPlusFocalLoss(fp_weight=0.25, fn_weight=0.75),
    ],
)
def test_asymmetric_binary_losses_are_finite_and_backpropagate_for_3d(loss):
    logits = torch.randn(2, 1, 4, 5, 6, requires_grad=True)
    target = (torch.rand(2, 1, 4, 5, 6) > 0.85).to(logits.dtype)

    result = loss(logits, target)
    result.backward()

    assert result.dim() == 0
    assert torch.isfinite(result)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    'loss',
    [
        FbetaPlusFocalLoss(beta=2.0, empty_target_fp_penalty_weight=0.1),
        TverskyPlusFocalLoss(fp_weight=0.25, fn_weight=0.75, empty_target_fp_penalty_weight=0.1),
        SensitivitySpecificityPlusFocalLoss(fp_weight=0.25, fn_weight=0.75, empty_target_fp_penalty_weight=0.1),
    ],
)
def test_asymmetric_binary_losses_empty_target_is_finite(loss):
    logits = torch.randn(2, 1, 4, 5, 6, requires_grad=True)
    target = torch.zeros_like(logits)

    result = loss(logits, target)
    result.backward()

    assert torch.isfinite(result)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_asymmetric_binary_losses_accept_2d_spatial_tensors():
    logits = torch.randn(2, 1, 5, 6, requires_grad=True)
    target = (torch.rand(2, 1, 5, 6) > 0.75).to(logits.dtype)
    loss = FbetaPlusFocalLoss(beta=2.0)

    result = loss(logits, target)
    result.backward()

    assert torch.isfinite(result)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_fbeta_beta_one_matches_soft_dice_loss():
    logits = torch.tensor([[[[0.5, -1.0, 2.0], [1.0, -0.25, 0.0]]]])
    target = torch.tensor([[[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]])
    loss = FbetaPlusFocalLoss(beta=1.0, base_weight=1.0, focal_weight=0.0, reduction='none')

    result = loss(logits, target)
    expected = _soft_dice_loss_from_logits(logits, target)

    assert torch.allclose(result, expected, atol=1e-6)


def test_tversky_half_weights_matches_soft_dice_loss():
    logits = torch.tensor([[[[0.5, -1.0, 2.0], [1.0, -0.25, 0.0]]]])
    target = torch.tensor([[[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]])
    loss = TverskyPlusFocalLoss(
        fp_weight=0.5,
        fn_weight=0.5,
        base_weight=1.0,
        focal_weight=0.0,
        reduction='none',
    )

    result = loss(logits, target)
    expected = _soft_dice_loss_from_logits(logits, target)

    assert torch.allclose(result, expected, atol=1e-6)


def test_asymmetric_binary_loss_is_compatible_with_weighted_loss_wrapper():
    logits = torch.randn(2, 1, 4, 5, 6, requires_grad=True)
    target = (torch.rand(2, 1, 4, 5, 6) > 0.85).to(logits.dtype)
    loss = FbetaPlusFocalLoss(beta=1.5, reduction='none')
    wrapper = WeightedLossWrapper([([1.0], loss)], binary_mode=True)

    result = wrapper(logits, target)
    result.backward()

    assert result.dim() == 0
    assert torch.isfinite(result)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
