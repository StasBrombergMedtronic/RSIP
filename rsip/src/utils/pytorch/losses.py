from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Iterable, Tuple, Optional, Dict, Any, List, Literal, Sequence, Union
import warnings

import torch
from monai.losses import TverskyLoss as MonaiTverskyLoss
from monai.losses import DiceCELoss


class ConfigurableDiceCELoss(DiceCELoss):
    """``DiceCELoss`` variant that accepts JSON-compatible class weights.

    MONAI requires ``weight`` to be a tensor, whereas experiment configs are
    JSON and therefore provide a list.  Applying the vector inside DiceCE is
    important because its default mean reduction yields a scalar, too late for
    :class:`WeightedLossWrapper` to apply per-class weights.
    """

    def __init__(self, *, weight: Sequence[float] | torch.Tensor | None = None,
                 **kwargs: Any):
        if weight is not None and not isinstance(weight, torch.Tensor):
            weight = torch.as_tensor(weight, dtype=torch.float32)
        super().__init__(weight=weight, **kwargs)


class BatchAwareLoss(torch.nn.Module, ABC):
    """Losses that require extra batch context should implement this base class."""

    @abstractmethod
    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, batch: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        raise NotImplementedError


class AuxiliaryOutputLoss(BatchAwareLoss):
    """Marker for losses that need access to all network output channels."""


class WeightedLossWrapper(torch.nn.Module):
    def __init__(self,
                 weights_and_losses: Iterable[Tuple[Union[float, Iterable[float], torch.Tensor], torch.nn.Module]],
                 ignore_empty_channels: bool = False,
                 binary_mode: bool = False,
                 segmentation_channel_count: Optional[int] = None):
        super().__init__()

        self._losses = torch.nn.ModuleList()
        weights: List[torch.Tensor] = []

        for weight, loss in weights_and_losses:
            # ``DynamicObject`` values in ``TrainConfig`` retain their
            # serialization metadata as ``(module_name, module, kwargs)``.
            # Most construction paths pass the middle item explicitly, but
            # Lightning checkpoint loading can hand the raw config entries to
            # a model constructor.  Accept that representation here as well.
            if (isinstance(loss, tuple) and len(loss) == 3
                    and isinstance(loss[0], str) and isinstance(loss[1], torch.nn.Module)
                    and isinstance(loss[2], dict)):
                loss = loss[1]
            if not isinstance(loss, torch.nn.Module):
                raise TypeError(
                    'Each loss must be a torch.nn.Module, or a DynamicObject '
                    '(module_name, module, kwargs) tuple; '
                    f'got {type(loss).__name__}.')
            weight_tensor = torch.as_tensor(weight, dtype=torch.float32).reshape(-1)
            if weight_tensor.numel() == 0:
                raise ValueError('Loss class weight vectors must not be empty.')
            weights.append(weight_tensor)
            self._losses.append(loss)

        self._weights = weights
        # self._weights.div_(self._weights.sum())
        self._loss_scales: Optional[torch.Tensor] = None

        self.ignore_empty_channels = ignore_empty_channels
        self._binary_mode = binary_mode
        if segmentation_channel_count is not None and segmentation_channel_count <= 0:
            raise ValueError(
                f'segmentation_channel_count must be positive, got {segmentation_channel_count}')
        self._segmentation_channel_count = segmentation_channel_count
        self._sample_label_weights: Optional[torch.Tensor] = None
        self._batch: Optional[Dict[str, Any]] = None

    def set_batch(self, batch: Optional[Dict[str, Any]]) -> None:
        """Store batch for losses that need additional context (e.g., masks)."""
        self._batch = batch

    def set_sample_label_weights(self, weights: Optional[torch.Tensor]) -> None:
        """Attach per-sample class weights that will be fused with the static loss weights."""
        if weights is None:
            self._sample_label_weights = None
            return

        if weights.dim() not in {1, 2}:
            raise ValueError(
                f'Sample label weights must have 1 or 2 dimensions, got shape {tuple(weights.shape)}')

        self._sample_label_weights = weights

    def set_loss_scales(self, scales: Optional[Iterable[float]]) -> None:
        """Attach per-loss stage multipliers that are applied on top of static loss weights."""
        if scales is None:
            self._loss_scales = None
            return

        scales_tensor = torch.as_tensor(list(scales), dtype=torch.float32)
        if scales_tensor.numel() != len(self._losses):
            raise ValueError(
                f'Expected {len(self._losses)} loss scales, got {scales_tensor.numel()}')
        self._loss_scales = scales_tensor

    def forward_single(self, class_weights: torch.Tensor, loss: torch.nn.Module, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        class_weights = class_weights.to(
            device=y_pred.device, dtype=y_pred.dtype)
        y_pred_for_loss, y_true_for_loss, class_weights = self._select_loss_inputs(
            loss, y_pred, y_true, class_weights)

        if class_weights.numel() != y_pred_for_loss.shape[1]:
            raise ValueError(
                f'Number of class weights ({class_weights.numel()}) does not match number of output channels ({y_pred_for_loss.shape[1]})')

        if isinstance(loss, BatchAwareLoss):
            if self._batch is None:
                raise ValueError(
                    'Batch-aware loss was used without batch context.')
            loss_val = loss(y_pred_for_loss, y_true_for_loss,
                            batch=self._batch)
        else:
            loss_val = loss(y_pred_for_loss, y_true_for_loss)

        # Handle different loss output shapes
        if loss_val.dim() > 2:
            # Spatial loss output [B, C, H, W, D] - reduce spatial dims
            loss_val = loss_val.mean(dim=(2, 3, 4), keepdim=True)
        elif loss_val.dim() == 2:
            loss_val = loss_val.view(
                loss_val.shape[0], loss_val.shape[1], 1, 1, 1)
        elif loss_val.dim() == 0:
            # Scalar loss - already reduced, just return with weights applied
            # For scalar losses, we can't apply per-class weights, so just apply first weight
            return loss_val * class_weights[0]

        # add 0,2,3,4 dims to class weights
        sample_weights = self._compute_sample_weights(y_pred_for_loss)
        class_weights = class_weights.view(1, -1)
        if sample_weights is not None:
            combined_weights = sample_weights * class_weights
        else:
            combined_weights = class_weights.expand(
                y_pred_for_loss.shape[0], -1)

        combined_weights = combined_weights.view(
            y_pred_for_loss.shape[0], -1, 1, 1, 1)

        loss_val = loss_val * combined_weights  # Apply class weights
        if self.ignore_empty_channels and y_true_for_loss.shape[1] == loss_val.shape[1]:
            # y_true is assumed to be onehot
            non_empty = y_true_for_loss.any(dim=(2, 3, 4), keepdim=True)
            loss_val = loss_val[non_empty]
        loss_val = loss_val.mean()

        return loss_val

    def _select_loss_inputs(self,
                            loss: torch.nn.Module,
                            y_pred: torch.Tensor,
                            y_true: torch.Tensor,
                            class_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hide auxiliary logits from ordinary segmentation losses."""
        if self._segmentation_channel_count is None or isinstance(loss, AuxiliaryOutputLoss):
            return y_pred, y_true, class_weights

        if y_pred.shape[1] <= self._segmentation_channel_count:
            return y_pred, y_true, class_weights

        if y_true.shape[1] < self._segmentation_channel_count:
            raise ValueError(
                f'Segmentation target has {y_true.shape[1]} channels, expected at least {self._segmentation_channel_count}.')

        y_pred = y_pred[:, :self._segmentation_channel_count]
        y_true = y_true[:, :self._segmentation_channel_count]
        if class_weights.numel() > self._segmentation_channel_count:
            class_weights = class_weights[:self._segmentation_channel_count]

        return y_pred, y_true, class_weights

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = []
        scales = self._loss_scales.to(pred) if self._loss_scales is not None else None
        for idx, (weight, loss) in enumerate(zip(self._weights, self._losses)):
            loss_val = self.forward_single(weight.to(pred), loss, pred, target)
            if scales is not None:
                loss_val = loss_val * scales[idx]
            losses.append(loss_val)

        return sum(losses)

    def _compute_sample_weights(self, reference_tensor: torch.Tensor) -> Optional[torch.Tensor]:
        """Return a tensor shaped ``[batch, channels]`` with the current sample weights."""
        if self._sample_label_weights is None:
            return None

        weights = self._sample_label_weights.to(
            device=reference_tensor.device, dtype=reference_tensor.dtype)

        if weights.dim() == 1:
            if reference_tensor.shape[0] != 1:
                raise ValueError(
                    'Got a single sample weight vector but batch size is larger than one.')
            weights = weights.unsqueeze(0)

        # For binary mode, sample weights may include a background channel that we need to strip.
        if self._binary_mode:
            should_strip_background = False
            if self._segmentation_channel_count is not None:
                should_strip_background = weights.shape[1] == self._segmentation_channel_count + 1
            should_strip_background = should_strip_background or weights.shape[1] == reference_tensor.shape[1] + 1
            if should_strip_background:
                # Remove background weight (first channel)
                weights = weights[:, 1:]

        if weights.shape[1] != reference_tensor.shape[1]:
            if (self._segmentation_channel_count is not None
                    and weights.shape[1] == self._segmentation_channel_count
                    and reference_tensor.shape[1] > self._segmentation_channel_count):
                expanded = torch.ones(
                    weights.shape[0],
                    reference_tensor.shape[1],
                    device=weights.device,
                    dtype=weights.dtype,
                )
                expanded[:, :self._segmentation_channel_count] = weights
                weights = expanded
            else:
                raise ValueError(
                    f'Sample label weights ({weights.shape[1]}) must match number of output channels ({reference_tensor.shape[1]}).')

        return weights


class IgnoreEmptyChannelsLossWrapper(torch.nn.Module):
    def __init__(self, loss: torch.nn.Module):
        super().__init__()

        self._loss = loss

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_true is assumed to be onehot
        non_empty = y_true.any(dim=(2, 3, 4), keepdim=True)
        # loss is assumed to be with `reduction=None`
        loss: torch.Tensor = self._loss(y_pred, y_true)
        # Some losses apply `reduction=None` also to spatial dimensions, so they need to be reduced manually
        loss = loss.mean(dim=(2, 3, 4), keepdim=True)
        loss = loss[non_empty]
        loss = loss.mean()

        return loss


def _spatial_dims(tensor: torch.Tensor) -> Tuple[int, ...]:
    return tuple(range(2, tensor.dim()))


def _sum_over_dims(tensor: torch.Tensor, dims: Tuple[int, ...]) -> torch.Tensor:
    if not dims:
        return tensor
    return tensor.sum(dim=dims)


def _mean_over_dims(tensor: torch.Tensor, dims: Tuple[int, ...]) -> torch.Tensor:
    if not dims:
        return tensor
    return tensor.mean(dim=dims)


def _coerce_binary_target_shape(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if target.dim() == logits.dim() - 1 and logits.shape[1] == 1:
        target = target.unsqueeze(1)
    if logits.shape != target.shape:
        raise ValueError(
            f'logits and target must have the same shape, got {tuple(logits.shape)} and {tuple(target.shape)}')
    return target.to(device=logits.device, dtype=logits.dtype)


def compute_soft_confusion(logits: torch.Tensor,
                           target: torch.Tensor,
                           dims: Optional[Tuple[int, ...]] = None,
                           eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return differentiable TP/FP/FN/TN from sigmoid foreground probabilities."""
    if eps <= 0:
        raise ValueError(f'eps must be positive, got {eps}')

    target = _coerce_binary_target_shape(logits, target)
    dims = _spatial_dims(logits) if dims is None else dims

    p = torch.sigmoid(logits)
    y = target

    tp = _sum_over_dims(p * y, dims)
    fp = _sum_over_dims(p * (1.0 - y), dims)
    fn = _sum_over_dims((1.0 - p) * y, dims)
    tn = _sum_over_dims((1.0 - p) * (1.0 - y), dims)
    return tp, fp, fn, tn


def _distance_map_from_batch(batch: Dict[str, Any], distance_map_key: str, reference: torch.Tensor) -> torch.Tensor:
    distance_map = batch[distance_map_key]
    if distance_map.dim() == 4:
        distance_map = distance_map.unsqueeze(1)
    if distance_map.shape[0] != reference.shape[0] or distance_map.shape[1] != 1 or distance_map.shape[-3:] != reference.shape[-3:]:
        raise ValueError(
            f'{distance_map_key} must be shaped [B, 1, H, W, D] and match predictions, '
            f'got {tuple(distance_map.shape)} for prediction shape {tuple(reference.shape)}'
        )
    return distance_map.to(device=reference.device, dtype=reference.dtype)


def _compute_signed_edt_channel_loss(
    y_pred: torch.Tensor,
    batch: Dict[str, Any],
    *,
    target_channels: Iterable[int],
    distance_map_key: str,
    voxel_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    distance_weight: float,
    sigma: float,
    weight_foreground_only: bool,
    normalize_by_weights: bool,
    loss_name: str,
) -> torch.Tensor:
    if batch is None or distance_map_key not in batch:
        raise ValueError(f'{loss_name} requires {distance_map_key} in the batch.')

    batch_size = y_pred.shape[0]
    num_channels = y_pred.shape[1]
    loss_output = torch.zeros(
        batch_size, num_channels, 1, 1, 1, device=y_pred.device, dtype=y_pred.dtype)
    target = _distance_map_from_batch(batch, distance_map_key, y_pred)

    if distance_weight == 0:
        weights = torch.ones_like(target)
    else:
        distance = target.clamp_min(0.0) if weight_foreground_only else target.abs()
        weights = 1.0 + distance_weight * torch.exp(-distance / sigma)

    for channel in target_channels:
        if channel < 0 or channel >= num_channels:
            warnings.warn(
                f'{loss_name} target channel {channel} is outside prediction channels [0, {num_channels - 1}] and will be ignored.',
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        pred = y_pred[:, channel:channel + 1]
        voxel_loss = voxel_loss_fn(pred, target)
        weighted_loss = voxel_loss * weights
        if normalize_by_weights:
            denom = weights.sum(dim=(2, 3, 4)).clamp_min(1.0)
            per_sample_loss = weighted_loss.sum(dim=(2, 3, 4)) / denom
        else:
            per_sample_loss = weighted_loss.mean(dim=(2, 3, 4))
        loss_output[:, channel, 0, 0, 0] = per_sample_loss.squeeze(1)

    return loss_output


class SignedEDTSmoothL1Loss(AuxiliaryOutputLoss):
    """SmoothL1 regression from selected output channel(s) to a prepared signed EDT."""

    def __init__(self,
                 target_channels: Optional[List[int]] = None,
                 distance_map_key: str = 'airway-signed-edt-distance-map',
                 beta: float = 1.0,
                 distance_weight: float = 0.0,
                 sigma: float = 3.0,
                 weight_foreground_only: bool = True,
                 normalize_by_weights: bool = True):
        super().__init__()

        if beta <= 0:
            raise ValueError(f'beta must be positive, got {beta}')
        if distance_weight < 0:
            raise ValueError(
                f'distance_weight must be non-negative, got {distance_weight}')
        if sigma <= 0:
            raise ValueError(f'sigma must be positive, got {sigma}')

        self.target_channels = tuple(target_channels if target_channels is not None else [0])
        self._target_channels = list(self.target_channels)
        self.distance_map_key = distance_map_key
        self._distance_map_key = distance_map_key
        self._beta = float(beta)
        self._distance_weight = float(distance_weight)
        self._sigma = float(sigma)
        self._weight_foreground_only = bool(weight_foreground_only)
        self._normalize_by_weights = bool(normalize_by_weights)

    def forward(self,
                y_pred: torch.Tensor,
                y_true: torch.Tensor,
                batch: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        return _compute_signed_edt_channel_loss(
            y_pred,
            batch if batch is not None else {},
            target_channels=self._target_channels,
            distance_map_key=self._distance_map_key,
            voxel_loss_fn=lambda pred, target: torch.nn.functional.smooth_l1_loss(
                pred, target, reduction='none', beta=self._beta),
            distance_weight=self._distance_weight,
            sigma=self._sigma,
            weight_foreground_only=self._weight_foreground_only,
            normalize_by_weights=self._normalize_by_weights,
            loss_name=self.__class__.__name__,
        )


class SignedEDTSmoothL2Loss(AuxiliaryOutputLoss):
    """MSE regression from selected output channel(s) to a prepared signed EDT."""

    def __init__(self,
                 target_channels: Optional[List[int]] = None,
                 distance_map_key: str = 'airway-signed-edt-distance-map',
                 beta: float = 1.0,
                 distance_weight: float = 0.0,
                 sigma: float = 3.0,
                 weight_foreground_only: bool = True,
                 normalize_by_weights: bool = True):
        super().__init__()

        if beta <= 0:
            raise ValueError(f'beta must be positive, got {beta}')
        if distance_weight < 0:
            raise ValueError(
                f'distance_weight must be non-negative, got {distance_weight}')
        if sigma <= 0:
            raise ValueError(f'sigma must be positive, got {sigma}')

        self.target_channels = tuple(target_channels if target_channels is not None else [0])
        self._target_channels = list(self.target_channels)
        self.distance_map_key = distance_map_key
        self._distance_map_key = distance_map_key
        self._beta = float(beta)
        self._distance_weight = float(distance_weight)
        self._sigma = float(sigma)
        self._weight_foreground_only = bool(weight_foreground_only)
        self._normalize_by_weights = bool(normalize_by_weights)

    def forward(self,
                y_pred: torch.Tensor,
                y_true: torch.Tensor,
                batch: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        return _compute_signed_edt_channel_loss(
            y_pred,
            batch if batch is not None else {},
            target_channels=self._target_channels,
            distance_map_key=self._distance_map_key,
            voxel_loss_fn=lambda pred, target: torch.nn.functional.mse_loss(
                pred, target, reduction='none'),
            distance_weight=self._distance_weight,
            sigma=self._sigma,
            weight_foreground_only=self._weight_foreground_only,
            normalize_by_weights=self._normalize_by_weights,
            loss_name=self.__class__.__name__,
        )


class AirwaySignedEDTSmoothL1Loss(SignedEDTSmoothL1Loss):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('distance_map_key', 'airway-signed-edt-distance-map')
        super().__init__(*args, **kwargs)


class SignedEDTDiceLoss(AuxiliaryOutputLoss):
    """Dice loss on a regression EDT head after converting EDT to a soft foreground mask."""

    def __init__(self,
                 target_channels: Optional[List[int]] = None,
                 distance_map_key: str = 'airway-signed-edt-distance-map',
                 prediction_mode: Literal['threshold', 'normalized'] = 'threshold',
                 focal_gamma: float = 0.0,
                 smooth: float = 1e-5,
                 epsilon: float = 1e-6):
        super().__init__()

        if focal_gamma < 0:
            raise ValueError(f'focal_gamma must be non-negative, got {focal_gamma}')
        if smooth <= 0:
            raise ValueError(f'smooth must be positive, got {smooth}')
        if epsilon <= 0:
            raise ValueError(f'epsilon must be positive, got {epsilon}')
        if prediction_mode not in {'threshold', 'normalized'}:
            raise ValueError(f'prediction_mode must be "threshold" or "normalized", got {prediction_mode}')

        self.target_channels = tuple(target_channels if target_channels is not None else [0])
        self._target_channels = list(self.target_channels)
        self.distance_map_key = distance_map_key
        self._distance_map_key = distance_map_key
        self._prediction_mode = prediction_mode
        self._focal_gamma = float(focal_gamma)
        self._smooth = float(smooth)
        self._epsilon = float(epsilon)

    def _edt_to_segmentation(self, prediction: torch.Tensor, target_distance_map: torch.Tensor) -> torch.Tensor:
        if self._prediction_mode == 'threshold':
            hard = (prediction > 0).to(prediction.dtype)
            return prediction + (hard - prediction).detach()

        clipped_prediction = prediction.clamp_min(0.0)
        clipped_target = target_distance_map.clamp_min(0.0).clamp_min(self._epsilon)
        return (clipped_prediction / clipped_target).clamp(0.0, 1.0)

    def forward(self,
                y_pred: torch.Tensor,
                y_true: torch.Tensor,
                batch: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        if batch is None or self._distance_map_key not in batch:
            raise ValueError(f'{self.__class__.__name__} requires {self._distance_map_key} in the batch.')

        batch_size = y_pred.shape[0]
        num_channels = y_pred.shape[1]
        loss_output = torch.zeros(
            batch_size, num_channels, 1, 1, 1, device=y_pred.device, dtype=y_pred.dtype)
        target_distance_map = _distance_map_from_batch(batch, self._distance_map_key, y_pred)
        target_segmentation = (target_distance_map > 0).to(dtype=y_pred.dtype)

        for channel in self._target_channels:
            if channel < 0 or channel >= num_channels:
                warnings.warn(
                    f'{self.__class__.__name__} target channel {channel} is outside prediction channels [0, {num_channels - 1}] and will be ignored.',
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            pred = y_pred[:, channel:channel + 1]
            pred_segmentation = self._edt_to_segmentation(pred, target_distance_map)
            intersection = (pred_segmentation * target_segmentation).sum(dim=(2, 3, 4))
            pred_sum = pred_segmentation.sum(dim=(2, 3, 4))
            target_sum = target_segmentation.sum(dim=(2, 3, 4))
            dice = (2.0 * intersection + self._smooth) / (pred_sum + target_sum + self._smooth)
            dice = dice.clamp(0.0, 1.0)
            loss = 1.0 - dice
            if self._focal_gamma > 0:
                loss = torch.pow(loss, self._focal_gamma)
            loss_output[:, channel, 0, 0, 0] = loss.squeeze(1)

        return loss_output

def _expand_to_reference_dims(loss_val: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Broadcast a lower-rank loss tensor so WeightedLossWrapper can reduce spatial dims."""
    if loss_val.dim() > reference.dim():
        raise ValueError(
            'Loss value tensor has more dimensions than the reference prediction tensor.')

    if loss_val.dim() == reference.dim():
        return loss_val

    view_shape = tuple(loss_val.shape) + (1,) * \
        (reference.dim() - loss_val.dim())
    return loss_val.view(view_shape)


class FocalTverskyLoss(torch.nn.Module):
    """Focal Tversky loss (1 - TI)^gamma to emphasize small, sparse targets. And allow favoring false positives vs false negatives."""

    def __init__(self,
                 include_background: bool = True,
                 tversky_alpha: float = 0.3,
                 tversky_beta: float = 0.7,
                 focal_gamma: float = 1.5,
                 epsilon: float = 0.0,
                 sigmoid: bool = False,
                 softmax: bool = False,
                 other_act: Optional[Callable] = None,
                 tversky_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__()

        if focal_gamma <= 0:
            raise ValueError('focal_gamma must be positive.')

        self._gamma = float(focal_gamma)
        self._epsilon = float(epsilon)

        tv_kwargs = dict(tversky_kwargs or {})
        self._tversky = MonaiTverskyLoss(include_background=include_background,
                                         sigmoid=sigmoid,
                                         softmax=softmax,
                                         other_act=other_act,
                                         alpha=tversky_alpha,
                                         beta=tversky_beta,
                                         reduction='none',
                                         **tv_kwargs)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        tv_loss = self._tversky(y_pred, y_true)
        tv_loss = _expand_to_reference_dims(tv_loss, y_pred)
        tv_loss = torch.clamp(tv_loss, min=0.0) + self._epsilon
        return torch.pow(tv_loss, self._gamma)


class _AsymmetricBinaryLoss(torch.nn.Module, ABC):
    """Shared reduction and empty-target handling for sigmoid binary losses."""

    def __init__(self,
                 base_weight: float = 1.0,
                 focal_weight: float = 1.0,
                 focal_gamma: float = 2.0,
                 empty_target_fp_penalty_weight: float = 0.0,
                 reduction: Literal['mean', 'sum', 'none'] = 'mean',
                 eps: float = 1e-6):
        super().__init__()

        if base_weight < 0:
            raise ValueError(f'base_weight must be non-negative, got {base_weight}')
        if focal_weight < 0:
            raise ValueError(f'focal_weight must be non-negative, got {focal_weight}')
        if focal_gamma < 0:
            raise ValueError(f'focal_gamma must be non-negative, got {focal_gamma}')
        if empty_target_fp_penalty_weight < 0:
            raise ValueError(
                f'empty_target_fp_penalty_weight must be non-negative, got {empty_target_fp_penalty_weight}')
        if reduction not in {'mean', 'sum', 'none'}:
            raise ValueError(f'reduction must be "mean", "sum", or "none", got {reduction}')
        if eps <= 0:
            raise ValueError(f'eps must be positive, got {eps}')

        self._base_weight = float(base_weight)
        self._focal_weight = float(focal_weight)
        self._focal_gamma = float(focal_gamma)
        self._empty_target_fp_penalty_weight = float(empty_target_fp_penalty_weight)
        self._reduction = reduction
        self._eps = float(eps)

    @abstractmethod
    def _metric_loss(self, tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, tn: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _empty_target_loss(self, fp: torch.Tensor, tn: torch.Tensor) -> torch.Tensor:
        if self._empty_target_fp_penalty_weight == 0:
            return torch.zeros_like(fp)
        foreground_fraction = fp / (fp + tn + self._eps)
        return self._empty_target_fp_penalty_weight * foreground_fraction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = _coerce_binary_target_shape(logits, target)
        dims = _spatial_dims(logits)
        tp, fp, fn, tn = compute_soft_confusion(logits, target, dims=dims, eps=self._eps)

        target_sum = _sum_over_dims(target, dims)
        base_loss = self._metric_loss(tp, fp, fn, tn)
        empty_loss = self._empty_target_loss(fp, tn)
        base_loss = torch.where(target_sum > 0, base_loss, empty_loss)
        base_loss = base_loss.clamp_min(0.0)

        loss = self._base_weight * base_loss
        if self._focal_weight > 0:
            loss = loss + self._focal_weight * torch.pow(base_loss, self._focal_gamma)

        if self._reduction == 'none':
            return loss
        if self._reduction == 'sum':
            return loss.sum()
        return loss.mean()


class FbetaPlusFocalLoss(_AsymmetricBinaryLoss):
    """Sigmoid F-beta loss plus a focal term for sparse binary targets."""

    def __init__(self,
                 beta: float = 1.0,
                 base_weight: float = 1.0,
                 focal_weight: float = 1.0,
                 focal_gamma: float = 2.0,
                 empty_target_fp_penalty_weight: float = 0.0,
                 reduction: Literal['mean', 'sum', 'none'] = 'mean',
                 eps: float = 1e-6):
        if beta <= 0:
            raise ValueError(f'beta must be positive, got {beta}')
        self._beta = float(beta)
        super().__init__(base_weight=base_weight,
                         focal_weight=focal_weight,
                         focal_gamma=focal_gamma,
                         empty_target_fp_penalty_weight=empty_target_fp_penalty_weight,
                         reduction=reduction,
                         eps=eps)

    def _metric_loss(self, tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, tn: torch.Tensor) -> torch.Tensor:
        beta_sq = self._beta * self._beta
        score = (1.0 + beta_sq) * tp / ((1.0 + beta_sq) * tp + beta_sq * fn + fp + self._eps)
        return 1.0 - score


class TverskyPlusFocalLoss(_AsymmetricBinaryLoss):
    """Sigmoid Tversky loss plus a focal term for FP/FN asymmetric training."""

    def __init__(self,
                 fp_weight: float = 0.5,
                 fn_weight: float = 0.5,
                 base_weight: float = 1.0,
                 focal_weight: float = 1.0,
                 focal_gamma: float = 2.0,
                 empty_target_fp_penalty_weight: float = 0.0,
                 reduction: Literal['mean', 'sum', 'none'] = 'mean',
                 eps: float = 1e-6):
        if fp_weight < 0:
            raise ValueError(f'fp_weight must be non-negative, got {fp_weight}')
        if fn_weight < 0:
            raise ValueError(f'fn_weight must be non-negative, got {fn_weight}')
        if fp_weight == 0 and fn_weight == 0:
            raise ValueError('At least one of fp_weight or fn_weight must be positive.')
        self._fp_weight = float(fp_weight)
        self._fn_weight = float(fn_weight)
        super().__init__(base_weight=base_weight,
                         focal_weight=focal_weight,
                         focal_gamma=focal_gamma,
                         empty_target_fp_penalty_weight=empty_target_fp_penalty_weight,
                         reduction=reduction,
                         eps=eps)

    def _metric_loss(self, tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, tn: torch.Tensor) -> torch.Tensor:
        # Scale eps by 0.5 so fp_weight=fn_weight=0.5 is exactly the soft Dice loss.
        score = tp / (tp + self._fp_weight * fp + self._fn_weight * fn + 0.5 * self._eps)
        return 1.0 - score


class SensitivitySpecificityPlusFocalLoss(_AsymmetricBinaryLoss):
    """Weighted sensitivity/specificity loss plus a focal term."""

    def __init__(self,
                 fp_weight: float = 0.5,
                 fn_weight: float = 0.5,
                 base_weight: float = 1.0,
                 focal_weight: float = 1.0,
                 focal_gamma: float = 2.0,
                 empty_target_fp_penalty_weight: float = 0.0,
                 reduction: Literal['mean', 'sum', 'none'] = 'mean',
                 eps: float = 1e-6):
        if fp_weight < 0:
            raise ValueError(f'fp_weight must be non-negative, got {fp_weight}')
        if fn_weight < 0:
            raise ValueError(f'fn_weight must be non-negative, got {fn_weight}')
        if fp_weight == 0 and fn_weight == 0:
            raise ValueError('At least one of fp_weight or fn_weight must be positive.')
        self._fp_weight = float(fp_weight)
        self._fn_weight = float(fn_weight)
        super().__init__(base_weight=base_weight,
                         focal_weight=focal_weight,
                         focal_gamma=focal_gamma,
                         empty_target_fp_penalty_weight=empty_target_fp_penalty_weight,
                         reduction=reduction,
                         eps=eps)

    def _metric_loss(self, tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, tn: torch.Tensor) -> torch.Tensor:
        sensitivity_loss = fn / (tp + fn + self._eps)
        specificity_loss = fp / (tn + fp + self._eps)
        weight_sum = self._fp_weight + self._fn_weight
        return (self._fn_weight * sensitivity_loss + self._fp_weight * specificity_loss) / weight_sum


class MaskedDiceLoss(BatchAwareLoss):
    """Dice loss computed only in regions selected by a binary batch mask.

    The mask is applied to both the prediction and target before the Dice
    statistics are accumulated, so voxels outside it contribute neither false
    positives nor false negatives.  ``mask_key`` makes this usable both with
    prepared fine-structure masks and masks generated by a model pipeline.
    """

    def __init__(self,
                 target_channels: Optional[List[int]] = None,
                 smooth: float = 1e-5,
                 ignore_empty_mask: bool = True,
                 softmax: bool = False,
                 mask_key: str = 'fine-structure-mask'):
        """
        Args:
            target_channels: List of channel indices for which to compute masked dice.
                            Defaults to [1] if not specified.
            smooth: Smoothing term to avoid division by zero.
            ignore_empty_mask: If True, skip loss computation when mask is empty.
            softmax: If True, apply softmax to predictions (use when model outputs logits).
            mask_key: Batch key containing the binary mask.  The CPMNet box
                mask is available as ``"detection-box-mask"``.
        """
        super().__init__()
        self._target_channels = target_channels if target_channels is not None else [
            1]
        self._smooth = smooth
        self._ignore_empty_mask = ignore_empty_mask
        self._softmax = softmax
        self._mask_key = mask_key

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor,
                batch: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """
        Args:
            y_pred: Predictions [B, C, H, W, D]
            y_true: Ground truth [B, C, H, W, D]
                 batch: Batch dict containing ``mask_key``.
                     Mask is a binary label map [B, 1, H, W, D] where value = 1.

        Returns:
            Per-channel masked dice loss [B, C, 1, 1, 1] for WeightedLossWrapper compatibility.
        """
        batch_size = y_pred.shape[0]
        num_channels = y_pred.shape[1]
        device = y_pred.device
        dtype = y_pred.dtype

        # Apply softmax if predictions are logits
        if self._softmax:
            y_pred = torch.nn.functional.softmax(y_pred, dim=1)

        # Initialize output: [B, C, 1, 1, 1] - zeros for non-target channels
        loss_output = torch.zeros(
            batch_size, num_channels, 1, 1, 1, device=device, dtype=dtype)

        # Extract label-map mask from batch
        if batch is None or self._mask_key not in batch:
            raise ValueError(
                f'MaskedDiceLoss requires {self._mask_key!r} in the batch.')
        mask_labels = batch[self._mask_key]
        if mask_labels.dim() == 4:
            mask_labels = mask_labels.unsqueeze(1)  # [B, 1, H, W, D]
        if mask_labels.shape[0] != batch_size or mask_labels.shape[1] != 1:
            raise ValueError(
                'MaskedDiceLoss mask must have shape [B, 1, *spatial], got '
                f'{tuple(mask_labels.shape)}.')
        if mask_labels.shape[2:] != y_pred.shape[2:]:
            mask_labels = torch.nn.functional.interpolate(
                mask_labels.to(device=device, dtype=dtype), size=y_pred.shape[2:], mode='nearest')

        # Compute masked dice loss for each target channel
        for channel in self._target_channels:
            if channel >= num_channels:
                continue

            # Shared binary mask for all target channels
            channel_mask = (mask_labels > 0).to(device=device, dtype=dtype)

            pred = y_pred[:, channel:channel+1]
            target = y_true[:, channel:channel+1]

            pred_masked = pred * channel_mask
            target_masked = target * channel_mask

            for b in range(batch_size):
                if self._ignore_empty_mask and channel_mask[b].sum() == 0:
                    continue
                intersection = (pred_masked[b] * target_masked[b]).sum()
                pred_sum = pred_masked[b].sum()
                target_sum = target_masked[b].sum()

                dice = (2.0 * intersection + self._smooth) / \
                    (pred_sum + target_sum + self._smooth)
                loss_output[b, channel, 0, 0, 0] = 1.0 - dice

        return loss_output


class EdgeWeightedFNLoss(BatchAwareLoss):
    """False-negative loss weighted by a prepared pleura edge distance map."""

    def __init__(self,
                 target_channels: Optional[List[int]] = None,
                 sigma: float = 3.0,
                 edge_weight: float = 3.0,
                 focal_gamma: float = 0.0,
                 softmax: bool = False,
                 epsilon: float = 1e-6):
        """
        Args:
            target_channels: Channel indices to supervise. Defaults to pleura/lung channel 1.
                Channels outside the prediction range are warned and ignored.
            sigma: Exponential falloff, in voxels, from the prepared ground-truth edge distance.
            edge_weight: Extra multiplicative weight at the ground-truth edge.
            focal_gamma: Optional focal exponent on false negatives. Set 0 to disable.
            softmax: If True, apply softmax to predictions before the loss.
            epsilon: Clamp value for numerical stability in log.
        """
        super().__init__()

        if sigma <= 0:
            raise ValueError(f'sigma must be positive, got {sigma}')
        if edge_weight < 0:
            raise ValueError(
                f'edge_weight must be non-negative, got {edge_weight}')
        if focal_gamma < 0:
            raise ValueError(
                f'focal_gamma must be non-negative, got {focal_gamma}')
        if epsilon <= 0:
            raise ValueError(f'epsilon must be positive, got {epsilon}')

        self.target_channels = tuple(target_channels if target_channels is not None else [1])
        self._target_channels = list(self.target_channels)
        self.distance_map_key = 'pleura-edge-distance-map'
        self._distance_map_key = self.distance_map_key
        self._sigma = float(sigma)
        self._edge_weight = float(edge_weight)
        self._focal_gamma = float(focal_gamma)
        self._softmax = softmax
        self._epsilon = float(epsilon)

    def _edge_weights(self, target: torch.Tensor, distance_map: torch.Tensor) -> torch.Tensor:
        """Return positive-only weights that decay with prepared distance from the GT edge."""
        distance_map = distance_map.to(
            device=target.device, dtype=target.dtype)
        distance_map = distance_map.clamp_min(0.0)
        return target * (1.0 + self._edge_weight * torch.exp(-distance_map / self._sigma))

    def forward(self,
                y_pred: torch.Tensor,
                y_true: torch.Tensor,
                batch: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """
        Args:
            y_pred: Predictions or logits [B, C, H, W, D].
            y_true: One-hot ground truth [B, C, H, W, D].
            batch: Batch dict containing PLEURA_EDGE_DISTANCE_MAP, shaped [B, 1, H, W, D].

        Returns:
            Per-channel loss [B, C, 1, 1, 1] for WeightedLossWrapper compatibility.
        """
        from rsip.src.data import PLEURA_EDGE_DISTANCE_MAP

        if y_pred.shape != y_true.shape:
            raise ValueError(
                f'y_pred and y_true must have the same shape, got {tuple(y_pred.shape)} and {tuple(y_true.shape)}')
        if batch is None or PLEURA_EDGE_DISTANCE_MAP not in batch:
            raise ValueError(
                f'EdgeWeightedFNLoss requires {PLEURA_EDGE_DISTANCE_MAP} in the batch.')

        if self._softmax:
            y_pred = torch.nn.functional.softmax(y_pred, dim=1)

        batch_size = y_pred.shape[0]
        num_channels = y_pred.shape[1]
        loss_output = torch.zeros(
            batch_size, num_channels, 1, 1, 1, device=y_pred.device, dtype=y_pred.dtype)
        distance_map = batch[PLEURA_EDGE_DISTANCE_MAP]
        if distance_map.dim() == 4:
            distance_map = distance_map.unsqueeze(1)
        if distance_map.shape[0] != batch_size or distance_map.shape[1] != 1 or distance_map.shape[-3:] != y_pred.shape[-3:]:
            raise ValueError(
                'PLEURA_EDGE_DISTANCE_MAP must be shaped [B, 1, H, W, D] and match predictions, '
                f'got {tuple(distance_map.shape)} for prediction shape {tuple(y_pred.shape)}'
            )

        for channel in self._target_channels:
            if channel < 0 or channel >= num_channels:
                warnings.warn(
                    'EdgeWeightedFNLoss target channel '
                    f'{channel} is outside prediction channels [0, {num_channels - 1}] and will be ignored.',
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            pred = y_pred[:, channel:channel +
                          1].clamp(min=self._epsilon, max=1.0)
            target = y_true[:, channel:channel + 1]
            weights = self._edge_weights(target, distance_map)
            denom = weights.sum(dim=(2, 3, 4))
            valid = denom > 0

            if not valid.any():
                continue

            voxel_loss = -torch.log(pred)
            if self._focal_gamma > 0:
                voxel_loss = voxel_loss * \
                    torch.pow((1.0 - pred).clamp(min=0.0), self._focal_gamma)

            per_sample_loss = (
                weights * voxel_loss).sum(dim=(2, 3, 4)) / denom.clamp_min(1.0)
            loss_output[:, channel, 0, 0, 0] = torch.where(
                valid,
                per_sample_loss,
                torch.zeros_like(per_sample_loss),
            ).squeeze(1)

        return loss_output


class AsymmetricSDMLoss(torch.nn.Module):
    """Asymmetric Signed Distance Map (SDM) Loss.

    Penalizes prediction errors weighted by the signed distance to the boundary,
    with separate weights for errors inside vs outside the ground truth region.

    L = E[λ_out · 1_{ϕ>0} · |p - y| · ϕ + λ_in · 1_{ϕ<0} · |p - y| · |ϕ|]

    Where:
        - ϕ is the signed distance map (positive outside, negative inside GT)
        - p is the prediction probability
        - y is the ground truth (binary)
        - λ_out weights errors outside the ground truth (false positives)
        - λ_in weights errors inside the ground truth (false negatives)

    This loss encourages the model to focus more on boundary regions and allows
    asymmetric penalization of false positives vs false negatives.
    """

    def __init__(self,
                 lambda_out: float = 1.0,
                 lambda_in: float = 1.0,
                 include_background: bool = False,
                 normalize_sdm: bool = True,
                 smooth: float = 1e-6):
        """
        Args:
            lambda_out: Weight for errors outside the ground truth (false positives).
            lambda_in: Weight for errors inside the ground truth (false negatives).
            include_background: If True, include background channel (channel 0) in loss.
            normalize_sdm: If True, normalize SDM values to [0, 1] range per sample.
            smooth: Small constant to avoid numerical issues.
        """
        super().__init__()
        self._lambda_out = lambda_out
        self._lambda_in = lambda_in
        self._include_background = include_background
        self._normalize_sdm = normalize_sdm
        self._smooth = smooth

    def _compute_sdm(self, y_true: torch.Tensor) -> torch.Tensor:
        """Compute signed distance map from binary ground truth.

        Positive values are outside the object, negative values are inside.
        Uses distance transform approximation via convolution for efficiency.

        Args:
            y_true: Binary ground truth tensor [B, C, H, W, D]

        Returns:
            Signed distance map tensor [B, C, H, W, D]
        """
        from scipy import ndimage
        import numpy as np

        device = y_true.device
        dtype = y_true.dtype

        # Convert to numpy for distance transform computation
        y_np = y_true.detach().cpu().numpy()

        sdm = np.zeros_like(y_np, dtype=np.float32)

        for b in range(y_np.shape[0]):
            for c in range(y_np.shape[1]):
                mask = y_np[b, c].astype(bool)

                if mask.any() and (~mask).any():
                    # Distance from outside points to nearest inside point
                    dist_outside = ndimage.distance_transform_edt(~mask)
                    # Distance from inside points to nearest outside point
                    dist_inside = ndimage.distance_transform_edt(mask)
                    # Signed distance: positive outside, negative inside
                    sdm[b, c] = dist_outside - dist_inside
                elif mask.all():
                    # All foreground - use negative distance from boundary
                    sdm[b, c] = -ndimage.distance_transform_edt(mask)
                else:
                    # All background - use positive distance from boundary
                    sdm[b, c] = ndimage.distance_transform_edt(~mask)

        return torch.from_numpy(sdm).to(device=device, dtype=dtype)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y_pred: Prediction probabilities [B, C, H, W, D], values in [0, 1]
            y_true: Ground truth [B, C, H, W, D], binary values

        Returns:
            Loss tensor [B, C] (per batch item and channel)
        """
        start_channel = 0 if self._include_background else 1

        if y_pred.shape[1] <= start_channel:
            return torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)

        # Extract relevant channels
        pred = y_pred[:, start_channel:]
        target = y_true[:, start_channel:]

        # Compute signed distance map
        sdm = self._compute_sdm(target)

        # Optionally normalize SDM to prevent large gradients
        if self._normalize_sdm:
            sdm_abs_max = sdm.abs().amax(dim=(2, 3, 4), keepdim=True).clamp(min=self._smooth)
            sdm = sdm / sdm_abs_max

        # Prediction error magnitude
        error = (pred - target).abs()

        # Separate masks for outside (ϕ > 0) and inside (ϕ < 0)
        outside_mask = (sdm > 0).float()
        inside_mask = (sdm < 0).float()

        # Asymmetric weighted loss
        # Outside: penalize false positives weighted by distance from boundary
        loss_outside = self._lambda_out * outside_mask * error * sdm

        # Inside: penalize false negatives weighted by distance from boundary
        loss_inside = self._lambda_in * inside_mask * error * sdm.abs()

        # Combined loss
        loss = loss_outside + loss_inside

        # Return per-channel loss (shape [B, C]) for compatibility with WeightedLossWrapper
        # Expand to [B, C, 1, 1, 1] to match expected format
        loss_per_channel = loss.mean(dim=(2, 3, 4))

        return _expand_to_reference_dims(loss_per_channel, y_pred[:, start_channel:])
