import torch
from typing import Iterable, Tuple, Optional, Dict, Any
from monai.losses import TverskyLoss as MonaiTverskyLoss


class WeightedLossWrapper(torch.nn.Module):
    def __init__(self, weights_and_losses: Iterable[Tuple[float, torch.nn.Module]], ignore_empty_channels: bool = False):
        super().__init__()

        self._losses = torch.nn.ModuleList()
        weights = []

        for weight, loss in weights_and_losses:
            weights.append(weight)
            self._losses.append(loss)

        self._weights = torch.as_tensor(weights)
        #self._weights.div_(self._weights.sum())

        self.ignore_empty_channels = ignore_empty_channels
        self._sample_label_weights: Optional[torch.Tensor] = None

    def set_sample_label_weights(self, weights: Optional[torch.Tensor]) -> None:
        """Attach per-sample class weights that will be fused with the static loss weights."""
        if weights is None:
            self._sample_label_weights = None
            return

        if weights.dim() not in {1, 2}:
            raise ValueError(f'Sample label weights must have 1 or 2 dimensions, got shape {tuple(weights.shape)}')

        self._sample_label_weights = weights

    def forward_single(self, class_weights: torch.Tensor, loss: torch.nn.Module, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        class_weights = class_weights.to(device=y_pred.device, dtype=y_pred.dtype)

        if class_weights.numel() != y_pred.shape[1]:
            raise ValueError(f'Number of class weights ({class_weights.numel()}) does not match number of output channels ({y_pred.shape[1]})')

        loss_val = loss(y_pred, y_true)
        loss_val = loss_val.mean(dim=(2, 3, 4), keepdim=True)  # Some losses apply `reduction=None` also to spatial dimensions, so they need to be reduced manually
        #add 0,2,3,4 dims to class weights
        sample_weights = self._compute_sample_weights(y_pred)
        class_weights = class_weights.view(1, -1)
        if sample_weights is not None:
            combined_weights = sample_weights * class_weights
        else:
            combined_weights = class_weights.expand(y_pred.shape[0], -1)

        combined_weights = combined_weights.view(y_pred.shape[0], -1, 1, 1, 1)

        loss_val = loss_val * combined_weights  # Apply class weights
        if self.ignore_empty_channels:
            non_empty = y_true.any(dim=(2, 3, 4), keepdim=True)  # y_true is assumed to be onehot
            loss_val = loss_val[non_empty]
        loss_val = loss_val.mean()

        return loss_val
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return sum(self.forward_single(weight, loss, pred, target)
                   for weight, loss in zip(self._weights.to(pred), self._losses))

    def _compute_sample_weights(self, reference_tensor: torch.Tensor) -> Optional[torch.Tensor]:
        """Return a tensor shaped ``[batch, channels]`` with the current sample weights."""
        if self._sample_label_weights is None:
            return None

        weights = self._sample_label_weights.to(device=reference_tensor.device, dtype=reference_tensor.dtype)

        if weights.dim() == 1:
            if reference_tensor.shape[0] != 1:
                raise ValueError('Got a single sample weight vector but batch size is larger than one.')
            weights = weights.unsqueeze(0)

        if weights.shape[1] != reference_tensor.shape[1]:
            raise ValueError(f'Sample label weights ({weights.shape[1]}) must match number of output channels ({reference_tensor.shape[1]}).')

        return weights


class IgnoreEmptyChannelsLossWrapper(torch.nn.Module):
    def __init__(self, loss: torch.nn.Module):
        super().__init__()

        self._loss = loss

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        non_empty = y_true.any(dim=(2, 3, 4), keepdim=True)  # y_true is assumed to be onehot
        loss: torch.Tensor = self._loss(y_pred, y_true)  # loss is assumed to be with `reduction=None`
        loss = loss.mean(dim=(2, 3, 4), keepdim=True)  # Some losses apply `reduction=None` also to spatial dimensions, so they need to be reduced manually
        loss = loss[non_empty]
        loss = loss.mean()

        return loss


def _expand_to_reference_dims(loss_val: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Broadcast a lower-rank loss tensor so WeightedLossWrapper can reduce spatial dims."""
    if loss_val.dim() > reference.dim():
        raise ValueError('Loss value tensor has more dimensions than the reference prediction tensor.')

    if loss_val.dim() == reference.dim():
        return loss_val

    view_shape = tuple(loss_val.shape) + (1,) * (reference.dim() - loss_val.dim())
    return loss_val.view(view_shape)


class FocalTverskyLoss(torch.nn.Module):
    """Focal Tversky loss (1 - TI)^gamma to emphasize small, sparse targets. And allow favoring false positives vs false negatives."""

    def __init__(self,
                 include_background: bool = True,
                 tversky_alpha: float = 0.3,
                 tversky_beta: float = 0.7,
                 focal_gamma: float = 1.5,
                 epsilon: float = 0.0,
                 tversky_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__()

        if focal_gamma <= 0:
            raise ValueError('focal_gamma must be positive.')

        self._gamma = float(focal_gamma)
        self._epsilon = float(epsilon)

        tv_kwargs = dict(tversky_kwargs or {})
        self._tversky = MonaiTverskyLoss(include_background=include_background,
                                         alpha=tversky_alpha,
                                         beta=tversky_beta,
                                         reduction='none',
                                         **tv_kwargs)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        tv_loss = self._tversky(y_pred, y_true)
        tv_loss = _expand_to_reference_dims(tv_loss, y_pred)
        tv_loss = torch.clamp(tv_loss, min=0.0) + self._epsilon
        return torch.pow(tv_loss, self._gamma)
