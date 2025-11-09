import torch

from typing import Iterable, Tuple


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

    def forward_single(self, class_weights: list[float], loss: torch.nn.Module, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if len(class_weights) != y_pred.shape[1]:
            raise ValueError(f'Number of class weights ({len(class_weights)}) does not match number of output channels ({y_pred.shape[1]})')

        loss_val = loss(y_pred, y_true)
        loss_val = loss_val.mean(dim=(2, 3, 4), keepdim=True)  # Some losses apply `reduction=None` also to spatial dimensions, so they need to be reduced manually
        #add 0,2,3,4 dims to class weights
        class_weights = class_weights.view(1, -1, 1, 1, 1)


        loss_val = loss_val * class_weights  # Apply class weights
        if self.ignore_empty_channels:
            non_empty = y_true.any(dim=(2, 3, 4), keepdim=True)  # y_true is assumed to be onehot
            loss_val = loss_val[non_empty]
        loss_val = loss_val.mean()

        return loss_val
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return sum( self.forward_single(weight, loss, pred, target) for weight, loss in zip(self._weights.to(pred), self._losses))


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
