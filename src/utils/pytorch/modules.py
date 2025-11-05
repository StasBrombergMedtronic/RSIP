import torch


class evaluating:
    def __init__(self, model: torch.nn.Module):
        self._model = model
        self._training: bool = None

    def __enter__(self):
        self._training = self._model.training
        self._model.eval()

    def __exit__(self, type, value, traceback):
        self._model.train(self._training)
