from __future__ import annotations

import math

import torch


def warmup_cosine(optimizer: torch.optim.Optimizer, *, warmup_epochs: int,
                  warmup_multiplier: float, cosine_t_max_epochs: int,
                  minimum_lr: float) -> torch.optim.lr_scheduler.LambdaLR:
    if warmup_epochs < 0 or cosine_t_max_epochs <= 0 or warmup_multiplier < 1 or minimum_lr < 0:
        raise ValueError('Invalid warmup/cosine scheduler parameters.')
    base_lr = max(float(group['lr']) for group in optimizer.param_groups)
    minimum_factor = minimum_lr / max(base_lr, 1e-12)

    def lr_factor(scheduler_epoch: int) -> float:
        if warmup_epochs and scheduler_epoch <= warmup_epochs:
            return 1.0 + (warmup_multiplier - 1.0) * scheduler_epoch / warmup_epochs
        progress = min(max(scheduler_epoch - warmup_epochs - 1, 0) / cosine_t_max_epochs, 1.0)
        return minimum_factor + (warmup_multiplier - minimum_factor) * (1.0 + math.cos(math.pi * progress)) / 2.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
