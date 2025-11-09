import torch


def normalize_ct_intensities(image: torch.Tensor) -> torch.Tensor:
    lb = -1200.0
    ub = 1500.0
    image = torch.clamp(image, lb, ub)
    image_normalized = (image - lb) / (ub - lb)
    return image_normalized
