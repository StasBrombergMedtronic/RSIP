import torch


def get_non_empty_channels_mask(indices: torch.Tensor, num_classes: int, include_background: bool) -> torch.Tensor:
    if indices.size(-4) != 1:
        raise ValueError(f'get_non_empty_channels_mask() function expects index tensors (with one channel), and not one-hot tensors (with {indices.size(-4)} channels).')

    indices = indices.squeeze(-4)
    onehot = torch.nn.functional.one_hot(indices.to(torch.long), num_classes)
    non_empty_channels = torch.any(onehot, dim=(-2, -3, -4))  # one_hot() appends a channel, so we reduce the three dimensions before the last one

    if not include_background:
        non_empty_channels[..., 0] = False

    return non_empty_channels


def binarize(tensor: torch.Tensor, threshold=0, value_above=1, value_below=0) -> torch.Tensor:
    return torch.where(tensor > threshold, value_above, value_below)
