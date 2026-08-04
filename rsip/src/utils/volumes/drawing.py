import numpy as np
import matplotlib.pyplot as plt
import torch


def draw_segmentation(filename: str, volume: torch.Tensor, pred: torch.Tensor, true: torch.Tensor, title: str) -> None:
    # Preserve the established integer rendering for regular HU-standardized
    # images. CPM's continuous [-1, 1] windowed images must remain float or the
    # panel becomes nearly uniform after integer truncation.
    projection = volume.detach().squeeze(0).float().mean(1)
    is_cpm_windowed = bool(projection.numel()) and projection.min() >= -1.01 and projection.max() <= 1.01
    img = (projection if is_cpm_windowed else projection.long()).rot90().cpu().numpy()
    true_img = true.detach().squeeze(0).max(1).values.rot90().cpu().numpy()
    pred_img = pred.detach().squeeze(0).max(1).values.rot90().cpu().numpy()

    fig, axs = plt.subplots(1, 3)
    axs[0].imshow(img)
    axs[0].set_title('slice')
    axs[1].imshow(pred_img)
    axs[1].set_title('Prediction')
    axs[2].imshow(true_img)
    axs[2].set_title('Ground Truth')
    axs[0].set_axis_off()
    axs[1].set_axis_off()
    axs[2].set_axis_off()
    fig.suptitle(title, fontsize=10)
    plt.savefig(filename)
    plt.close(fig)
