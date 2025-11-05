import numpy as np
import matplotlib.pyplot as plt
import torch


def draw_segmentation(filename: str, volume: torch.Tensor, pred: torch.Tensor, true: torch.Tensor, title: str) -> None:
    # We reduce along the AP axis, for image using mean and for masks using max
    img = volume.detach().squeeze(0).float().mean(1).long().rot90().cpu().numpy()
    true_img = true.detach().squeeze(0).max(1).values.rot90().cpu().numpy()
    pred_img = pred.detach().squeeze(0).max(1).values.rot90().cpu().numpy()



    #print(np.sum(true_img==1), np.sum(true_img==2), np.sum(true_img==3), np.sum(true_img==4))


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
    fig.suptitle(title, fontsize=10)  # global title
    plt.savefig(filename)
    plt.close(fig)
