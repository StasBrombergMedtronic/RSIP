"""
MIT License

Copyright (c) 2021 Johannes C. Paetzold and Suprosanna Shit

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Modifications made by RSIP Vision Ltd. (2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftSkeletonize(torch.nn.Module):
    """
    Differentiable soft skeletonization module.
    
    Computes an approximate skeleton of binary masks using iterative
    soft erosion and opening operations. Supports both 2D and 3D images.

    Args:
        num_iter (int): Number of iterations for erosion during skeletonization.
    """
    def __init__(self, num_iter=2):
        super(SoftSkeletonize, self).__init__()
        self.num_iter = num_iter

    def soft_erode(self, img):
        """
        Performs soft morphological erosion using directional max pooling.

        For 2D inputs, applies erosion along vertical and horizontal directions.
        For 3D inputs, applies erosion along x, y, and z directions.

        Args:
            img (torch.Tensor): Input tensor of shape [B, C, H, W] (2D) or [B, C, D, H, W] (3D).

        Returns:
            torch.Tensor: Soft-eroded image tensor.
        """
        if len(img.shape) == 4:  # 2D
            # Directional erosion
            p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
            p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
            return torch.min(p1, p2)
        elif len(img.shape) == 5:  # 3D
            # Directional erosion along z, y, x
            p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
            p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
            p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
            return torch.min(torch.min(p1, p2), p3)

    def soft_dilate(self, img):
        """
        Performs soft morphological dilation using max pooling.

        Args:
            img (torch.Tensor): Input tensor [B, C, H, W] (2D) or [B, C, D, H, W] (3D)

        Returns:
            torch.Tensor: Soft-dilated image tensor.
        """
        if len(img.shape) == 4:  # 2D
            return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
        elif len(img.shape) == 5:  # 3D
            return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))

    def soft_open(self, img):
        """
        Performs morphological opening: erosion followed by dilation.

        Opening removes small spurious details while preserving the main structure.

        Args:
            img (torch.Tensor): Input image tensor.

        Returns:
            torch.Tensor: Soft-opened image tensor.
        """
        return self.soft_dilate(self.soft_erode(img))

    def soft_skel(self, img):
        """
        Computes the soft skeleton of an image.

        Steps:
            1. Compute initial opening and subtract from original to get first skeleton pixels.
            2. Iteratively:
               a) Erode the image
               b) Compute opening of the eroded image
               c) Extract new skeleton pixels (delta)
               d) Accumulate skeleton without duplicating previously added pixels

        Args:
            img (torch.Tensor): Input image tensor.

        Returns:
            torch.Tensor: Soft skeleton of the input.
        """
        img1 = self.soft_open(img)
        skel = F.relu(img - img1)  # Initial skeleton

        for j in range(self.num_iter):
            img = self.soft_erode(img)
            img1 = self.soft_open(img)
            delta = F.relu(img - img1)
            # Add only new skeleton pixels
            skel = skel + F.relu(delta - skel * delta)

        return skel

    def forward(self, img):
        """
        Forward pass.

        Args:
            img (torch.Tensor): Input image tensor.

        Returns:
            torch.Tensor: Soft skeleton of the input image.
        """
        return self.soft_skel(img)


class soft_cldice(nn.Module):
    """
    Soft clDice loss for tubular structure segmentation.

    Measures topological similarity between prediction and ground truth
    based on skeleton overlap rather than pixel-wise overlap alone.

    Args:
        iter_ (int): Number of skeletonization iterations.
        smooth (float): Smoothing factor to avoid division by zero.
        include_background (bool): Whether to include background channel.
        reduction (str): 'none' or 'mean' reduction over batch.
    """
    def __init__(self, iter_=3, smooth=1., include_background=False, reduction='none'):
        super(soft_cldice, self).__init__()
        self.iter = iter_
        self.smooth = smooth
        self.soft_skeletonize = SoftSkeletonize(num_iter=2)
        self.include_background = include_background
        self.reduction = reduction

    def forward(self, y_true, y_pred):
        """
        Compute soft clDice loss.

        Args:
            y_true (torch.Tensor): Ground truth mask tensor.
            y_pred (torch.Tensor): Predicted mask tensor.

        Returns:
            torch.Tensor: clDice loss (scalar or per-sample depending on reduction).
        """
        # Exclude background channel if requested
        if not self.include_background:
            y_true = y_true[:, 1:, :, :]
            y_pred = y_pred[:, 1:, :, :]

        # Compute skeletons
        skel_pred = self.soft_skeletonize(y_pred)
        skel_true = self.soft_skeletonize(y_true)

        # Axes to sum over (spatial dimensions)
        axis_to_sum = tuple(range(2, len(y_true.shape)))

        # Topological precision: fraction of predicted skeleton inside ground truth
        tprec = (torch.sum(skel_pred * y_true, axis=axis_to_sum, keepdim=True) + self.smooth) / \
                (torch.sum(skel_pred, axis=axis_to_sum, keepdim=True) + self.smooth)

        # Topological sensitivity: fraction of true skeleton captured by prediction
        tsens = (torch.sum(skel_true * y_pred, axis=axis_to_sum, keepdim=True) + self.smooth) / \
                (torch.sum(skel_true, axis=axis_to_sum, keepdim=True) + self.smooth)

        # clDice loss formula
        cl_dice = 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens)

        if self.reduction == 'mean':
            cl_dice = cl_dice.mean()

        return cl_dice


def soft_dice(y_true, y_pred):
    """
    Standard soft Dice loss.

    Args:
        y_true (torch.Tensor): Ground truth mask.
        y_pred (torch.Tensor): Predicted mask.

    Returns:
        torch.Tensor: Dice loss value.
    """
    smooth = 1.0
    intersection = torch.sum(y_true * y_pred)
    coeff = (2. * intersection + smooth) / (torch.sum(y_true) + torch.sum(y_pred) + smooth)
    return 1.0 - coeff


class soft_dice_cldice(nn.Module):
    """
    Combined soft Dice + soft clDice loss.

    This balances region overlap (Dice) and topological correctness (clDice)
    for thin tubular structures like vessels or airways.

    Args:
        iter_ (int): Number of skeletonization iterations.
        alpha (float): Weight of clDice in combined loss.
        smooth (float): Smoothing factor.
        exclude_background (bool): Whether to exclude background channel.
    """
    def __init__(self, iter_=3, alpha=0.5, smooth=1., exclude_background=False):
        super(soft_dice_cldice, self).__init__()
        self.iter = iter_
        self.smooth = smooth
        self.alpha = alpha
        self.soft_skeletonize = SoftSkeletonize(num_iter=10)
        self.exclude_background = exclude_background

    def forward(self, y_true, y_pred):
        """
        Compute combined soft Dice + soft clDice loss.

        Args:
            y_true (torch.Tensor): Ground truth mask.
            y_pred (torch.Tensor): Predicted mask.

        Returns:
            torch.Tensor: Combined loss value.
        """
        if self.exclude_background:
            y_true = y_true[:, 1:, :, :]
            y_pred = y_pred[:, 1:, :, :]

        # Standard soft Dice
        dice = soft_dice(y_true, y_pred)

        # Compute skeletons for clDice
        skel_pred = self.soft_skeletonize(y_pred)
        skel_true = self.soft_skeletonize(y_true)

        # Topological precision and sensitivity
        tprec = (torch.sum(skel_pred * y_true) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_true * y_pred) + self.smooth) / (torch.sum(skel_true) + self.smooth)

        # clDice loss
        cl_dice = 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens)

        # Combined loss: weighted sum
        return (1.0 - self.alpha) * dice + self.alpha * cl_dice
