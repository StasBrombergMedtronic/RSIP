"""Minimal 3D UNext variants for CT patch segmentation.

This module houses the component blocks (shifted MLP, depth-wise conv, overlapping
patch embedding) and the full encoder-decoder networks (`UNext`, `UNext_S`) adapted
from the 2D UNext design to operate entirely on volumetric data.
"""

import math
from typing import Optional, Tuple, Type, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.modules.utils import _triple
from timm.layers import DropPath, trunc_normal_

__all__ = ["UNext", "UNext_S"]

class shiftmlp(nn.Module):
    """Channel-shifted MLP mixer for volumetric tokens.

    Args:
        in_features: Input token dimension.
        hidden_features: Hidden dimension for the intermediate projection.
        out_features: Output token dimension.
        act_layer: Activation layer factory.
        drop: Dropout probability applied after projections.
        shift_size: Number of channel groups used for spatial shifts.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.GELU,
        drop: float = 0.0,
        shift_size: int = 5,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.shift_size = shift_size
        self.pad = shift_size // 2

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
    
    def _shift_along_dim(self, tensor: Tensor, dim: int) -> Tensor:
        size = tensor.shape[dim]
        if dim == 2:  # depth
            pad = (0, 0, 0, 0, self.pad, self.pad)
        elif dim == 3:  # height
            pad = (0, 0, self.pad, self.pad, 0, 0)
        else:  # width
            pad = (self.pad, self.pad, 0, 0, 0, 0)
        tensor = F.pad(tensor, pad, "constant", 0)
        chunks = torch.chunk(tensor, self.shift_size, 1)
        shifts = range(-self.pad, self.pad + 1)
        shifted = [torch.roll(chunk, shift, dims=dim) for chunk, shift in zip(chunks, shifts)]
        tensor = torch.cat(shifted, 1)
        return torch.narrow(tensor, dim, self.pad, size)

    def _shift_features(self, tensor: Tensor) -> Tensor:
        for dim in (2, 3, 4):
            tensor = self._shift_along_dim(tensor, dim)
        return tensor

    def forward(self, x: Tensor, D: int, H: int, W: int) -> Tensor:
        B, N, C = x.shape
        hidden_dim = self.fc1.out_features
        xn = x.transpose(1, 2).view(B, C, D, H, W).contiguous()
        xn = self._shift_features(xn)
        x_shift_r = xn.reshape(B, C, D * H * W).transpose(1, 2)

        x = self.fc1(x_shift_r)
        x = self.dwconv(x, D, H, W)
        x = self.act(x)
        x = self.drop(x)

        xn = x.transpose(1, 2).view(B, hidden_dim, D, H, W).contiguous()
        xn = self._shift_features(xn)
        x_shift_c = xn.reshape(B, hidden_dim, D * H * W).transpose(1, 2)

        x = self.fc2(x_shift_c)
        x = self.drop(x)
        return x



class shiftedBlock(nn.Module):
    """Residual mixing block combining layer norm, shift MLP, and drop path.

    Args:
        dim: Token feature dimension.
        mlp_ratio: Expansion ratio applied inside the shift MLP.
        drop: Dropout applied within the MLP block.
        drop_path: Stochastic depth probability for the residual branch.
        act_layer: Activation factory injected into the shift MLP.
        norm_layer: Normalization factory used before token mixing.
    """

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: Type[nn.Module] = nn.GELU,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()


        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = shiftmlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x: Tensor, D: int, H: int, W: int) -> Tensor:

        x = x + self.drop_path(self.mlp(self.norm2(x), D, H, W))
        return x


class DWConv(nn.Module):
    """Depth-wise 3D convolution that preserves channel independence.

    Args:
        dim: Number of channels processed independently by the kernel.
    """

    def __init__(self, dim: int) -> None:
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: Tensor, D: int, H: int, W: int) -> Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, D, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x

class OverlapPatchEmbed(nn.Module):
    """3D image to overlapping patch embedding for volumetric token creation.

    Args:
        patch_size: Spatial size of each extracted patch.
        stride: Patch stride; when smaller than patch size, patches overlap.
        in_chans: Input channel count.
        embed_dim: Output embedding dimension of the patch tokens.
    """

    def __init__(
        self,
        patch_size: Union[int, Tuple[int, int, int]] = 7,
        stride: Union[int, Tuple[int, int, int]] = 4,
        in_chans: int = 1,
        embed_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if embed_dim is None:
            raise ValueError("embed_dim must be provided for OverlapPatchEmbed")
        patch_size = _triple(patch_size)
        stride = _triple(stride)

        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=tuple(k // 2 for k in patch_size),
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x: Tensor) -> Tuple[Tensor, int, int, int]:
        x = self.proj(x)
        _, _, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x, D, H, W


class UNext(nn.Module):

    """Encoder-decoder UNext backbone configured for volumetric CT patches.

    Args:
        num_classes: Number of prediction channels (typically anatomical classes).
        input_channels: Channels in the input CT volume.
        embed_dims: Channel sizes for each token stage.
        mlp_ratio: Expansion ratio inside shift-MLP blocks.
        drop_rate: Dropout applied within MLP layers.
        drop_path_rate: Stochastic depth rate throughout the network.
        norm_layer: Normalization layer factory for token stages.
    """

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        embed_dims: Tuple[int, int, int] = (128, 160, 256),
        mlp_ratio: float = 1.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        
        stage3_channels = embed_dims[0]

        self.encoder1 = nn.Conv3d(input_channels, 16, 3, stride=1, padding=1)
        self.encoder2 = nn.Conv3d(16, 32, 3, stride=1, padding=1)
        self.encoder3 = nn.Conv3d(32, stage3_channels, 3, stride=1, padding=1)

        self.ebn1 = nn.BatchNorm3d(16)
        self.ebn2 = nn.BatchNorm3d(32)
        self.ebn3 = nn.BatchNorm3d(stage3_channels)
        
        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])

        self.dnorm3 = norm_layer(embed_dims[1])
        self.dnorm4 = norm_layer(embed_dims[0])

        dpr = torch.linspace(0, drop_path_rate, steps=2).tolist()

        self.block1 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[1],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[0],
                norm_layer=norm_layer,
            )
        ])

        self.block2 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[2],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[1],
                norm_layer=norm_layer,
            )
        ])

        self.dblock1 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[1],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[0],
                norm_layer=norm_layer,
            )
        ])

        self.dblock2 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[0],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[1],
                norm_layer=norm_layer,
            )
        ])

        self.patch_embed3 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[0],
                      embed_dim=embed_dims[1])
        self.patch_embed4 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[1],
                      embed_dim=embed_dims[2])

        self.decoder1 = nn.Conv3d(embed_dims[2], embed_dims[1], 3, stride=1, padding=1)
        self.decoder2 = nn.Conv3d(embed_dims[1], embed_dims[0], 3, stride=1, padding=1)
        self.decoder3 = nn.Conv3d(embed_dims[0], 32, 3, stride=1, padding=1)
        self.decoder4 = nn.Conv3d(32, 16, 3, stride=1, padding=1)
        self.decoder5 = nn.Conv3d(16, 16, 3, stride=1, padding=1)

        self.dbn1 = nn.BatchNorm3d(embed_dims[1])
        self.dbn2 = nn.BatchNorm3d(embed_dims[0])
        self.dbn3 = nn.BatchNorm3d(32)
        self.dbn4 = nn.BatchNorm3d(16)
        
        self.final = nn.Conv3d(16, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        
        B = x.shape[0]
        ### Encoder
        ### Conv Stage

        ### Stage 1
        out = F.relu(F.max_pool3d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out
        ### Stage 2
        out = F.relu(F.max_pool3d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out
        ### Stage 3
        out = F.relu(F.max_pool3d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out

        ### Tokenized MLP Stage
        ### Stage 4

        out,D,H,W = self.patch_embed3(out)
        for i, blk in enumerate(self.block1):
            out = blk(out, D, H, W)
        out = self.norm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        t4 = out

        ### Bottleneck

        out ,D,H,W= self.patch_embed4(out)
        for i, blk in enumerate(self.block2):
            out = blk(out, D, H, W)
        out = self.norm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        ### Stage 4

        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)), scale_factor=(2, 2, 2), mode ='trilinear', align_corners=False))
        
        out = torch.add(out,t4)
        _,_,D,H,W = out.shape
        out = out.flatten(2).transpose(1,2)
        for i, blk in enumerate(self.dblock1):
            out = blk(out, D, H, W)

        ### Stage 3
        
        out = self.dnorm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)), scale_factor=(2, 2, 2), mode ='trilinear', align_corners=False))
        out = torch.add(out,t3)
        _,_,D,H,W = out.shape
        out = out.flatten(2).transpose(1,2)
        
        for i, blk in enumerate(self.dblock2):
            out = blk(out, D, H, W)

        out = self.dnorm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)),scale_factor=(2, 2, 2),mode ='trilinear', align_corners=False))
        out = torch.add(out,t2)
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)),scale_factor=(2, 2, 2),mode ='trilinear', align_corners=False))
        out = torch.add(out,t1)
        out = F.relu(F.interpolate(self.decoder5(out),scale_factor=(2, 2, 2),mode ='trilinear', align_corners=False))

        return self.final(out)


class UNext_S(nn.Module):

    """Lightweight 3D UNext variant tailored for memory-constrained deployments.

    Args:
        num_classes: Number of prediction channels.
        input_channels: Channels in the input CT volume.
        embed_dims: Reduced channel sizes for each encoder stage.
        mlp_ratio: Expansion ratio inside shift-MLP blocks.
        drop_rate: Dropout applied within MLP layers.
        drop_path_rate: Stochastic depth rate throughout the network.
        norm_layer: Normalization layer factory for token stages.
    """

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        embed_dims: Tuple[int, int, int] = (32, 64, 128),
        mlp_ratio: float = 1.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        
        stage3_channels = embed_dims[0]

        self.encoder1 = nn.Conv3d(input_channels, 8, 3, stride=1, padding=1)
        self.encoder2 = nn.Conv3d(8, 16, 3, stride=1, padding=1)
        self.encoder3 = nn.Conv3d(16, stage3_channels, 3, stride=1, padding=1)

        self.ebn1 = nn.BatchNorm3d(8)
        self.ebn2 = nn.BatchNorm3d(16)
        self.ebn3 = nn.BatchNorm3d(stage3_channels)
        
        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])

        self.dnorm3 = norm_layer(embed_dims[1])
        self.dnorm4 = norm_layer(embed_dims[0])

        dpr = torch.linspace(0, drop_path_rate, steps=2).tolist()

        self.block1 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[1],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[0],
                norm_layer=norm_layer,
            )
        ])

        self.block2 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[2],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[1],
                norm_layer=norm_layer,
            )
        ])

        self.dblock1 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[1],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[0],
                norm_layer=norm_layer,
            )
        ])

        self.dblock2 = nn.ModuleList([
            shiftedBlock(
                dim=embed_dims[0],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[1],
                norm_layer=norm_layer,
            )
        ])

        self.patch_embed3 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[0],
                      embed_dim=embed_dims[1])
        self.patch_embed4 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=embed_dims[1],
                      embed_dim=embed_dims[2])

        self.decoder1 = nn.Conv3d(embed_dims[2], embed_dims[1], 3, stride=1, padding=1)
        self.decoder2 = nn.Conv3d(embed_dims[1], embed_dims[0], 3, stride=1, padding=1)
        self.decoder3 = nn.Conv3d(embed_dims[0], 16, 3, stride=1, padding=1)
        self.decoder4 = nn.Conv3d(16, 8, 3, stride=1, padding=1)
        self.decoder5 = nn.Conv3d(8, 8, 3, stride=1, padding=1)

        self.dbn1 = nn.BatchNorm3d(embed_dims[1])
        self.dbn2 = nn.BatchNorm3d(embed_dims[0])
        self.dbn3 = nn.BatchNorm3d(16)
        self.dbn4 = nn.BatchNorm3d(8)
        
        self.final = nn.Conv3d(8, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        
        B = x.shape[0]
        ### Encoder
        ### Conv Stage

        ### Stage 1
        out = F.relu(F.max_pool3d(self.ebn1(self.encoder1(x)),2,2))
        t1 = out
        ### Stage 2
        out = F.relu(F.max_pool3d(self.ebn2(self.encoder2(out)),2,2))
        t2 = out
        ### Stage 3
        out = F.relu(F.max_pool3d(self.ebn3(self.encoder3(out)),2,2))
        t3 = out

        ### Tokenized MLP Stage
        ### Stage 4

        out,D,H,W = self.patch_embed3(out)
        for i, blk in enumerate(self.block1):
            out = blk(out, D, H, W)
        out = self.norm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        t4 = out

        ### Bottleneck

        out ,D,H,W= self.patch_embed4(out)
        for i, blk in enumerate(self.block2):
            out = blk(out, D, H, W)
        out = self.norm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        ### Stage 4

        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)),scale_factor=(2,2,2),mode ='trilinear', align_corners=False))
        
        out = torch.add(out,t4)
        _,_,D,H,W = out.shape
        out = out.flatten(2).transpose(1,2)
        for i, blk in enumerate(self.dblock1):
            out = blk(out, D, H, W)

        ### Stage 3
        
        out = self.dnorm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)),scale_factor=(2,2,2),mode ='trilinear', align_corners=False))
        out = torch.add(out,t3)
        _,_,D,H,W = out.shape
        out = out.flatten(2).transpose(1,2)
        
        for i, blk in enumerate(self.dblock2):
            out = blk(out, D, H, W)

        out = self.dnorm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)),scale_factor=(2,2,2),mode ='trilinear', align_corners=False))
        out = torch.add(out,t2)
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)),scale_factor=(2,2,2),mode ='trilinear', align_corners=False))
        out = torch.add(out,t1)
        out = F.relu(F.interpolate(self.decoder5(out),scale_factor=(2,2,2),mode ='trilinear', align_corners=False))

        return self.final(out)


#EOF