from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

from lightning import LightningModule
from monai.losses import DeepSupervisionLoss
import torch
from torch import nn
import torch.nn.functional as F

from rsip.src.config import AdditionalInputConfig
from rsip.src.data import CONTEXT_IMG, IMG, TRUE_SEG_INDICES, DETECTION_BOXES, DETECTION_BOX_MASK, LOSS, PRED_SEG_INDICES, PRED_SEG_PROBS
from rsip.src.utils.pytorch.losses import WeightedLossWrapper


SEGMENTATION_LOGITS = 'Segmentation'
DEEP_DETECTION_OUTPUTS = 'DeepDetectionOutputs'
DEEP_SEGMENTATION_LOGITS = 'DeepSegmentationLogits'


class AdditionalInputProcessor(nn.Module):
    """Build an optional, shape-preserving input channel for CPMNetV2."""

    def __init__(self, cfg: AdditionalInputConfig):
        super().__init__()
        self._cfg = cfg
        self._channel_count = 1
        if cfg.preprocess_with_conv:
            self._processing_block = nn.Sequential(
                nn.Conv3d(self._channel_count, self._channel_count, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(self._channel_count, self._channel_count, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
        else:
            self._processing_block = nn.Identity()

    @property
    def channel_count(self) -> int:
        return self._channel_count

    def forward(self, inp: Mapping[str, torch.Tensor] | torch.Tensor,
                tensor: torch.Tensor | None = None) -> torch.Tensor:
        if tensor is None:
            if not isinstance(inp, torch.Tensor):
                raise TypeError('Additional input processing requires an image tensor.')
            tensor, inp = inp, {}
        channels = self._cfg.build(inp, tensor)
        if not isinstance(channels, torch.Tensor):
            raise TypeError('Additional input builders must return a torch.Tensor.')
        if channels.shape != tensor.shape:
            raise ValueError(
                'Additional input builders must return a tensor with the same shape as the input, '
                f'got {tuple(channels.shape)} and {tuple(tensor.shape)}.')
        return self._processing_block(channels)


def _activation(name: str) -> nn.Module:
    if name == 'PReLU':
        return nn.PReLU()
    return {'ReLU': nn.ReLU, 'LeakyReLU': nn.LeakyReLU, 'ELU': nn.ELU}[name](inplace=True)


def _normalization(name: str, channels: int) -> nn.Module:
    if name == 'batchnorm':
        return nn.BatchNorm3d(channels, momentum=0.05)
    if name == 'instancenorm':
        return nn.InstanceNorm3d(channels, affine=True)
    if name == 'groupnorm':
        groups = max(channels // 8, 1)
        while channels % groups:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if name == 'none':
        return nn.Identity()
    raise ValueError(f'Unknown CPMNetV2 normalization {name!r}.')


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int | Sequence[int] = 1,
                 *, norm_type: str, act_type: str | None):
        padding = kernel_size // 2
        layers: list[nn.Module] = [nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)]
        layers.append(_normalization(norm_type, out_channels))
        if act_type is not None:
            layers.append(_activation(act_type))
        super().__init__(*layers)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 4, 1)
        self.layers = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(channels, hidden),
                                    nn.ReLU(inplace=True), nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.layers(x).view(x.shape[0], x.shape[1], 1, 1, 1)
        return x * weights


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, norm_type: str, act_type: str, se: bool = False):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, norm_type=norm_type, act_type=act_type)
        self.conv2 = ConvBlock(out_channels, out_channels, norm_type=norm_type, act_type=None)
        self.skip = nn.Identity() if in_channels == out_channels else ConvBlock(
            in_channels, out_channels, kernel_size=1, norm_type=norm_type, act_type=None)
        self.se = SqueezeExcitation(out_channels) if se else nn.Identity()
        self.activation = _activation(act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.se(self.conv2(self.conv1(x))) + self.skip(x))


def _stage(count: int, in_channels: int, out_channels: int, **kwargs: Any) -> nn.Sequential:
    return nn.Sequential(ResidualBlock(in_channels, out_channels, **kwargs), *[
        ResidualBlock(out_channels, out_channels, **kwargs) for _ in range(count - 1)
    ])


class DetectionHead(nn.Module):
    def __init__(self, channels: int, class_channels: int, *, norm_type: str, act_type: str):
        super().__init__()

        def tower(output_channels: int) -> nn.Sequential:
            return nn.Sequential(
                ConvBlock(channels, channels, norm_type=norm_type, act_type=act_type),
                ConvBlock(channels, channels, norm_type=norm_type, act_type=act_type),
                ConvBlock(channels, channels, norm_type=norm_type, act_type=act_type),
                nn.Conv3d(channels, output_channels, 3, padding=1),
            )

        self.cls = tower(class_channels)
        self.shape = tower(3)
        self.offset = tower(3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {'Cls': self.cls(x), 'Shape': self.shape(x), 'Offset': self.offset(x)}


class DenseSegmentationHead(nn.Module):
    """Memory-conscious dense decoder attached to the shared CPM feature pyramid."""

    def __init__(self, detection_channels: int, skip_channels: int, num_classes: int, *,
                 channels: int = 32, num_blocks: int = 2,
                 output_stride: Sequence[int], norm_type: str, act_type: str, se: bool):
        super().__init__()
        if channels <= 0 or num_blocks <= 0:
            raise ValueError('segmentation_head channels and num_blocks must be positive.')
        if len(output_stride) != 3 or any(stride <= 0 for stride in output_stride):
            raise ValueError('segmentation_head output_stride must contain three positive values.')
        self.up = nn.Sequential(
            nn.ConvTranspose3d(detection_channels, channels, 2, stride=2, bias=False),
            _normalization(norm_type, channels),
            _activation(act_type),
        )
        self.skip = ConvBlock(
            skip_channels, channels, kernel_size=1, norm_type=norm_type, act_type=act_type)
        self.refine = _stage(
            num_blocks, channels, channels, norm_type=norm_type, act_type=act_type, se=se)
        self.output_up = nn.Sequential(
            nn.ConvTranspose3d(channels, channels, tuple(output_stride), stride=tuple(output_stride), bias=False),
            _normalization(norm_type, channels),
            _activation(act_type),
        )
        self._interpolate_output = False
        self.logits = nn.Conv3d(channels, num_classes + 1, 1)

    def use_output_interpolation(self) -> None:
        """Preserve dense-head behavior from checkpoints predating ``output_up``."""
        self.output_up = nn.Identity()
        self._interpolate_output = True

    def forward(self, detection_features: torch.Tensor, skip_features: torch.Tensor,
                output_shape: Sequence[int]) -> torch.Tensor:
        features = self.refine(self.up(detection_features) + self.skip(skip_features))
        logits = self.logits(self.output_up(features))
        if self._interpolate_output:
            if logits.shape[-3:] != tuple(output_shape):
                logits = F.interpolate(
                    logits, size=tuple(output_shape), mode='trilinear', align_corners=False)
            return logits
        # Strided encoding rounds odd input sizes up. The learned decoder
        # restores that stride and removes only this trailing encoder padding.
        return logits[..., :output_shape[0], :output_shape[1], :output_shape[2]]


class D0SegmentationHead(nn.Module):
    """Dense segmentation refinement beginning from the full-resolution ``d0`` map."""

    def __init__(self, in_channels: int, num_classes: int, *, channels: int = 32,
                 num_blocks: int = 2, norm_type: str, act_type: str, se: bool):
        super().__init__()
        if channels <= 0 or num_blocks <= 0:
            raise ValueError('segmentation_head channels and num_blocks must be positive.')
        self.project = ConvBlock(
            in_channels, channels, kernel_size=1, norm_type=norm_type, act_type=act_type)
        self.refine = _stage(
            num_blocks, channels, channels, norm_type=norm_type, act_type=act_type, se=se)
        self.logits = nn.Conv3d(channels, num_classes + 1, 1)

    def forward(self, d0_features: torch.Tensor, output_shape: Sequence[int]) -> torch.Tensor:
        logits = self.logits(self.refine(self.project(d0_features)))
        if logits.shape[-3:] != tuple(output_shape):
            logits = F.interpolate(
                logits, size=tuple(output_shape), mode='trilinear', align_corners=False)
        return logits


class CPMNetV2Backbone(nn.Module):
    """Repo-native CPMNetV2 encoder/decoder with one dense detection scale."""

    def __init__(self, *, num_classes: int, in_channels: int = 1,
                 n_blocks: Sequence[int] = (2, 3, 3, 3),
                 n_filters: Sequence[int] = (64, 96, 128, 160), stem_filters: int = 32,
                 norm_type: str = 'groupnorm', head_norm: str = 'groupnorm', act_type: str = 'ReLU',
                 se: bool = False, first_stride: Sequence[int] = (2, 2, 2), cls_activation: str = 'sigmoid',
                 segmentation_head: Mapping[str, Any] | None = None,
                 downsample_rate: int = 4,
                 reduce_largest_feature_map_rate: float = 1.0,
                 deep_supervision: bool = False):
        super().__init__()
        if in_channels <= 0:
            raise ValueError('CPMNetV2 in_channels must be positive.')
        if len(n_blocks) != 4 or len(n_filters) != 4:
            raise ValueError('CPMNetV2 n_blocks and n_filters must contain four values.')
        if len(first_stride) != 3 or any(value <= 0 for value in first_stride):
            raise ValueError('CPMNetV2 first_stride must contain three positive values.')
        if cls_activation not in {'sigmoid', 'softmax'}:
            raise ValueError('CPMNetV2 cls_activation must be sigmoid or softmax.')
        if downsample_rate not in {1, 2, 4}:
            raise ValueError('CPMNetV2 downsample_rate must be one of 1, 2, or 4.')
        if not 0.0 < reduce_largest_feature_map_rate <= 1.0:
            raise ValueError(
                'CPMNetV2 reduce_largest_feature_map_rate must be in (0, 1].')
        self.num_classes = num_classes
        self.cls_activation = cls_activation
        self.downsample_rate = downsample_rate
        self.reduce_largest_feature_map_rate = reduce_largest_feature_map_rate
        common = dict(norm_type=norm_type, act_type=act_type, se=se)
        f0, f1, f2, f3 = n_filters
        self.stem = nn.Sequential(
            ConvBlock(in_channels, stem_filters, norm_type=norm_type, act_type=act_type),
            ConvBlock(stem_filters, f0, stride=tuple(first_stride), norm_type=norm_type, act_type=act_type),
        )
        self.stage1 = _stage(n_blocks[0], f0, f0, **common)
        self.down1 = nn.Sequential(nn.Conv3d(f0, f1, 2, stride=2, bias=False), _normalization(norm_type, f1), _activation(act_type))
        self.stage2 = _stage(n_blocks[1], f1, f1, **common)
        self.down2 = nn.Sequential(nn.Conv3d(f1, f2, 2, stride=2, bias=False), _normalization(norm_type, f2), _activation(act_type))
        self.stage3 = _stage(n_blocks[2], f2, f2, **common)
        self.down3 = nn.Sequential(nn.Conv3d(f2, f3, 2, stride=2, bias=False), _normalization(norm_type, f3), _activation(act_type))
        self.stage4 = _stage(n_blocks[3], f3, f3, **common)
        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(f3, f2, 2, stride=2, bias=False),
            _normalization(norm_type, f2),
            _activation(act_type),
        )
        self.skip3 = _stage(1, f2, f2, **common)
        self.decode3 = _stage(2, f2 * 2, f2, **common)
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(f2, f1, 2, stride=2, bias=False),
            _normalization(norm_type, f1),
            _activation(act_type),
        )
        self.skip2 = _stage(1, f1, f1, **common)
        self.decode2 = _stage(2, f1 * 2, f1, **common)
        class_channels = num_classes + 1 if cls_activation == 'softmax' else num_classes
        # ``d2`` has input / 4 resolution.  Decode it once to input / 2 or
        # twice for one detection prediction per input voxel when requested.
        if downsample_rate in {1, 2}:
            self.detection_up1 = nn.Sequential(
                nn.ConvTranspose3d(f1, f0, 2, stride=2, bias=False),
                _normalization(head_norm, f0),
                _activation(act_type),
            )
            self.detection_skip1 = _stage(1, f0, f0, **common)
            self.detection_decode1 = _stage(2, f0 * 2, f0, **common)
        else:
            self.detection_up1 = self.detection_skip1 = self.detection_decode1 = None
        if downsample_rate == 1:
            largest_feature_channels = max(
                1, round(f0 * reduce_largest_feature_map_rate))
            self.detection_up0 = nn.Sequential(
                nn.ConvTranspose3d(f0, largest_feature_channels, 2, stride=2, bias=False),
                _normalization(head_norm, largest_feature_channels),
                _activation(act_type),
            )
            self.detection_decode0 = _stage(
                1, largest_feature_channels, largest_feature_channels, **common)
            detection_channels = largest_feature_channels
        elif downsample_rate == 2:
            self.detection_up0 = self.detection_decode0 = None
            detection_channels = f0
        else:
            self.detection_up0 = self.detection_decode0 = None
            detection_channels = f1
        self.head = DetectionHead(detection_channels, class_channels, norm_type=head_norm, act_type=act_type)
        self.deep_supervision = bool(deep_supervision)
        self.deep_detection_head = (
            DetectionHead(f2, class_channels, norm_type=head_norm, act_type=act_type)
            if self.deep_supervision else None)
        self.segmentation_head = None
        # A reduced d0 is a new architecture.  Use it directly for dense
        # segmentation, while retaining the d2/x1 decoder for the full-width
        # d0 configuration so old rate-1 segmentation checkpoints remain
        # state-dict compatible and predict identically.
        self._segmentation_from_d0 = (
            downsample_rate == 1 and reduce_largest_feature_map_rate < 1.0)
        if segmentation_head is not None:
            head_kwargs = dict(segmentation_head)
            unknown = set(head_kwargs) - {'channels', 'num_blocks'}
            if unknown:
                raise ValueError(f'Unknown segmentation_head fields: {sorted(unknown)}.')

            if self._segmentation_from_d0:
                self.segmentation_head = D0SegmentationHead(
                    detection_channels, num_classes, norm_type=norm_type,
                    act_type=act_type, se=se, **head_kwargs)
            else:
                self.segmentation_head = DenseSegmentationHead(
                    f1, f0, num_classes, output_stride=first_stride,
                    norm_type=norm_type, act_type=act_type, se=se,
                    **head_kwargs,
                )
        self.deep_segmentation_head = (
            nn.Conv3d(f2, num_classes + 1, 1)
            if self.deep_supervision and self.segmentation_head is not None else None)

        self._initialize()

    @property
    def has_segmentation_head(self) -> bool:
        return self.segmentation_head is not None

    def _initialize(self) -> None:
        for layer in self.modules():
            if isinstance(layer, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(layer.weight)
        final_cls = self.head.cls[-1]
        final_shape = self.head.shape[-1]
        final_offset = self.head.offset[-1]
        nn.init.zeros_(final_cls.weight)
        nn.init.zeros_(final_shape.weight)
        nn.init.zeros_(final_offset.weight)
        nn.init.constant_(final_shape.bias, 0.5)
        nn.init.constant_(final_offset.bias, 0.05)
        if self.cls_activation == 'sigmoid':
            nn.init.constant_(final_cls.bias, -math.log(99.0))
        else:
            foreground_prior = 0.01 / max(self.num_classes, 1)
            nn.init.constant_(final_cls.bias, math.log(foreground_prior))
            with torch.no_grad():
                final_cls.bias[0] = math.log(0.99)
        if self.segmentation_head is not None:
            final_segmentation = self.segmentation_head.logits
            nn.init.normal_(final_segmentation.weight, mean=0.0, std=0.001)
            foreground_prior = 0.01 / max(self.num_classes, 1)
            nn.init.constant_(final_segmentation.bias, math.log(foreground_prior))
            with torch.no_grad():
                final_segmentation.bias[0] = math.log(0.99)
        if self.deep_segmentation_head is not None:
            nn.init.normal_(self.deep_segmentation_head.weight, mean=0.0, std=0.001)
            nn.init.constant_(self.deep_segmentation_head.bias, math.log(foreground_prior))
            with torch.no_grad():
                self.deep_segmentation_head.bias[0] = math.log(0.99)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x1 = self.stage1(self.stem(x))
        x2 = self.stage2(self.down1(x1))
        x3 = self.stage3(self.down2(x2))
        x4 = self.stage4(self.down3(x3))
        d3 = self.decode3(torch.cat((self.up3(x4), self.skip3(x3)), dim=1))
        d2 = self.decode2(torch.cat((self.up2(d3), self.skip2(x2)), dim=1))
        detection_features = d2
        if self.downsample_rate in {1, 2}:
            assert self.detection_up1 is not None and self.detection_skip1 is not None
            assert self.detection_decode1 is not None
            d1 = self.detection_decode1(torch.cat((
                self.detection_up1(d2), self.detection_skip1(x1)), dim=1))
            detection_features = d1
        if self.downsample_rate == 1:
            assert self.detection_up0 is not None and self.detection_decode0 is not None
            detection_features = self.detection_decode0(self.detection_up0(detection_features))
        output = self.head(detection_features)
        if self.segmentation_head is not None:
            if self._segmentation_from_d0:
                output[SEGMENTATION_LOGITS] = self.segmentation_head(
                    detection_features, x.shape[-3:])
            else:
                output[SEGMENTATION_LOGITS] = self.segmentation_head(d2, x1, x.shape[-3:])
        if self.training and self.deep_supervision:
            assert self.deep_detection_head is not None
            output[DEEP_DETECTION_OUTPUTS] = [self.deep_detection_head(d3)]
            if self.deep_segmentation_head is not None:
                output[DEEP_SEGMENTATION_LOGITS] = [self.deep_segmentation_head(d3)]
        return output


def make_anchors(feature: torch.Tensor, input_size: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    d, h, w = feature.shape[-3:]
    stride = feature.new_tensor([input_size[0] / d, input_size[1] / h, input_size[2] / w])
    axes = [torch.arange(size, device=feature.device, dtype=feature.dtype) for size in (d, h, w)]
    anchors = torch.cartesian_prod(*axes)
    return anchors, stride.expand(anchors.shape[0], 3)


def decode_dense(output: Mapping[str, torch.Tensor], input_size: Sequence[int], cls_activation: str) -> tuple[torch.Tensor, torch.Tensor]:
    cls, shape, offset = output['Cls'], output['Shape'], output['Offset']
    anchors, strides = make_anchors(cls, input_size)
    scores = cls.flatten(2).transpose(1, 2)
    scores = F.softmax(scores, dim=-1)[..., 1:] if cls_activation == 'softmax' else scores.sigmoid()
    shapes = shape.flatten(2).transpose(1, 2)
    offsets = offset.flatten(2).transpose(1, 2)
    centers = (anchors.unsqueeze(0) + offsets) * strides.unsqueeze(0)
    return scores, torch.cat((centers, 2.0 * shapes), dim=-1)


def box_iou_3d(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    lo1, hi1 = box[:3] - box[3:] / 2, box[:3] + box[3:] / 2
    lo2, hi2 = boxes[:, :3] - boxes[:, 3:] / 2, boxes[:, :3] + boxes[:, 3:] / 2
    intersection = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(dim=-1)
    union = box[3:].prod() + boxes[:, 3:].prod(dim=-1) - intersection
    return intersection / union.clamp_min(1e-7)


def nms_3d(boxes: torch.Tensor, scores: torch.Tensor, threshold: float, top_k: int) -> torch.Tensor:
    order = scores.argsort(descending=True)
    kept: list[torch.Tensor] = []
    while order.numel() and len(kept) < top_k:
        current = order[0]
        kept.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        order = remaining[box_iou_3d(boxes[current], boxes[remaining]) <= threshold]
    return torch.stack(kept) if kept else torch.empty(0, dtype=torch.long, device=boxes.device)


def decode_detections(output: Mapping[str, torch.Tensor], input_size: Sequence[int], *, cls_activation: str,
                      score_threshold: float, top_k: int, nms_threshold: float,
                      keep_per_class: int) -> list[torch.Tensor]:
    """Return rows [class_index, score, center_dhw, size_dhw] for each batch item."""
    scores, boxes = decode_dense(output, input_size, cls_activation)
    results = []
    for batch_index in range(scores.shape[0]):
        class_rows = []
        for class_index in range(scores.shape[-1]):
            class_scores = scores[batch_index, :, class_index]
            candidates = torch.where(class_scores >= score_threshold)[0]
            if candidates.numel() > top_k:
                candidates = candidates[class_scores[candidates].topk(top_k).indices]
            if not candidates.numel():
                continue
            keep = nms_3d(boxes[batch_index, candidates], class_scores[candidates], nms_threshold, keep_per_class)
            selected = candidates[keep]
            prefix = torch.stack((torch.full_like(class_scores[selected], float(class_index)), class_scores[selected]), dim=1)
            class_rows.append(torch.cat((prefix, boxes[batch_index, selected]), dim=1))
        results.append(torch.cat(class_rows) if class_rows else boxes.new_empty((0, 8)))
    return results


def rasterize_boxes(detections: Sequence[torch.Tensor], shape: Sequence[int], num_classes: int,
                    class_thresholds: Sequence[float] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(detections)
    probs = torch.zeros((batch_size, num_classes + 1, *shape), dtype=torch.float32,
                        device=detections[0].device if detections else 'cpu')
    indices = torch.zeros((batch_size, 1, *shape), dtype=torch.long, device=probs.device)
    best = torch.zeros((batch_size, *shape), dtype=torch.float32, device=probs.device)
    thresholds = class_thresholds or [0.0] * num_classes
    for batch_index, rows in enumerate(detections):
        for row in rows[rows[:, 1].argsort(descending=True)]:
            class_index, score = int(row[0]), float(row[1])
            if score < thresholds[class_index]:
                continue
            # Match original CPM filled-box bounds exactly.
            lower = torch.floor(row[2:5] - row[5:8] / 2).long().clamp_min(0)
            upper = torch.ceil(row[2:5] + row[5:8] / 2).long()
            upper = torch.minimum(upper, upper.new_tensor(shape))
            slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper))
            if any(sl.start >= sl.stop for sl in slices):
                continue
            probs[(batch_index, class_index + 1, *slices)] = torch.maximum(
                probs[(batch_index, class_index + 1, *slices)], probs.new_tensor(score))
            update = best[(batch_index, *slices)] < score
            best[(batch_index, *slices)][update] = score
            indices[(batch_index, 0, *slices)][update] = class_index + 1
    probs[:, 0] = 1.0 - probs[:, 1:].amax(dim=1)
    return indices, probs


def detection_boxes_mask(boxes: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Return a binary mask covering every valid training detection box.

    This deliberately uses ground-truth boxes rather than decoded predictions:
    the resulting hard mask is stable throughout training and does not sever
    segmentation gradients through a thresholded detector output.
    """
    if boxes.ndim != 3 or boxes.shape[-1] != 7:
        raise ValueError('Detection boxes must have shape [B, N, 7].')
    mask = boxes.new_zeros((boxes.shape[0], 1, *shape))
    shape_tensor = boxes.new_tensor(shape)
    for batch_index, sample_boxes in enumerate(boxes):
        for box in sample_boxes[sample_boxes[:, 6] >= 0]:
            lower = torch.floor(box[:3] - box[3:6] / 2).long().clamp_min(0)
            upper = torch.ceil(box[:3] + box[3:6] / 2).long()
            upper = torch.minimum(upper, shape_tensor.long())
            slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper))
            if all(axis.start < axis.stop for axis in slices):
                mask[(batch_index, 0, *slices)] = 1
    return mask


def finalize_detections(candidates: torch.Tensor, *, num_classes: int,
                        score_thresholds: Sequence[float],
                        nms_iou_threshold: float, top_k_per_class: int) -> torch.Tensor:
    """Apply the final per-class threshold, NMS, and output limit."""
    if len(score_thresholds) != num_classes:
        raise ValueError('score_thresholds must contain one value per foreground class.')
    retained = []
    for class_index, threshold in enumerate(score_thresholds):
        rows = candidates[(candidates[:, 0] == class_index) &
                          (candidates[:, 1] >= threshold)]
        if not len(rows):
            continue
        keep = nms_3d(
            rows[:, 2:8], rows[:, 1], nms_iou_threshold, top_k_per_class)
        retained.append(rows[keep])
    return torch.cat(retained) if retained else candidates.new_empty((0, 8))


def gate_semantic_segmentation(
    detections: Sequence[torch.Tensor],
    semantic_logits: torch.Tensor,
    *,
    box_expansion_factor: float,
    segmentation_weights: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[list[bool]]]:
    """Gate exclusive semantic predictions with retained detection proposals.

    The segmentation head has already assigned at most one semantic class to
    every voxel. Detection boxes do not resolve mask overlap here; they only
    decide which semantic voxels may reach the final output. A detection
    survives when its expanded box contains at least one voxel assigned to its
    class.
    """
    if semantic_logits.ndim != 5:
        raise ValueError(
            f'semantic_logits must have shape (B, C, D, H, W), got {tuple(semantic_logits.shape)}.')
    if len(detections) != semantic_logits.shape[0]:
        raise ValueError('detections and semantic_logits batch sizes must match.')
    if box_expansion_factor < 1.0:
        raise ValueError('box_expansion_factor must be at least 1.')

    probabilities = F.softmax(semantic_logits.float(), dim=1)
    weighted_probabilities = probabilities
    if segmentation_weights is not None:
        weights = probabilities.new_tensor(segmentation_weights)
        if weights.numel() != probabilities.shape[1]:
            raise ValueError(
                'segmentation_weights must match semantic prediction channels.')
        weighted_probabilities = probabilities * weights.view(1, -1, 1, 1, 1)
    # Resolve semantic class competition once, before applying detection boxes.
    # Consequently, overlapping boxes cannot assign a voxel to multiple classes.
    semantic_indices = weighted_probabilities.argmax(dim=1)

    # Outside all accepted proposals the final prediction is certain background.
    output_indices = torch.zeros(
        (semantic_logits.shape[0], 1, *semantic_logits.shape[-3:]),
        dtype=torch.long, device=semantic_logits.device,
    )
    output_probabilities = torch.zeros_like(probabilities)
    output_probabilities[:, 0] = 1.0
    survival: list[list[bool]] = []
    shape = semantic_logits.new_tensor(semantic_logits.shape[-3:], dtype=torch.long)

    # Process each scan independently because each scan may have a different
    # number of retained detections. The semantic head has already chosen one
    # class per voxel; this loop only decides which of those voxels are allowed
    # through a detection proposal's (expanded) box.
    for batch_index, rows in enumerate(detections):
        # Union of semantic voxels accepted by any surviving proposal in this
        # scan. A boolean union means overlapping proposals never overwrite one
        # another or change the semantic class chosen above.
        accepted_semantic_voxels = torch.zeros(
            semantic_logits.shape[-3:], dtype=torch.bool, device=semantic_logits.device)
        detection_survival = []

        # Detection counts are ragged across the batch. Processing one proposal
        # at a time also avoids materializing a potentially large
        # (num_detections, D, H, W) boolean tensor merely to compute survival.
        for row in rows:
            # Detection labels are zero-based, while channel/class 0 is the
            # semantic background. Shift the proposal label to the matching
            # semantic class index.
            class_label = int(row[0]) + 1
            # `row[2:5]` is the box centre and `row[5:8]` is its size. Expand
            # the size, then convert the continuous box to integer voxel bounds.
            expanded_size = row[5:8] * box_expansion_factor
            # Clip the box to the valid image range. `upper` is exclusive, so
            # the resulting slices use the normal [lower, upper) convention.
            lower = torch.floor(row[2:5] - expanded_size / 2).long().clamp_min(0)
            upper = torch.ceil(row[2:5] + expanded_size / 2).long()
            upper = torch.minimum(upper, shape)
            slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper))
            if any(axis.start >= axis.stop for axis in slices):
                # Clipping can leave no voxels on an axis (for example, when a
                # box is entirely outside the image). It cannot contain a
                # matching semantic voxel, so mark this proposal as rejected.
                detection_survival.append(False)
                continue

            # Keep only semantic voxels whose class agrees with this proposal.
            # Same-class overlapping proposals contribute to the same union;
            # they do not create or split instance masks.
            matching = semantic_indices[(batch_index, *slices)] == class_label
            survived = bool(matching.any())
            detection_survival.append(survived)
            if survived:
                # Add the matching voxels to the scan-wide union. Overlap with
                # another proposal is harmless: `|=` keeps accepted voxels and
                # does not create duplicate or competing output labels.
                accepted_view = accepted_semantic_voxels[slices]
                accepted_view |= matching

        # Every semantic voxel outside the accepted union becomes background;
        # voxels inside retain the class selected by the semantic head.
        selected = semantic_indices[batch_index].where(
            accepted_semantic_voxels, semantic_indices.new_zeros(()))
        output_indices[batch_index, 0] = selected
        if accepted_semantic_voxels.any():
            output_probabilities[batch_index, :, accepted_semantic_voxels] = probabilities[
                batch_index, :, accepted_semantic_voxels]
        survival.append(detection_survival)
    return output_indices, output_probabilities, survival


class CPMDetectionLoss(nn.Module):
    """Original CPMNetV2 dense target assignment and detection losses."""

    def __init__(self, *, positive_anchor_topk: int, component_weights: Mapping[str, float],
                 classification_balance: str = 'balanced',
                 anchor_ignore_ratio: int = 5, classification_alpha: float = 0.75,
                 classification_gamma: float = 2.0, classification_max_negatives: int = 10000,
                 classification_max_hard_negatives: int = 100, classification_negative_ratio: int = 100,
                 false_negative_weight: float = 4.0, false_negative_threshold: float = 0.8,
                 min_visible_box_fraction: float = 0.1, min_visible_box_volume_voxels: float = 15.0):
        super().__init__()
        if positive_anchor_topk <= 0 or anchor_ignore_ratio < 0:
            raise ValueError('positive_anchor_topk must be positive and anchor_ignore_ratio non-negative.')
        self.input_size: tuple[int, ...] | None = None
        self.num_classes: int | None = None
        self.cls_activation: str | None = None
        self.spacing: tuple[float, ...] | None = None
        self.topk = positive_anchor_topk
        self.component_weights = {name: float(component_weights[name]) for name in ('classification', 'shape', 'offset', 'iou')}
        self.classification_balance = classification_balance
        self.anchor_ignore_ratio = anchor_ignore_ratio
        self.classification_alpha = classification_alpha
        self.classification_gamma = classification_gamma
        self.classification_max_negatives = classification_max_negatives
        self.classification_max_hard_negatives = classification_max_hard_negatives
        self.classification_negative_ratio = classification_negative_ratio
        self.false_negative_weight = false_negative_weight
        self.false_negative_threshold = false_negative_threshold
        self.min_visible_box_fraction = min_visible_box_fraction
        self.min_visible_box_volume_voxels = min_visible_box_volume_voxels

    def bind(self, *, input_size: Sequence[int], num_classes: int,
             cls_activation: str, spacing: Sequence[float]) -> None:
        self.input_size = tuple(input_size)
        self.num_classes = num_classes
        self.cls_activation = cls_activation
        self.spacing = tuple(spacing)

    def _preprocess_targets(
        self, annotations: torch.Tensor, feature_shape: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        processed = torch.full_like(annotations, -1)
        assert self.input_size is not None and self.num_classes is not None
        ignore = annotations.new_zeros((annotations.shape[0], self.num_classes, *feature_shape))
        crop_size = annotations.new_tensor(self.input_size)
        for batch_index in range(annotations.shape[0]):
            kept = []
            for box in annotations[batch_index][annotations[batch_index, :, -1] > -1]:
                lower = torch.maximum(box[:3] - box[3:6] / 2.0, torch.zeros_like(box[:3]))
                upper = torch.minimum(box[:3] + box[3:6] / 2.0, crop_size)
                visible_size = (upper - lower).clamp_min(0)
                visible_volume = visible_size.prod()
                visible_fraction = visible_volume / box[3:6].prod().clamp_min(1e-7)
                if visible_volume > 0 and visible_fraction > self.min_visible_box_fraction \
                        and visible_volume >= self.min_visible_box_volume_voxels:
                    class_index = box[6].round().clamp(0, self.num_classes - 1)
                    kept.append(torch.cat((lower + visible_size / 2.0, visible_size, class_index.view(1))))
                    continue
                slices = tuple(slice(int(lo), int(torch.ceil(hi).item())) for lo, hi in zip(lower, upper))
                if all(axis.start < axis.stop for axis in slices):
                    ignore[(batch_index, slice(None), *slices)] = -1
            if kept:
                processed[batch_index, :len(kept)] = torch.stack(kept)
        return processed, ignore

    def _assign_targets(
        self, annotations: torch.Tensor, anchors: torch.Tensor, stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = annotations[:, :, -1] > -1
        assert self.num_classes is not None and self.spacing is not None and self.cls_activation is not None
        centers = annotations[:, :, :3] / stride.view(1, 1, 3)
        shapes = annotations[:, :, 3:6] / 2.0
        class_ids = annotations[:, :, -1].long().clamp(0, self.num_classes - 1)
        spacing = annotations.new_tensor(self.spacing).view(1, 1, 1, 3)
        distance = -(((centers.unsqueeze(2) - anchors.view(1, 1, -1, 3)) * spacing) ** 2).sum(-1)
        requested = (self.anchor_ignore_ratio + 1) * self.topk
        assigned_count = min(self.topk, anchors.shape[0])
        candidate_count = min(requested, anchors.shape[0])
        top_indices = distance.topk(candidate_count, dim=-1, largest=True, sorted=True).indices
        # Do not materialize one hot tensors here.  With a full-resolution
        # 128^3 detection map, one ignored candidate per target is already
        # 16 MiB (int64); the configured 25 candidates made this temporary
        # tensor exceed GPU memory.  ``topk`` indices are unique per target,
        # so direct scatter produces the same per-target anchor maps.
        positive_map = torch.zeros_like(distance)
        positive_map.scatter_(2, top_indices[:, :, :assigned_count], 1.0)
        ignore_map = torch.zeros_like(distance)
        ignore_map.scatter_(2, top_indices[:, :, assigned_count:], 1.0)
        positive_map.mul_(valid.unsqueeze(-1))
        ignore_map.mul_(valid.unsqueeze(-1))

        gt_index = positive_map.argmax(dim=1)
        batch_index = torch.arange(annotations.shape[0], device=annotations.device).view(-1, 1)
        flat_index = gt_index + batch_index * annotations.shape[1]
        target_offsets = centers.reshape(-1, 3)[flat_index] - anchors
        target_shapes = shapes.reshape(-1, 3)[flat_index]
        target_boxes = annotations[:, :, :6].reshape(-1, 6)[flat_index]
        target_classes = class_ids.reshape(-1)[flat_index]
        positive = positive_map.any(dim=1)
        ignored = ignore_map.any(dim=1)
        if self.cls_activation == 'softmax':
            target_scores = torch.zeros_like(positive, dtype=torch.long)
            target_scores[positive] = target_classes[positive] + 1
        else:
            target_scores = F.one_hot(target_classes, self.num_classes).to(annotations.dtype)
            target_scores = target_scores * positive.unsqueeze(-1)
            ignored = ignored.unsqueeze(-1).expand(-1, -1, self.num_classes)
        return target_offsets, target_shapes, target_boxes, target_scores, ignored

    def _sample_hard_negatives(self, losses: torch.Tensor, keep_count: int) -> torch.Tensor:
        sample_count = min(self.classification_max_negatives, losses.numel())
        if sample_count < losses.numel():
            indices = random.sample(range(losses.numel()), sample_count)
            losses = losses[torch.as_tensor(indices, device=losses.device)]
        keep_count = min(keep_count, losses.numel())
        return losses.topk(keep_count).values if keep_count else losses[:0]

    def _sigmoid_classification_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, ignored: torch.Tensor,
    ) -> torch.Tensor:
        batch_losses = []
        for pred, target, mask_ignore in zip(logits, targets, ignored):
            probability = pred.detach().sigmoid().clamp(1e-4, 1.0 - 1e-4)
            alpha = torch.where(target == 1, self.classification_alpha, 1.0 - self.classification_alpha)
            focal = torch.where(target == 1, 1.0 - probability, probability).pow(self.classification_gamma)
            losses = alpha * focal * F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            losses = torch.where(mask_ignore, 0.0, losses)
            positives = target == 1
            positive_count = positives.sum()
            losses = torch.where(
                positives & (probability < self.false_negative_threshold),
                losses * self.false_negative_weight,
                losses,
            )
            positive_loss = losses[positives]
            negative_loss = losses[target == 0]
            hard_count = (self.classification_negative_ratio * int(positive_count)) \
                if positive_count else self.classification_max_hard_negatives
            negative_loss = self._sample_hard_negatives(negative_loss, hard_count)
            if self.classification_balance == 'balanced':
                positive_term = positive_loss.mean() if positive_loss.numel() else pred.sum() * 0.0
                negative_term = negative_loss.mean() if negative_loss.numel() else pred.sum() * 0.0
                batch_losses.append(positive_term + negative_term)
            else:
                batch_losses.append(
                    (positive_loss.sum() + negative_loss.sum()) / positive_count.float().clamp_min(1.0))
        return torch.stack(batch_losses).mean()

    def _softmax_classification_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, ignored: torch.Tensor,
    ) -> torch.Tensor:
        batch_losses = []
        for pred, target, mask_ignore in zip(logits, targets, ignored):
            valid = ~mask_ignore
            if not valid.any():
                batch_losses.append(pred.sum() * 0.0)
                continue
            pred, target = pred[valid], target[valid]
            probability = pred.detach().softmax(-1).gather(1, target.view(-1, 1)).squeeze(1).clamp(1e-4, 1 - 1e-4)
            alpha = torch.where(target > 0, self.classification_alpha, 1.0 - self.classification_alpha)
            losses = alpha * (1.0 - probability).pow(self.classification_gamma) * F.cross_entropy(
                pred, target, reduction='none')
            positives = target > 0
            positive_count = positives.sum()
            positive_loss = losses[positives]
            hard_count = (self.classification_negative_ratio * int(positive_count)) \
                if positive_count else self.classification_max_hard_negatives
            negative_loss = self._sample_hard_negatives(losses[target == 0], hard_count)
            if self.classification_balance == 'balanced':
                positive_term = positive_loss.mean() if positive_loss.numel() else pred.sum() * 0.0
                negative_term = negative_loss.mean() if negative_loss.numel() else pred.sum() * 0.0
                batch_losses.append(positive_term + negative_term)
            else:
                batch_losses.append(
                    (positive_loss.sum() + negative_loss.sum()) / positive_count.float().clamp_min(1.0))
        return torch.stack(batch_losses).mean()

    @staticmethod
    def _diou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        lower1, upper1 = boxes1[:, :3] - boxes1[:, 3:] / 2, boxes1[:, :3] + boxes1[:, 3:] / 2
        lower2, upper2 = boxes2[:, :3] - boxes2[:, 3:] / 2, boxes2[:, :3] + boxes2[:, 3:] / 2
        intersection = (torch.minimum(upper1, upper2) - torch.maximum(lower1, lower2)).clamp_min(0).prod(-1) + 1e-7
        union = boxes1[:, 3:].prod(-1) + boxes2[:, 3:].prod(-1) - intersection
        iou = intersection / union
        enclosing_size = torch.maximum(upper1, upper2) - torch.minimum(lower1, lower2)
        center_distance = ((boxes1[:, :3] - boxes2[:, :3]) ** 2).sum(-1)
        return iou - center_distance / (enclosing_size.square().sum(-1) + 1e-7)

    def forward(self, output: Mapping[str, torch.Tensor], annotations: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = output['Cls'].flatten(2).transpose(1, 2)
        pred_shapes = output['Shape'].flatten(2).transpose(1, 2)
        pred_offsets = output['Offset'].flatten(2).transpose(1, 2)
        anchors, strides = make_anchors(output['Cls'], self.input_size)
        processed, boundary_ignore = self._preprocess_targets(annotations, output['Cls'].shape[-3:])
        target_offsets, target_shapes, target_boxes, target_scores, anchor_ignore = self._assign_targets(
            processed, anchors, strides[0])
        boundary_ignore = boundary_ignore.flatten(2).transpose(1, 2).bool()
        if self.cls_activation == 'softmax':
            ignored = anchor_ignore | boundary_ignore.any(-1)
            classification = self._softmax_classification_loss(logits, target_scores, ignored)
            positive = target_scores > 0
        else:
            ignored = anchor_ignore | boundary_ignore
            classification = self._sigmoid_classification_loss(logits, target_scores, ignored)
            positive = target_scores.sum(-1).bool()

        if not positive.any():
            zero = sum(output[name].sum() for name in ('Cls', 'Shape', 'Offset')) * 0.0
            return {'classification': classification, 'shape': zero, 'offset': zero, 'iou': zero}
        shape_loss = (pred_shapes[positive] - target_shapes[positive]).abs().mean()
        offset_loss = (pred_offsets[positive] - target_offsets[positive]).abs().mean()
        decoded = torch.cat(((anchors + pred_offsets) * strides, 2.0 * pred_shapes), dim=-1)
        iou_loss = -self._diou(decoded[positive], target_boxes[positive]).mean()
        return {'classification': classification, 'shape': shape_loss, 'offset': offset_loss, 'iou': iou_loss}


class DetectionSegmentationConsistencyLoss(nn.Module):
    """Encourage dense detector and semantic predictions to agree on GT masks.

    The loss operates on the product of foreground probabilities from the two
    heads.  A foreground voxel therefore has low loss only when *both* heads
    assign it high probability, while background voxels penalize a high score
    from either head.  It intentionally does not replace either head's native
    supervision.
    """

    def __init__(self, *, positive_weight: float = 1.0,
                 negative_weight: float = 1.0, focal_gamma: float = 0.0,
                 eps: float = 1e-6):
        super().__init__()
        if positive_weight < 0 or negative_weight < 0:
            raise ValueError('positive_weight and negative_weight must be non-negative.')
        if positive_weight == 0 and negative_weight == 0:
            raise ValueError('At least one consistency loss weight must be positive.')
        if focal_gamma < 0:
            raise ValueError('focal_gamma must be non-negative.')
        if not 0 < eps < 0.5:
            raise ValueError('eps must be in (0, 0.5).')
        self.positive_weight = float(positive_weight)
        self.negative_weight = float(negative_weight)
        self.focal_gamma = float(focal_gamma)
        self.eps = float(eps)

    def forward(self, detection_logits: torch.Tensor, segmentation_logits: torch.Tensor,
                target_indices: torch.Tensor, *, cls_activation: str) -> torch.Tensor:
        """Return a balanced foreground/background consistency loss.

        ``target_indices`` has shape ``(B, D, H, W)`` with zero as background.
        Detection logits may be lower resolution than semantic logits.
        """
        if detection_logits.ndim != 5 or segmentation_logits.ndim != 5:
            raise ValueError('Detection and segmentation logits must have shape (B, C, D, H, W).')
        if target_indices.shape != segmentation_logits.shape[:1] + segmentation_logits.shape[2:]:
            raise ValueError('target_indices must match the segmentation batch and spatial shape.')
        if segmentation_logits.shape[1] < 2:
            raise ValueError('Segmentation logits must include background and foreground channels.')
        num_classes = segmentation_logits.shape[1] - 1
        expected_detection_channels = num_classes + 1 if cls_activation == 'softmax' else num_classes
        if detection_logits.shape[1] != expected_detection_channels:
            raise ValueError(
                f'Detection logits have {detection_logits.shape[1]} channels; expected '
                f'{expected_detection_channels} for {cls_activation} activation.')
        if cls_activation not in {'softmax', 'sigmoid'}:
            raise ValueError('cls_activation must be softmax or sigmoid.')

        # Interpolating logits, then normalizing, preserves the detector's
        # class competition (rather than independently interpolating scores).
        if detection_logits.shape[-3:] != segmentation_logits.shape[-3:]:
            detection_logits = F.interpolate(
                detection_logits, size=segmentation_logits.shape[-3:],
                mode='trilinear', align_corners=False)
        detector_probs = (F.softmax(detection_logits, dim=1)[:, 1:]
                          if cls_activation == 'softmax' else detection_logits.sigmoid())
        segmentation_probs = F.softmax(segmentation_logits, dim=1)[:, 1:]
        # Keep the BCE input strictly inside (0, 1) without clamping, which
        # would otherwise zero gradients for confident agreeing predictions.
        agreement = detector_probs * segmentation_probs
        agreement = agreement * (1.0 - 2.0 * self.eps) + self.eps
        target = F.one_hot(target_indices.long(), num_classes=num_classes + 1)
        target = target.movedim(-1, 1)[:, 1:].to(agreement)

        bce = F.binary_cross_entropy(agreement, target, reduction='none')
        if self.focal_gamma:
            confidence = torch.where(target.bool(), agreement, 1.0 - agreement)
            bce = bce * (1.0 - confidence).pow(self.focal_gamma)
        positive = target.bool()
        negative = ~positive
        # Normalize positive and negative contributions independently so large
        # 3-D backgrounds cannot swamp the agreement signal.
        zero = agreement.sum() * 0.0
        positive_loss = bce[positive].mean() if positive.any() else zero
        negative_loss = bce[negative].mean() if negative.any() else zero
        return self.positive_weight * positive_loss + self.negative_weight * negative_loss


class CPMNetV2Module(LightningModule):
    def __init__(self, *, lr: float, weight_decay: float, num_classes: int, patch_size: Sequence[int],
                 spacing: Sequence[float], net_kwargs: Mapping[str, Any],
                 infer_kwargs: Mapping[str, Any],
                 losses: Sequence[tuple[float | Sequence[float], nn.Module]] = (),
                 scheduler_builder: Any = None,
                 mask_refinement_kwargs: Mapping[str, Any] | None = None,
                 segmentation_weights: Sequence[float] | None = None,
                 freeze_detection: bool = False,
                 additional_input_channels: Sequence[AdditionalInputConfig] = (),
                 deep_supervision_weight_mode: str | None = None,
                 using_context_patch_input: bool = False):
        super().__init__()
        self.save_hyperparameters(ignore=['losses', 'scheduler_builder'])
        self._lr = lr
        self._weight_decay = weight_decay
        self._num_classes = num_classes
        self._patch_size = tuple(patch_size)
        self._infer_kwargs = dict(infer_kwargs)
        self._mask_refinement_kwargs = (
            None if mask_refinement_kwargs is None else dict(mask_refinement_kwargs))
        self._segmentation_weights = (
            None if segmentation_weights is None else tuple(segmentation_weights))
        self._scheduler_builder = scheduler_builder
        self._freeze_detection = bool(freeze_detection)
        if deep_supervision_weight_mode not in {None, 'same', 'exp', 'two'}:
            raise ValueError('deep_supervision_weight_mode must be one of same, exp, two, or None.')
        self._deep_supervision_weight_mode = deep_supervision_weight_mode
        self._is_deep_supervision = deep_supervision_weight_mode is not None
        self._using_context_patch_input = using_context_patch_input
        net_kwargs = dict(net_kwargs)
        if 'in_channels' in net_kwargs:
            raise ValueError(
                'CPMNetV2 in_channels is derived from net.additional_input_channels and cannot be set in net_kwargs.')
        self._additional_input_processors = nn.ModuleList(
            AdditionalInputProcessor(cfg) for cfg in additional_input_channels)
        self._net = CPMNetV2Backbone(
            num_classes=num_classes,
            in_channels=1 + int(using_context_patch_input) + sum(processor.channel_count for processor in self._additional_input_processors),
            deep_supervision=self._is_deep_supervision,
            **net_kwargs,
        )
        self._detection_losses = nn.ModuleList()
        self._detection_loss_weights = []
        self._consistency_losses = nn.ModuleList()
        self._consistency_loss_weights = []
        self._segmentation_losses = nn.ModuleList()
        for weight, loss in losses:
            if isinstance(weight, (int, float)):
                if isinstance(loss, CPMDetectionLoss):
                    loss.bind(input_size=self._patch_size, num_classes=num_classes,
                              cls_activation=self._net.cls_activation, spacing=spacing)
                    self._detection_losses.append(loss)
                    self._detection_loss_weights.append(float(weight))
                    continue
                if isinstance(loss, DetectionSegmentationConsistencyLoss):
                    if not self._net.has_segmentation_head:
                        raise TypeError('DetectionSegmentationConsistencyLoss requires CPMNetV2 segmentation_head.')
                    self._consistency_losses.append(loss)
                    self._consistency_loss_weights.append(float(weight))
                    continue
                else:
                    raise TypeError(
                        'Scalar CPMNetV2 losses must be CPMDetectionLoss or '
                        f'DetectionSegmentationConsistencyLoss, got {type(loss).__name__}.')
            if not self._net.has_segmentation_head:
                raise TypeError('Class-vector losses require CPMNetV2 segmentation_head.')
            self._segmentation_losses.append(WeightedLossWrapper(
                [(weight, loss)], segmentation_channel_count=num_classes + 1))

        if self._net.has_segmentation_head and self._mask_refinement_kwargs is None:
            raise ValueError('CPMNetV2 segmentation_head requires mask_refinement_kwargs.')
        if not self._net.has_segmentation_head and self._mask_refinement_kwargs is not None:
            raise ValueError('mask_refinement_kwargs requires CPMNetV2 segmentation_head.')
        if self._freeze_detection:
            if not self._net.has_segmentation_head:
                raise ValueError('freeze_detection requires CPMNetV2 segmentation_head.')
            if not self._segmentation_losses:
                raise ValueError('freeze_detection requires a segmentation loss.')
            self._freeze_detection_path()

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True,
                        assign: bool = False):
        """Ignore training-only loss state when loading an inference module.

        Loss objects are intentionally omitted from saved Lightning
        hyperparameters.  Their buffers may nevertheless be present in an
        older checkpoint's state dict.  Remove only the entries for loss
        collections that this instance did not construct; model-weight keys
        remain strictly validated.
        """
        absent_loss_prefixes = tuple(
            prefix for prefix, modules in (
                ('_detection_losses.', self._detection_losses),
                ('_consistency_losses.', self._consistency_losses),
                ('_segmentation_losses.', self._segmentation_losses),
            )
            if not modules
        )
        if absent_loss_prefixes:
            state_dict = {
                key: value for key, value in state_dict.items()
                if not key.startswith(absent_loss_prefixes)
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def on_load_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        """Use the historical interpolation decoder when its weights are absent."""
        segmentation_head = self._net.segmentation_head
        state_dict = checkpoint.get('state_dict', {})
        if (isinstance(segmentation_head, DenseSegmentationHead)
                and not any(key.startswith('_net.segmentation_head.output_up.')
                            for key in state_dict)):
            segmentation_head.use_output_interpolation()

    def _freeze_detection_path(self) -> None:
        assert self._net.segmentation_head is not None
        for parameter in self._net.parameters():
            parameter.requires_grad_(False)
        for parameter in self._net.segmentation_head.parameters():
            parameter.requires_grad_(True)
        if self._net.deep_segmentation_head is not None:
            for parameter in self._net.deep_segmentation_head.parameters():
                parameter.requires_grad_(True)
        self._set_frozen_detection_mode(self.training)

    def _set_frozen_detection_mode(self, training: bool) -> None:
        if not self._freeze_detection:
            return
        assert self._net.segmentation_head is not None
        self._net.eval()
        self._net.segmentation_head.train(training)

    def train(self, mode: bool = True):
        super().train(mode)
        self._set_frozen_detection_mode(mode)
        return self

    def forward(self, inp: Mapping[str, torch.Tensor] | torch.Tensor) -> dict[str, torch.Tensor]:
        image = inp[IMG] if isinstance(inp, Mapping) else inp
        if image.shape[1] != 1:
            raise ValueError(
                f'CPMNetV2 expects one CT input channel before optional feature construction, got {image.shape[1]}.')
        values = [image]
        if self._using_context_patch_input:
            if not isinstance(inp, Mapping) or CONTEXT_IMG not in inp:
                raise ValueError('CPMNetV2 was configured with context patch input, but batch is missing context-image.')
            context = inp[CONTEXT_IMG]
            if context.shape != image.shape:
                raise ValueError('CPMNetV2 context patch must match the local CT patch shape.')
            values.append(context)
        if self._additional_input_processors:
            if isinstance(inp, Mapping):
                values.extend(processor(inp, image) for processor in self._additional_input_processors)
            else:
                values.extend(processor(image) for processor in self._additional_input_processors)
        return self._net(torch.cat(values, dim=1).float())

    def training_step(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self._step(batch, 'train')

    def validation_step(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self._step(batch, 'val')

    def _step(self, batch: Mapping[str, torch.Tensor], stage: str) -> dict[str, torch.Tensor]:
        output = self(batch)
        weighted_components: dict[str, torch.Tensor] = {}
        detection_outputs = [output] + list(output.get(DEEP_DETECTION_OUTPUTS, ()))
        deep_weights = self._deep_supervision_weights(len(detection_outputs))
        if not self._freeze_detection:
            for outer_weight, loss in zip(self._detection_loss_weights, self._detection_losses):
                assert isinstance(loss, CPMDetectionLoss)
                for level, (deep_weight, detection_output) in enumerate(zip(deep_weights, detection_outputs)):
                    components = loss(detection_output, batch[DETECTION_BOXES])
                    for name, value in components.items():
                        weighted = value * outer_weight * loss.component_weights[name] * deep_weight
                        key = name if level == 0 else f'{name}_deep_{level}'
                        weighted_components[key] = weighted_components.get(key, value.new_zeros(())) + weighted

        segmentation_loss = output['Cls'].sum() * 0.0
        if self._segmentation_losses:
            target_indices = batch[TRUE_SEG_INDICES].squeeze(1).long()
            target = F.one_hot(
                target_indices, num_classes=self._num_classes + 1,
            ).movedim(-1, 1).to(output[SEGMENTATION_LOGITS])
            for loss in self._segmentation_losses:
                assert isinstance(loss, WeightedLossWrapper)
                segmentation_batch = dict(batch)
                segmentation_batch[DETECTION_BOX_MASK] = detection_boxes_mask(
                    batch[DETECTION_BOXES], target.shape[2:])
                loss.set_batch(segmentation_batch)
                segmentation_outputs = [output[SEGMENTATION_LOGITS]] + list(output.get(DEEP_SEGMENTATION_LOGITS, ()))
                if len(segmentation_outputs) == 1:
                    segmentation_loss = segmentation_loss + loss(segmentation_outputs[0], target)
                else:
                    segmentation_loss = segmentation_loss + DeepSupervisionLoss(
                        loss, self._deep_supervision_weight_mode)(segmentation_outputs, target)

        consistency_loss = output['Cls'].sum() * 0.0
        if self._consistency_losses:
            target_indices = batch[TRUE_SEG_INDICES].squeeze(1).long()
            for weight, loss in zip(self._consistency_loss_weights, self._consistency_losses):
                consistency_loss = consistency_loss + weight * loss(
                    output['Cls'], output[SEGMENTATION_LOGITS], target_indices,
                    cls_activation=self._net.cls_activation)

        total = segmentation_loss + consistency_loss
        for value in weighted_components.values():
            total = total + value
        for name, value in weighted_components.items():
            self.log(f'{stage}/{name}_loss', value, on_epoch=True, batch_size=batch[IMG].shape[0])
        if self._net.has_segmentation_head:
            self.log(
                f'{stage}/segmentation_loss', segmentation_loss,
                on_epoch=True, batch_size=batch[IMG].shape[0],
            )
        if self._consistency_losses:
            self.log(
                f'{stage}/detection_segmentation_consistency_loss', consistency_loss,
                on_epoch=True, batch_size=batch[IMG].shape[0],
            )
        detections = decode_detections(
            output, self._patch_size, cls_activation=self._net.cls_activation,
            score_threshold=float(self._infer_kwargs['candidate_score_threshold']),
            top_k=int(self._infer_kwargs['candidate_top_k']),
            nms_threshold=float(self._infer_kwargs['candidate_nms_iou_threshold']),
            keep_per_class=int(self._infer_kwargs['candidate_keep_per_class']),
        )
        if self._net.has_segmentation_head:
            thresholds = self._score_thresholds()
            detections = [
                finalize_detections(
                    rows,
                    num_classes=self._num_classes,
                    score_thresholds=thresholds,
                    nms_iou_threshold=float(self._infer_kwargs['final_nms_iou_threshold']),
                    top_k_per_class=int(self._infer_kwargs['final_top_k_per_class']),
                )
                for rows in detections
            ]
            assert self._mask_refinement_kwargs is not None
            indices, probs, _ = gate_semantic_segmentation(
                detections,
                output[SEGMENTATION_LOGITS],
                box_expansion_factor=float(
                    self._mask_refinement_kwargs['box_expansion_factor']),
                segmentation_weights=self._segmentation_weights,
            )
        else:
            indices, probs = rasterize_boxes(
                detections, self._patch_size, self._num_classes)
        return {
            LOSS: total,
            PRED_SEG_INDICES: indices,
            PRED_SEG_PROBS: probs,
            **({'segmentation-loss': segmentation_loss}
               if self._net.has_segmentation_head else {}),
            **{f'{name}-loss': value for name, value in weighted_components.items()},
        }

    def _deep_supervision_weights(self, levels: int) -> list[float]:
        if not self._is_deep_supervision:
            return [1.0] * levels
        return DeepSupervisionLoss(nn.Identity(), self._deep_supervision_weight_mode).get_weights(levels)

    def _score_thresholds(self) -> tuple[float, ...]:
        configured = self._infer_kwargs['final_score_threshold']
        if isinstance(configured, (int, float)):
            return (float(configured),) * self._num_classes
        thresholds = tuple(float(value) for value in configured)
        if len(thresholds) != self._num_classes:
            raise ValueError('final_score_threshold must contain one value per class.')
        return thresholds

    def configure_optimizers(self):
        trainable_parameters = [
            parameter for parameter in self.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError('CPMNetV2 has no trainable parameters.')
        optimizer = torch.optim.AdamW(
            trainable_parameters, lr=self._lr, weight_decay=self._weight_decay)
        if self._scheduler_builder is None:
            return optimizer
        return {'optimizer': optimizer, 'lr_scheduler': self._scheduler_builder(optimizer)}
