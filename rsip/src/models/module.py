from typing import Iterable, Tuple, Optional, Literal, Sequence, Callable, List, Dict, Any, Union
import torch
import torch.nn as nn
from lightning import LightningModule
from monai.networks.nets import DynUNet, MedNeXt
from monai.networks.layers import GaussianFilter
from monai.losses import DeepSupervisionLoss
from monai.networks import one_hot

from rsip.src.typings import TensorDict
from rsip.src.utils.pytorch import WeightedLossWrapper, binarize
from rsip.src.utils.label_utils import remap_segmentation_labels
from rsip.src.utils.volumes import normalize_ct_intensities
from rsip.src.data import IMG, CONTEXT_IMG, TRUE_SEG_INDICES, PRED_SEG_INDICES, PRED_SEG_PROBS, LOSS, SAMPLE_LABEL_WEIGHTS
from rsip.src.utils.io import write_nifties
from rsip.src.models.backbones.unext_archs import UNext, UNext_S
from rsip.src.constants import NetType
from rsip.src.config import AdditionalInputConfig



class SegmentationModule(LightningModule):
    def __init__(self,
                 lr: float,
                 num_output_channels: int,
                 net_type: Union[NetType, str],
                 ignore_empty_channels: bool,
                 deep_supervision_weight_mode: Optional[Literal["same", "exp", "two"]],
                 weight_decay: float = 0,
                 net_kwargs: Optional[Dict[str, Any]] = None,
                 losses: Optional[Iterable[Tuple[float, torch.nn.Module]]] = None,
                 augmentations: Optional[Sequence[Tuple[float, Callable[[TensorDict], None]]]] = None,
                 using_input_seg: bool = False,
                 using_context_patch_input: bool = False,
                 additional_input_channels: Optional[Sequence[AdditionalInputConfig]] = None,
                 smooth_gt_masks: bool = False,
                 binary_mode: bool = False,
                 num_segmentation_channels: Optional[int] = None,
                 target_segmentation_label_indices: Optional[Sequence[int]] = None):
        super().__init__()
        self.save_hyperparameters(ignore=['losses', 'augmentations'])

        self._deep_supervision_weight_mode = deep_supervision_weight_mode
        self._is_deep_supervision = self._deep_supervision_weight_mode is not None

        self._weight_decay = weight_decay
        self._lr = lr
        self._num_output_channels = num_output_channels
        self._num_segmentation_channels = (
            num_output_channels if num_segmentation_channels is None else num_segmentation_channels)
        if self._num_segmentation_channels <= 0:
            raise ValueError(f'num_segmentation_channels must be positive, got {self._num_segmentation_channels}')
        if self._num_segmentation_channels > self._num_output_channels:
            raise ValueError(
                'num_segmentation_channels cannot exceed num_output_channels, '
                f'got {self._num_segmentation_channels} > {self._num_output_channels}')
        self._binary_mode = binary_mode
        self._target_segmentation_label_indices = tuple(target_segmentation_label_indices or ())
        if using_input_seg:
            raise ValueError('Checkpoint requested deprecated input_seg support, which was removed with the ROI pipeline.')
        self._using_context_patch_input = using_context_patch_input
        self._smooth_gt_masks = smooth_gt_masks
        additional_input_channels = tuple(additional_input_channels or ())
        self._additional_input_processors = nn.ModuleList(
            [AdditionalInputProcessor(cfg) for cfg in additional_input_channels]
        )
        
        if self._smooth_gt_masks:
            self._gaussian_filter = GaussianFilter(spatial_dims=3, sigma=1.0, truncated=2.0)
        
        self._augmentations: List[Tuple[float, Callable[[TensorDict], None]]] = [] if augmentations is None else list(augmentations)

        self._net = self._build_network(net_type, net_kwargs)
        if losses is not None:
            losses = list(losses)

        self._loss = None
        self._weighted_loss: Optional[WeightedLossWrapper] = None

        if losses:
            #if ignore_empty_channels:
            #    losses = [(weight, IgnoreEmptyChannelsLossWrapper(loss)) for weight, loss in losses]

            try:
                self._weighted_loss = WeightedLossWrapper(
                    losses,
                    ignore_empty_channels,
                    binary_mode=self._binary_mode,
                    segmentation_channel_count=self._num_segmentation_channels,
                )
            except TypeError as exc:
                if 'segmentation_channel_count' not in str(exc):
                    raise
                self._weighted_loss = WeightedLossWrapper(
                    losses,
                    ignore_empty_channels,
                    binary_mode=self._binary_mode,
                )
            loss_module: nn.Module = self._weighted_loss

            if self._is_deep_supervision:
                loss_module = DeepSupervisionLoss(loss_module, self._deep_supervision_weight_mode)

            self._loss = loss_module


    def forward(self, inp: TensorDict) -> torch.Tensor:
        tensor = inp[IMG].clone()  # We clone because otherwise we get a normalized image in the lightning callback

        tensor = tensor.to(torch.float32)

        self._run_pre_normalization_sanity_checks(inp, tensor)

        tensor[:, 0, ...] = normalize_ct_intensities(tensor[:, 0, ...])

        if self._using_context_patch_input:
            context_tensor = self._prepare_context_tensor(inp, tensor)
            tensor = torch.cat([tensor, context_tensor], dim=1)

        if len(self._additional_input_processors) > 0:
            extra_channels = [processor(inp, tensor) for processor in self._additional_input_processors]
            tensor = torch.cat([tensor] + extra_channels, dim=1)

        # Limit automatic mixed precision to unmanaged CUDA inference. Training
        # and caller-provided autocast contexts retain their precision policy.
        if (tensor.is_cuda and not self.training and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled('cuda')):
            with torch.autocast('cuda', dtype=torch.float16):
                logits = self._net(tensor).float()
        else:
            logits = self._net(tensor)
        return logits

    def _prepare_context_tensor(self, inp: TensorDict, image_tensor: torch.Tensor) -> torch.Tensor:
        if CONTEXT_IMG not in inp:
            raise ValueError(f'SegmentationModule was configured with context patch input, but batch is missing {CONTEXT_IMG!r}.')

        context_tensor = inp[CONTEXT_IMG].clone().to(torch.float32)
        if context_tensor.ndim != image_tensor.ndim:
            raise ValueError(
                'Context patch input must have the same number of dimensions as the image input, '
                f'got {tuple(context_tensor.shape)} and {tuple(image_tensor.shape)}.'
            )
        if context_tensor.shape[1] != 1:
            raise ValueError(f'Context patch input must have exactly one channel, got shape {tuple(context_tensor.shape)}.')
        if context_tensor.shape[0] != image_tensor.shape[0] or context_tensor.shape[2:] != image_tensor.shape[2:]:
            raise ValueError(
                'Context patch input must match image batch and spatial shape, '
                f'got {tuple(context_tensor.shape)} and {tuple(image_tensor.shape)}.'
            )

        context_tensor[:, 0, ...] = normalize_ct_intensities(context_tensor[:, 0, ...])
        return context_tensor

    def training_step(self, batch: TensorDict) -> TensorDict:
        return self._step(batch)

    def validation_step(self, batch: TensorDict) -> TensorDict:
        return self._step(batch)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self._lr, weight_decay=self._weight_decay)
        lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
        return [optimizer], [lr_scheduler]

    def _step(self, batch: TensorDict) -> TensorDict:
        if self._loss is None:
            raise TypeError('Trying to compute loss when no loss function was set.')

        # Online Augmentation
        if self.training:
            for probability, augmentation in self._augmentations:
                if probability <= 0:
                    continue
                if probability >= 1:
                    augmentation(batch)
                    continue

                ref_tensor = next(iter(batch.values()))
                batch_size = ref_tensor.shape[0]
                augment_mask = torch.rand(batch_size, device=ref_tensor.device) < probability

                if not augment_mask.any():
                    continue
                if augment_mask.all():
                    augmentation(batch)
                    continue

                sub_batch = {key: tensor[augment_mask] for key, tensor in batch.items() if torch.is_tensor(tensor)}
                augmentation(sub_batch)
                for key, tensor in sub_batch.items():
                    batch[key][augment_mask] = tensor

        # Possibly binarize groundtruth
        binary_mode = getattr(self, '_binary_mode', False)
        num_segmentation_channels = getattr(self, '_num_segmentation_channels', self._num_output_channels)
        target_label_indices = getattr(self, '_target_segmentation_label_indices', ())
        target_true_indices = batch[TRUE_SEG_INDICES].to(torch.long)
        if target_label_indices:
            target_true_indices = remap_segmentation_labels(
                target_true_indices, target_label_indices)

        if binary_mode or num_segmentation_channels == 2:
            target_true_indices = binarize(target_true_indices)


        # Validation check: for binary mode, allow 0 or 1; for multi-class, check against num_output_channels
        if binary_mode:
            max_allowed_label = 1
        else:
            max_allowed_label = num_segmentation_channels - 1
        
        if torch.min(target_true_indices) < 0 or torch.max(target_true_indices) > max_allowed_label:
            print('after aug labels err:', batch['filename'][0] if 'filename' in batch else 'unknown')


        #debug_dir = '/workspace/debug/debug_patches/'+Path(batch['filename'][0]).parent.name
        debug_dir = None
        if debug_dir is not None:
            filenames = {IMG: debug_dir+'/img.nii.gz',
                         TRUE_SEG_INDICES: debug_dir+'/true-seg.nii.gz'}
            sample = batch.copy()
            sample[IMG] = sample[IMG][0]
            sample[TRUE_SEG_INDICES] = sample[TRUE_SEG_INDICES][0]
            sample['affine'] = sample['affine'][0]
            if sample['affine'].ndim > 3:
                print('wrong affine')

            write_nifties(filenames, sample , 'affine')

                

        # Update sample-wise class weights if configured
        if self._weighted_loss is not None:
            self._weighted_loss.set_sample_label_weights(batch.get(SAMPLE_LABEL_WEIGHTS))
            if hasattr(self._weighted_loss, 'set_batch'):
                self._weighted_loss.set_batch(batch)  # Pass batch for losses that need it (e.g., MaskedDiceLoss)

        # Network forward
        y_pred = self(batch)

        # Loss computation
        if self.training and self._is_deep_supervision:
            y_pred_for_loss = torch.unbind(y_pred, dim=1)
            y_pred = y_pred[:, 0, ...]  # The first output is the main head, followed by the deep-supervision heads
        else:
            y_pred_for_loss = y_pred

        if binary_mode:
            # For binary mode: convert indices to float mask (no one-hot)
            y_true = (target_true_indices > 0).to(y_pred.dtype)
        else:
            y_true = one_hot(target_true_indices, num_segmentation_channels).to(y_pred.dtype)
        if self._smooth_gt_masks:
            y_true = self._smooth_gt_for_loss(y_true)

        loss = self._loss(y_pred_for_loss, y_true)

        # Convert logits to probabilities for output (loss already applied its own softmax/sigmoid internally)
        # Pack results in a dict
        segmentation_logits = y_pred[:, :num_segmentation_channels]
        if binary_mode:
            # For binary mode: y_pred is logits, apply sigmoid for probs and threshold
            pred_probs = torch.sigmoid(segmentation_logits)
            prob_thresh = 0.5
            pred_indices = (pred_probs > prob_thresh).to(torch.uint8)
        else:
            pred_probs = torch.nn.functional.softmax(segmentation_logits, dim=1)
            pred_indices = torch.argmax(segmentation_logits, dim=1, keepdim=True)
        return {LOSS: loss, PRED_SEG_PROBS: pred_probs, PRED_SEG_INDICES: pred_indices}

    def _build_network(self, net_type: Union[NetType, str], net_kwargs: Optional[Dict[str, Any]]) -> torch.nn.Module:
        """Instantiate the requested network using a normalized NetType enum."""
        net_kwargs = dict(net_kwargs or {})  # copy to avoid mutating caller config
        in_channels = 1 + int(getattr(self, '_using_context_patch_input', False)) + self._count_additional_channels()

        if isinstance(net_type, NetType):
            net_type_enum = net_type
        else:
            try:
                net_type_enum = NetType(net_type.lower())
            except ValueError as exc:
                valid = ', '.join(nt.value for nt in NetType)
                raise ValueError(f'Unsupported net_type "{net_type}". Expected one of: {valid}.') from exc

        if net_type_enum is NetType.MED_NEXT:
            net_kwargs.setdefault('spatial_dims', 3)
            net_kwargs['in_channels'] = in_channels
            net_kwargs['out_channels'] = self._num_output_channels
            net_kwargs.setdefault('deep_supervision', self._is_deep_supervision)
            return MedNeXt(**net_kwargs)

        if net_type_enum is NetType.DYN_UNET:
            if 'filters' not in net_kwargs:
                raise ValueError('DynUNet configuration requires "filters" inside net.kwargs.')
            num_blocks = len(net_kwargs['filters'])
            return DynUNet(spatial_dims=net_kwargs.get('spatial_dims', 3),
                           in_channels=in_channels,
                           out_channels=self._num_output_channels,
                           kernel_size=net_kwargs.get('kernel_size', (3,) * num_blocks),
                           strides=net_kwargs.get('strides', (1,) + (2,) * (num_blocks - 1)),
                           upsample_kernel_size=net_kwargs.get('upsample_kernel_size', (2,) * (num_blocks - 1)),
                           deep_supr_num=net_kwargs.get('deep_supr_num', (num_blocks - 2 if self._is_deep_supervision else 1)),
                           deep_supervision=self._is_deep_supervision,
                           dropout=net_kwargs.get('dropout', 0.0),
                           **net_kwargs)

        if net_type_enum in (NetType.UNEXT, NetType.UNEXT_SMALL):
            backbone_cls = UNext if net_type_enum is NetType.UNEXT else UNext_S
            net_kwargs['input_channels'] = in_channels
            net_kwargs['num_classes'] = self._num_output_channels
            return backbone_cls(**net_kwargs)

        raise ValueError(f'Unsupported net_type "{net_type_enum}"')


    def _run_pre_normalization_sanity_checks(self, batch: TensorDict, tensor: torch.Tensor) -> None:
        if tensor.ndim < 2 or tensor.shape[1] == 0:
            raise ValueError('SegmentationModule expected at least one channel before normalization but received tensor with shape '
                             f'{tuple(tensor.shape)}')

        ct_channel = tensor[:, 0, ...].detach()
        labels_present = TRUE_SEG_INDICES in batch
        filenames = batch.get('filename') if hasattr(batch, 'get') else None
        binary_mode = getattr(self, '_binary_mode', False)
        num_segmentation_channels = getattr(self, '_num_segmentation_channels', self._num_output_channels)
        target_label_indices = getattr(self, '_target_segmentation_label_indices', ())
        expected_labels = (0, 1) if binary_mode else tuple(range(num_segmentation_channels))

        for sample_idx in range(ct_channel.shape[0]):
            sample_name = self._resolve_sample_name(filenames, sample_idx)
            sample_ct = ct_channel[sample_idx]
            hu_min = float(sample_ct.min())
            hu_max = float(sample_ct.max())
            if hu_min < -1500 or hu_max > 100000:
                print(f'[SegmentationModule] HU range issue for {sample_name}: min={hu_min:.1f}, max={hu_max:.1f}')

            unique_value_count = torch.unique(sample_ct).numel()
            if unique_value_count <= 500:
                print(f'[SegmentationModule] HU quantization suspected for {sample_name}: unique_values={int(unique_value_count)}')

            if labels_present:
                label_tensor = batch[TRUE_SEG_INDICES][sample_idx].detach()
                if target_label_indices:
                    label_tensor = remap_segmentation_labels(
                        label_tensor, target_label_indices)
                unique_labels = set(torch.unique(label_tensor).tolist())
                missing = [label for label in expected_labels if label not in unique_labels]
                if missing:
                    print(f'[SegmentationModule] Missing labels for {sample_name}: missing={missing}, present={sorted(unique_labels)}')

    @staticmethod
    def _resolve_sample_name(filenames: Optional[Sequence[Any]], index: int) -> str:
        if not filenames:
            return f'sample_{index}'

        try:
            candidate = filenames[index]
        except Exception:
            return f'sample_{index}'

        if isinstance(candidate, (list, tuple)) and candidate:
            candidate = candidate[0]

        return str(candidate)



    def _count_additional_channels(self) -> int:
        return sum(proc.channel_count for proc in self._additional_input_processors)
    

    def _smooth_gt_for_loss(self, y_true: torch.Tensor) -> torch.Tensor:
        """Apply mild 3D Gaussian smoothing to stabilize the loss signal.
        
        Uses GaussianFilter with per-channel processing to prevent mixing between labels,
        and applies maximum to ensure smoothed values never decrease below original.
        """
        if y_true.ndim != 5:
            return y_true

        # Apply Gaussian smoothing per channel (prevents mixing between labels)
        num_channels = y_true.shape[1]
        smoothed = torch.cat([
            self._gaussian_filter(y_true[:, i:i+1, ...])
            for i in range(num_channels)
        ], dim=1)

        # Ensure smoothed values never go below original (one-way dilation)
        return torch.maximum(smoothed, y_true)


class AdditionalInputProcessor(nn.Module):
    def __init__(self, cfg: AdditionalInputConfig):
        super().__init__()
        self._cfg = cfg
        # Every builder contributes one input-shaped tensor, so the network can
        # be constructed without knowing anything about the builder itself.
        self._channel_count = 1

        if getattr(cfg, 'preprocess_with_conv', False):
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

    def forward(self, inp: TensorDict | torch.Tensor,
                tensor: torch.Tensor | None = None) -> torch.Tensor:
        # Tensor-only calls remain useful for isolated processor tests.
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
