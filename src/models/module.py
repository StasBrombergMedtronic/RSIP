from typing import Iterable, Tuple, Optional, Literal, Sequence, Callable, List
import torch
from lightning import LightningModule
from monai.networks.nets import DynUNet
from monai.losses import DeepSupervisionLoss
from monai.networks import one_hot
from pathlib import Path

from src.typings import TensorDict
from src.utils.probabilistic import apply_with_prob
from src.utils.pytorch import WeightedLossWrapper, binarize, IgnoreEmptyChannelsLossWrapper
from src.utils.volumes import normalize_ct_intensities
from src.data import IMG, TRUE_SEG_INDICES, PRED_SEG_INDICES, PRED_SEG_PROBS, LOSS, INPUT_SEG_INDICES
from src.utils.io import write_nifties



class SegmentationModule(LightningModule):
    def __init__(self,
                 lr: float,
                 num_output_channels: int,
                 deep_supervision_weight_mode: Optional[Literal["same", "exp", "two"]],
                 ignore_empty_channels: bool,
                 losses: Optional[Iterable[Tuple[float, torch.nn.Module]]] = None,
                 augmentations: Optional[Sequence[Tuple[float, Callable[[TensorDict], None]]]] = None,
                 using_input_seg: bool = False,
                 **net_kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=['losses', 'augmentations'])

        self._deep_supervision = (deep_supervision_weight_mode is not None)
        num_blocks = len(net_kwargs['filters'])
        self._net = DynUNet(spatial_dims=3,
                            in_channels=(1 + using_input_seg),
                            out_channels=num_output_channels,
                            kernel_size=(3,) * (num_blocks),
                            strides=(1,) + (2,) * (num_blocks - 1),
                            upsample_kernel_size=(2,) * (num_blocks - 1),
                            deep_supr_num=(num_blocks - 2 if self._deep_supervision else 1),
                            deep_supervision=self._deep_supervision,
                            dropout=0.0,  # We explicitly disable dropout because the monai implementation uses pixel-wise dropout (instead of channel-wise)
                            **net_kwargs)

        if losses is not None:
            losses = list(losses)

        if losses:
            #if ignore_empty_channels:
            #    losses = [(weight, IgnoreEmptyChannelsLossWrapper(loss)) for weight, loss in losses]

            self._loss = WeightedLossWrapper(losses, ignore_empty_channels)

            if self._deep_supervision:
                self._loss = DeepSupervisionLoss(self._loss, deep_supervision_weight_mode)
        else:
            self._loss = None

        self._augmentations: List[Tuple[float, Callable[[TensorDict], None]]] = [] if augmentations is None else list(augmentations)
        self._lr = lr
        self._num_output_channels = num_output_channels
        self._using_input_seg = using_input_seg

    def forward(self, inp: TensorDict) -> torch.Tensor:
        if self._using_input_seg:
            # The patch splitters work on already concatenated image and input-seg tensors and are constant padded with one value (-1000) which
            # works for the image but not for the input-seg, so we fix it here
            input_seg = torch.clamp(inp[INPUT_SEG_INDICES], min=0)
            input_seg = binarize(input_seg)
            tensor = torch.cat([inp[IMG], input_seg], dim=1)
        else:
            tensor = inp[IMG].clone()  # We clone because otherwise we get a normalized image in the lightning callback

        tensor = tensor.to(torch.float32)
        tensor[:, 0, ...] = normalize_ct_intensities(tensor[:, 0, ...])

        logits = self._net(tensor)
        probs = torch.nn.functional.softmax(logits, dim=(1 if not self._deep_supervision else 2))

        return probs

    def training_step(self, batch: TensorDict) -> TensorDict:
        return self._step(batch)

    def validation_step(self, batch: TensorDict) -> TensorDict:
        return self._step(batch)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self._lr)
        lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
        return [optimizer], [lr_scheduler]

    def _step(self, batch: TensorDict) -> TensorDict:
        if self._loss is None:
            raise TypeError('Trying to compute loss when no loss function was set.')

        # Online Augmentation
        if self.training:
            for probability, augmentation in self._augmentations:
                # TODO need to apply the probability to each sample seperately
                if apply_with_prob(probability):
                    augmentation(batch)

        # Possibly binarize groundtruth
        batch[TRUE_SEG_INDICES] = batch[TRUE_SEG_INDICES].to(torch.long)

        if self._num_output_channels == 2:
            batch[TRUE_SEG_INDICES] = binarize(batch[TRUE_SEG_INDICES])



        if torch.min(batch[TRUE_SEG_INDICES]) < 0 or torch.max(batch[TRUE_SEG_INDICES]) >= self._num_output_channels:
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

                

        # Network forward
        y_pred = self(batch)

        # Loss computation
        if self.training and self._deep_supervision:
            y_pred_for_loss = torch.unbind(y_pred, dim=1)
            y_pred = y_pred[:, 0, ...]  # The first output is the main head, followed by the deep-supervision heads
        else:
            y_pred_for_loss = y_pred

        y_true = one_hot(batch[TRUE_SEG_INDICES], self._num_output_channels)
        loss = self._loss(y_pred_for_loss, y_true)

        # Pack results in a dict
        return {LOSS: loss, PRED_SEG_PROBS: y_pred, PRED_SEG_INDICES: torch.argmax(y_pred, dim=1, keepdim=True)}
