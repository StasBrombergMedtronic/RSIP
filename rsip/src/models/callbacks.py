from typing import Tuple, Literal, TypeVar, Set, Dict, Callable, Optional, Mapping, List
from pathlib import Path
from tempfile import mkdtemp, TemporaryDirectory
import os

from useful_types import SupportsRichComparison, StrPath
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback

from rsip.src.config import Config
from rsip.src.typings import TensorDict
from rsip.src.utils.experiment_manager import Experiment
from rsip.src.utils.volumes import draw_segmentation
from rsip.src.utils.io import write_nifti, read_scans
from rsip.src.utils.pytorch.metrics import compute_dice, REDUCTION_MEAN, REDUCTION_NONE
from rsip.src.utils.volumes.label_filtering import filter_vessels_outside_pleura
from rsip.src.data import IMG, TRUE_SEG_INDICES, PRED_SEG_INDICES, PRED_SEG_PROBS, LOSS, AFFINE
from rsip.src.data.prepare import create_sample_w_all_input_segs, seg_fnames_to_seg_tensor




TRAIN_KEY = 'training'
VAL_KEY = 'validation'
TEST_KEY = 'test'


class SegmentationCallback(Callback):
    def __init__(self,
                 cfg: Config,
                 experiment: Experiment,
                 training_cases: Set[str],
                 validation_cases: Set[str],
                 test_cases: Set[str],
                 full_scan_filenames: Optional[Mapping[str, Mapping[str, StrPath]]] = None,
                 full_scan_predictor: Optional[Callable[[TensorDict], None]] = None,
                 num_debug_samples: int = 50):
        self._experiment = experiment
        self._training_cases = training_cases
        self._validation_cases = validation_cases
        self._test_cases = test_cases
        self._num_debug_samples = num_debug_samples
        self._class_names = [_get_class_name(fname) for fname in cfg.data.segmentation_fnames]
        self._num_classes = len(self._class_names)+1  # +1 for background
        self._segmentation_fnames = cfg.data.segmentation_fnames

        self._loss = {TRAIN_KEY: 0.0, VAL_KEY: 0.0}
        self._dice_metric = {TRAIN_KEY: 0.0, VAL_KEY: 0.0}
        self._dice_metrics_classes = {TRAIN_KEY: [0.0]*(self._num_classes-1), VAL_KEY: [0.0]*(self._num_classes-1)}
        self._num_elements = {TRAIN_KEY: 0, VAL_KEY: 0}
        self._best_patch_dice_metric = {TRAIN_KEY: float('-inf'), VAL_KEY: float('-inf')}
        self._best_full_scan_dice_metric = {TRAIN_KEY: float('-inf'), VAL_KEY: float('-inf')}
        self._num_debug_samples_reported: Dict[str, int] = {TRAIN_KEY: 0, VAL_KEY: 0}
        self._full_scan_predictor = full_scan_predictor
        self._full_scan_filenames = full_scan_filenames if full_scan_filenames is not None else {}

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # Report the split to the experiment
        self._experiment.set_training_cases(self._training_cases)
        self._experiment.set_validation_cases(self._validation_cases)
        self._experiment.set_test_cases(self._test_cases)

        # Keep all full scans from the test set
        if self._full_scan_filenames:
            self._full_scan_filenames = {case_id: self._full_scan_filenames[case_id] for case_id in self._test_cases}

    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs: TensorDict, batch: TensorDict, batch_idx: int) -> None:
        self._update_scalars(TRAIN_KEY, trainer, batch, outputs)
        self._report_seg_debug_samples(TRAIN_KEY, pl_module.current_epoch, batch, outputs)

    def on_validation_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs: TensorDict, batch: TensorDict, batch_idx: int) -> None:
        self._update_scalars(VAL_KEY, trainer, batch, outputs)
        self._report_seg_debug_samples(VAL_KEY, pl_module.current_epoch, batch, outputs)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        epoch = pl_module.current_epoch
        self._report_scalars(TRAIN_KEY, epoch, pl_module)
        self._clear_scalars(TRAIN_KEY)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        epoch = pl_module.current_epoch
        update_model = self._report_scalars(VAL_KEY, epoch, pl_module)
        self._clear_scalars(VAL_KEY)

        if update_model:
            self._report_model(epoch, pl_module)

    def _update_scalars(self, key: str, trainer: Trainer, batch: TensorDict, outputs: TensorDict) -> None:
        if self._num_classes is None:
            self._num_classes = outputs[PRED_SEG_PROBS].shape[1]
        elif self._num_classes != outputs[PRED_SEG_PROBS].shape[1]:
            raise RuntimeError(f'The number of classes changed unexpectedly from {self._num_classes} to {outputs[PRED_SEG_PROBS].shape[1]}.')

        num_elements = batch[IMG].shape[0]
        self._num_elements[key] += num_elements

        # We multiply by num_elements to get a weighted average of the mean losses
        # We multiply by the training loss by trainer.accumulate_grad_batches because lightning automatically divides it by this number (it is 1 by default, but not in our case)
        acc_grad_batches = (trainer.accumulate_grad_batches if key == TRAIN_KEY else 1)
        self._loss[key] += (outputs[LOSS].item() * num_elements * acc_grad_batches)

        dice_value = self._compute_dice(outputs[PRED_SEG_INDICES], batch[TRUE_SEG_INDICES], reduction=REDUCTION_NONE)    

        self._dice_metric[key] += (dice_value.mean().item() * num_elements)  # Again, we multiply by num_elements to get a weighted average of the mean dice scores

        # Also keep per-class dice metrics, without background
        # Remove background channel (index 0)
        dice_no_bg = dice_value[:, 1:].cpu().numpy()              # shape (B, C-1)

        # Sum across batch dimension (axis 0)
        batch_dice_sum = dice_no_bg.sum(axis=0)

        # Update class-wise accumulator
        self._dice_metrics_classes[key] = [
            old + new * num_elements for old, new in zip(self._dice_metrics_classes[key], batch_dice_sum)
        ]


    def _report_scalars(self, key: str, epoch: int, pl_module: LightningModule) -> bool:
        # Compute and report full scan dice (on test set only)
        if (key == VAL_KEY) and (self._full_scan_predictor is not None):
            full_scan_dices = []
            full_scan_dices_perclass_nobg = []

            with TemporaryDirectory() as temp_dir:
                pred_seg_filenames: Dict[str, Tuple[float, str]] = {}

                for case_id, filenames in self._full_scan_filenames.items():
                    true_seg_filenames = filenames[TRUE_SEG_INDICES]
                    filenames = create_sample_w_all_input_segs(filenames, filenames[TRUE_SEG_INDICES])
                    inp = read_scans(filenames, affine_key=AFFINE)
                    inp[TRUE_SEG_INDICES] = seg_fnames_to_seg_tensor(true_seg_filenames, inp)

                    for fname,_ in filenames.items():
                        if fname != AFFINE and fname != TRUE_SEG_INDICES and fname != IMG:
                            del inp[fname]  # Remove any other segmentations that might be present

                    true_seg = filter_vessels_outside_pleura(
                        inp.pop(TRUE_SEG_INDICES),
                        self._segmentation_fnames,
                    )

                    self._full_scan_predictor(inp)

                    # Compute dice
                    full_scan_dice_perclass = self._compute_dice(inp[PRED_SEG_INDICES].unsqueeze(0), true_seg.to(torch.long).unsqueeze(0),
                                                        reduction=REDUCTION_NONE)  # Segmentations must be batched for the dice computation
                    full_scan_dice=full_scan_dice_perclass.mean().item()
                    full_scan_dices.append(full_scan_dice)
                    full_scan_dices_perclass_nobg.append(full_scan_dice_perclass[:, 1:].cpu().numpy()[0])
    
                    # Save predicted segmentation volume to file
                    pred_seg_filename = os.path.join(temp_dir, f'{case_id}.nii.gz')
                    write_nifti(pred_seg_filename, inp[PRED_SEG_INDICES], inp[AFFINE])
                    pred_seg_filenames[case_id] = (full_scan_dice, pred_seg_filename)

                if len(full_scan_dices)>0:
                    full_scan_dice = sum(full_scan_dices) / len(full_scan_dices)
                else:
                    full_scan_dice = 0.0
                self._experiment.set_scalar('full scan dice', TEST_KEY, epoch, full_scan_dice)

                # Sum across batch dimension (axis 0)
                # batch_dice_sum = dice_no_bg.sum(axis=0)

                for class_index in range(0, self._num_classes-1):
                    this_class_dices=[dices[class_index] for dices in full_scan_dices_perclass_nobg]
                    if len(this_class_dices)>0:
                        this_class_dice = sum(this_class_dices) / len(this_class_dices)
                    else:
                        this_class_dice = 0.0
                    self._experiment.set_scalar(f'full scan {self._class_names[class_index]} dice', TEST_KEY, epoch, this_class_dice)


                self._best_full_scan_dice_metric[key], new_best_full_scan_dice = _choose_better(self._best_full_scan_dice_metric[key], full_scan_dice, mode='max')

                if new_best_full_scan_dice:
                    for case_id, (full_scan_dice, pred_seg_filename) in pred_seg_filenames.items():
                        self._experiment.set_file(case_id, pred_seg_filename, epoch=epoch, dice=round(full_scan_dice, 2))

        # Compute and report loss and patch dice
        loss = self._loss[key] / self._num_elements[key]
        patch_dice = self._dice_metric[key] / self._num_elements[key]

        patch_dice_classes = [x /self._num_elements[key] for x in self._dice_metrics_classes[key]]


        for class_index in range(0, self._num_classes-1):
            self._experiment.set_scalar(f'{self._class_names[class_index]} patch dice', key, epoch, patch_dice_classes[class_index])
        self._experiment.set_scalar('patch dice', key, epoch, patch_dice)
        self._experiment.set_scalar('loss', key, epoch, loss)
        self._best_patch_dice_metric[key], new_best_patch_dice = _choose_better(self._best_patch_dice_metric[key], patch_dice, mode='max')

        return new_best_patch_dice

    def _clear_scalars(self, key: str) -> None:
        self._loss[key] = 0.0
        self._dice_metric[key] = 0.0
        self._dice_metrics_classes[key] = [0.0]*(self._num_classes-1)
        self._num_elements[key] = 0
        self._num_debug_samples_reported[key] = 0

    def _report_seg_debug_samples(self, key: str, epoch: int, batch: TensorDict, outputs: TensorDict) -> None:
        if self._num_debug_samples_reported[key] == self._num_debug_samples:
            return

        # Take first (img, pred_seg, true_seg) triplet in the batch
        image, pred_seg, true_seg = [tensor[0] for tensor in (batch[IMG], outputs[PRED_SEG_INDICES], batch[TRUE_SEG_INDICES])]
        index = self._num_debug_samples_reported[key]
        sample_name = str(index).zfill(3)
        filename = Path(mkdtemp()).joinpath(sample_name).with_suffix('.webp')
        patch_path = batch['filename'][0] if 'filename' in batch else sample_name
        
        dataset_name = (Path(patch_path).parent.parent.parent.parent).name
        case_name = (Path(patch_path).parent.parent.parent).name
        patch_name = Path(patch_path).parent.name
        title = dataset_name + '\n' + case_name + '\n' + patch_name

        if torch.min(pred_seg) < 0 or torch.max(pred_seg) >= self._num_classes:
            print('labels err:', dataset_name, case_name, patch_name)
            #self._experiment.set_image('predictions', sample_name, key, epoch, filename, delete_when_done=True)

        draw_segmentation(filename, image, pred_seg, true_seg, title)
        self._experiment.set_image('predictions', sample_name, key, epoch, filename, delete_when_done=True)
        self._num_debug_samples_reported[key] += 1

    def _report_model(self, epoch: int, model: LightningModule) -> None:
        with TemporaryDirectory() as temp_dir:
            filename = os.path.join(temp_dir, 'lightning.ckpt')
            model.trainer.save_checkpoint(filename)
            self._experiment.set_model(filename, epoch, name='lightning.ckpt')

    def _compute_dice(self, y_pred: torch.Tensor, y_true: torch.Tensor, reduction: str=REDUCTION_MEAN) -> float:
        if self._num_classes is None:
            raise TypeError('Trying to compute dice when the number of classes is still not known.')

        return compute_dice(y_pred, y_true, self._num_classes, reduction=reduction)


T = TypeVar('T', bound=SupportsRichComparison)



def _get_class_name(segmentation_fname: List[str]) -> List[str]:
    return segmentation_fname.split(".nii.gz")[0]


def _choose_better(previous: T, current: T, mode: Literal['min', 'max']) -> Tuple[T, bool]:
    if mode == 'max':
        if current > previous:
            return current, True
        else:
            return previous, False
    else:
        if current < previous:
            return current, True
        else:
            return previous, False
