from typing import Tuple, Literal, TypeVar, Set, Dict, Callable, Optional, Mapping, List
from pathlib import Path
from tempfile import mkdtemp, TemporaryDirectory
import os
import logging

from useful_types import SupportsRichComparison, StrPath
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback

from rsip.src.config import Config
from rsip.src.typings import TensorDict
from rsip.src.utils.experiment_manager import Experiment
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes import draw_segmentation
from rsip.src.utils.io import write_nifti, read_scans, read_nifti
from rsip.src.utils.pytorch.metrics import compute_dice, compute_foreground_metrics, compute_masked_dice, REDUCTION_MEAN, REDUCTION_NONE
from rsip.src.utils.volumes.lesion_filtering import filter_lesion_mask
from rsip.src.utils.volumes.label_filtering import filter_vessels_outside_pleura
from rsip.src.utils.volumes.mask_ops import spacing_from_affine
from rsip.src.data import IMG, TRUE_SEG_INDICES, PRED_SEG_INDICES, PRED_SEG_PROBS, LOSS, AFFINE, FINE_STRUCTURE_MASK, TRAIN_FULL_SCAN_FINE_MASK_PATTERN
from rsip.src.data.prepare import create_sample_w_all_true_segs, seg_fnames_to_seg_tensor, compute_fine_structure_mask




TRAIN_KEY = 'training'
VAL_KEY = 'validation'
TEST_KEY = 'test'

METRIC_FULL_SCAN_DICE = 'full scan dice'
METRIC_FULL_SCAN_PRECISION = 'full scan precision/PPV'
METRIC_FULL_SCAN_RECALL = 'full scan recall/sensitivity'
METRIC_FULL_SCAN_F2 = 'full scan F2'
METRIC_FULL_SCAN_PRED_FG_RATIO = 'full scan predicted foreground voxel ratio'
METRIC_PATCH_DICE = 'patch dice'
METRIC_PATCH_PRECISION = 'patch precision/PPV'
METRIC_PATCH_RECALL = 'patch recall/sensitivity'
METRIC_PATCH_F2 = 'patch F2'
METRIC_PATCH_PRED_FG_RATIO = 'patch predicted foreground voxel ratio'
METRIC_LOSS = 'loss'
METRIC_FULL_SCAN_CLASS_DICE = 'full scan {class_name} dice'
METRIC_FINE_STRUCTURE_PATCH_DICE = 'fine structure {class_name} patch dice'
METRIC_FULL_SCAN_FINE_STRUCTURE_DICE = 'full scan {mask_function} {class_name} dice'


class SegmentationCallback(Callback):
    def __init__(self,
                 cfg: Config,
                 experiment: Experiment,
                 training_cases: Set[str],
                 validation_cases: Set[str],
                 test_cases: Set[str],
                 full_scan_filenames: Optional[Mapping[str, Mapping[str, StrPath]]] = None,
                 full_scan_predictor: Optional[Callable[[TensorDict], None]] = None,
                 num_debug_samples: int = 50,
                 binary_mode: bool = False):
        self._experiment = experiment
        self._training_cases = training_cases
        self._validation_cases = validation_cases
        self._test_cases = test_cases
        self._num_debug_samples = num_debug_samples
        self._class_names = [_get_class_name(fname) for fname in cfg.data.segmentation_fnames]
        # For binary mode: no background channel. For softmax: +1 for background
        self._num_classes = len(self._class_names) if binary_mode else len(self._class_names) + 1
        self._segmentation_fnames = cfg.data.segmentation_fnames
        self._binary_mode = binary_mode

        self._loss = {TRAIN_KEY: 0.0, VAL_KEY: 0.0}
        self._dice_metric = {TRAIN_KEY: 0.0, VAL_KEY: 0.0}
        self._foreground_metric_sums = {
            TRAIN_KEY: self._new_foreground_metric_sums(),
            VAL_KEY: self._new_foreground_metric_sums(),
        }
        # For binary: all channels are foreground. For softmax: subtract 1 for background
        num_foreground_classes = self._num_classes if binary_mode else (self._num_classes - 1)
        self._dice_metrics_classes = {TRAIN_KEY: [0.0] * num_foreground_classes, VAL_KEY: [0.0] * num_foreground_classes}
        self._patch_directory = None  # Will be set in on_fit_start from datamodule

        # Per-class fine structure dice tracking: {key: {class_name: value}}
        self._fine_structure_dice: Dict[str, Dict[str, float]] = {TRAIN_KEY: {}, VAL_KEY: {}}
        self._fine_structure_count: Dict[str, Dict[str, int]] = {TRAIN_KEY: {}, VAL_KEY: {}}
        self._fine_structure_masks = cfg.data.fine_structure_masks  # Store config for masks
        self._num_elements = {TRAIN_KEY: 0, VAL_KEY: 0}
        self._best_patch_dice_metric = {TRAIN_KEY: float('-inf'), VAL_KEY: float('-inf')}
        self._best_full_scan_dice_metric = {TRAIN_KEY: float('-inf'), VAL_KEY: float('-inf')}
        self._num_debug_samples_reported: Dict[str, int] = {TRAIN_KEY: 0, VAL_KEY: 0}
        self._full_scan_predictor = full_scan_predictor
        self._full_scan_filenames = full_scan_filenames if full_scan_filenames is not None else {}

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # Get patch directory from datamodule
        self._patch_directory = trainer.datamodule._manager.src_directories[0]
        
        # Report the split to the experiment
        self._experiment.set_training_cases(self._training_cases)
        self._experiment.set_validation_cases(self._validation_cases)
        self._experiment.set_test_cases(self._test_cases)

        # Keep all full scans from the test set
        if self._full_scan_filenames:
            self._full_scan_filenames = {case_id: self._full_scan_filenames[case_id] for case_id in self._test_cases}

    def _get_full_scan_fine_mask_path(self, img_filename: StrPath, case_id: str) -> Path:
        subset = Path(img_filename).parent.parent.name
        relative_path = TRAIN_FULL_SCAN_FINE_MASK_PATTERN.format(series=subset, case_id=case_id)
        return Path(self._patch_directory) / relative_path

    def _load_or_create_full_scan_fine_mask(self,
                                            true_seg: torch.Tensor,
                                            affine: torch.Tensor,
                                            img_filename: StrPath,
                                            case_id: str) -> torch.Tensor:
        if self._fine_structure_masks is None or not self._fine_structure_masks.has_any_masks():
            raise ValueError('Fine structure masks are not configured.')

        mask_path = self._get_full_scan_fine_mask_path(img_filename, case_id)
        if mask_path.exists():
            try:
                mask, _ = read_nifti(mask_path)
                return mask
            except Exception as exc:
                logging.warning('Failed reading fine structure mask at %s: %s. Recomputing.', mask_path, exc)

        fine_mask_labels = compute_fine_structure_mask(
            true_seg=true_seg,
            segmentation_fnames=self._segmentation_fnames,
            fine_structure_masks=self._fine_structure_masks,
        )
        write_nifti(mask_path, fine_mask_labels, affine, dtype=torch.int16)
        return fine_mask_labels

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
        foreground_metrics = compute_foreground_metrics(outputs[PRED_SEG_INDICES], batch[TRUE_SEG_INDICES])
        for metric_name, metric_value in foreground_metrics.items():
            self._foreground_metric_sums[key][metric_name] += metric_value.item() * num_elements

        # Also keep per-class dice metrics, without background
        if self._binary_mode:
            # For binary mode: all channels are foreground classes (no background channel to skip)
            dice_no_bg = dice_value.cpu().numpy()  # shape (B, C)
        else:
            # Remove background channel (index 0)
            dice_no_bg = dice_value[:, 1:].cpu().numpy()              # shape (B, C-1)

        # Sum across batch dimension (axis 0)
        batch_dice_sum = dice_no_bg.sum(axis=0)

        # Update class-wise accumulator
        self._dice_metrics_classes[key] = [
            old + new * num_elements for old, new in zip(self._dice_metrics_classes[key], batch_dice_sum)
        ]

        # Compute fine structure dice for each class using label map
        # Mask is a label map [B, 1, H, W, D] where value = class index
        if self._fine_structure_masks is not None and FINE_STRUCTURE_MASK in batch:
            fine_mask_labels = batch[FINE_STRUCTURE_MASK]
            channel_mask = (fine_mask_labels > 0).float()

            # Only iterate over classes with configured fine structure targets
            for seg_fname in self._fine_structure_masks.target_fnames():
                try:
                    seg_index = self._segmentation_fnames.index(seg_fname)
                    class_index = seg_index + 1  # +1 for background
                    class_name = self._class_names[seg_index]
                except (ValueError, IndexError) as exc:
                    logging.warning('Failed mapping fine structure mask for %s: %s', seg_fname, exc)
                    continue

                class_gt = (batch[TRUE_SEG_INDICES] == class_index).float()
                class_pred = (outputs[PRED_SEG_INDICES] == class_index).float()

                for b in range(num_elements):
                    if channel_mask[b].sum() == 0:
                        continue

                    fine_dice = compute_masked_dice(class_pred[b:b+1], class_gt[b:b+1], channel_mask[b:b+1])
                    self._fine_structure_dice[key].setdefault(class_name, 0.0)
                    self._fine_structure_count[key].setdefault(class_name, 0)
                    self._fine_structure_dice[key][class_name] += fine_dice.item()
                    self._fine_structure_count[key][class_name] += 1


    def _report_scalars(self, key: str, epoch: int, pl_module: LightningModule) -> bool:
        # Compute and report full scan dice (on test set only)
        if (key == VAL_KEY) and (self._full_scan_predictor is not None):
            full_scan_dices = []
            full_scan_foreground_metrics = []
            full_scan_dices_perclass_nobg = []
            # Per-class fine structure dice for full scans
            full_scan_fine_structure_dices: Dict[str, List[float]] = {}

            with TemporaryDirectory() as temp_dir:
                pred_seg_filenames: Dict[str, Tuple[float, str]] = {}

                for case_id, filenames in self._full_scan_filenames.items():
                    true_seg_filenames = filenames[TRUE_SEG_INDICES]
                    filenames = create_sample_w_all_true_segs(filenames, filenames[TRUE_SEG_INDICES])
                    inp = read_scans(filenames, affine_key=AFFINE)
                    inp[TRUE_SEG_INDICES] = seg_fnames_to_seg_tensor(true_seg_filenames, inp)

                    for fname,_ in filenames.items():
                        if fname != AFFINE and fname != TRUE_SEG_INDICES and fname != IMG:
                            del inp[fname]  # Remove any other segmentations that might be present

                    true_seg = filter_vessels_outside_pleura(
                        inp.pop(TRUE_SEG_INDICES),
                        self._segmentation_fnames,
                    )
                    lesion_label = get_label_index_from_fnames(self._segmentation_fnames, 'lesion', background_offset=1)
                    if lesion_label is not None:
                        filtered_lesion_mask = filter_lesion_mask(
                            (true_seg == lesion_label).detach().cpu().numpy(),
                            spacing=spacing_from_affine(inp[AFFINE]),
                        )
                        filtered_lesion_tensor = torch.as_tensor(filtered_lesion_mask, device=true_seg.device)
                        if true_seg.ndim == 4 and true_seg.shape[0] == 1:
                            filtered_lesion_tensor = filtered_lesion_tensor.unsqueeze(0)
                        true_seg = true_seg.clone()
                        true_seg[true_seg == lesion_label] = 0
                        true_seg[filtered_lesion_tensor] = lesion_label

                    self._full_scan_predictor(inp)

                    # Compute dice
                    full_scan_dice_perclass = self._compute_dice(inp[PRED_SEG_INDICES].unsqueeze(0), true_seg.to(torch.long).unsqueeze(0),
                                                        reduction=REDUCTION_NONE)  # Segmentations must be batched for the dice computation
                    full_scan_dice=full_scan_dice_perclass.mean().item()
                    full_scan_dices.append(full_scan_dice)
                    full_scan_foreground_metrics.append(
                        compute_foreground_metrics(
                            inp[PRED_SEG_INDICES].unsqueeze(0),
                            true_seg.to(torch.long).unsqueeze(0),
                        )
                    )
                    
                    # For binary mode: no background channel to skip. For softmax: skip background (channel 0)
                    if self._binary_mode:
                        full_scan_dices_perclass_nobg.append(full_scan_dice_perclass.cpu().numpy()[0])
                    else:
                        full_scan_dices_perclass_nobg.append(full_scan_dice_perclass[:, 1:].cpu().numpy()[0])
                    
                    # Compute fine structure dice for each configured class
                    if self._fine_structure_masks is not None and self._fine_structure_masks.has_any_masks():
                        fine_mask_labels = self._load_or_create_full_scan_fine_mask(
                            true_seg=true_seg,
                            affine=inp[AFFINE],
                            img_filename=filenames[IMG],
                            case_id=case_id,
                        )

                        channel_mask = (fine_mask_labels > 0).float()
                        for seg_fname in self._fine_structure_masks.target_fnames():
                            try:
                                seg_index = self._segmentation_fnames.index(seg_fname)
                                class_index = seg_index + 1  # +1 for background
                                class_name = self._class_names[seg_index]
                            except (ValueError, IndexError) as exc:
                                logging.warning('Failed mapping fine structure mask for %s: %s', seg_fname, exc)
                                continue

                            class_gt = (true_seg == class_index).float()
                            class_pred = (inp[PRED_SEG_INDICES] == class_index).float()

                            if class_gt.sum() == 0:
                                continue

                            if channel_mask.sum() > 0:
                                fine_dice = compute_masked_dice(
                                    class_pred.unsqueeze(0),
                                    class_gt.unsqueeze(0),
                                    channel_mask.unsqueeze(0),
                                )
                                full_scan_fine_structure_dices.setdefault(class_name, []).append(fine_dice.item())
    
                    # Save predicted segmentation volume to file
                    pred_seg_filename = os.path.join(temp_dir, f'{case_id}.nii.gz')
                    write_nifti(pred_seg_filename, inp[PRED_SEG_INDICES], inp[AFFINE])
                    pred_seg_filenames[case_id] = (full_scan_dice, pred_seg_filename)

                if len(full_scan_dices)>0:
                    full_scan_dice = sum(full_scan_dices) / len(full_scan_dices)
                else:
                    full_scan_dice = 0.0
                self._experiment.set_scalar(METRIC_FULL_SCAN_DICE, TEST_KEY, epoch, full_scan_dice)
                if full_scan_foreground_metrics:
                    full_scan_precision = sum(metric['precision'].item() for metric in full_scan_foreground_metrics) / len(full_scan_foreground_metrics)
                    full_scan_recall = sum(metric['recall'].item() for metric in full_scan_foreground_metrics) / len(full_scan_foreground_metrics)
                    full_scan_f2 = sum(metric['f2'].item() for metric in full_scan_foreground_metrics) / len(full_scan_foreground_metrics)
                    full_scan_pred_fg_ratio = sum(metric['pred_foreground_ratio'].item() for metric in full_scan_foreground_metrics) / len(full_scan_foreground_metrics)
                else:
                    full_scan_precision = 0.0
                    full_scan_recall = 0.0
                    full_scan_f2 = 0.0
                    full_scan_pred_fg_ratio = 0.0
                self._experiment.set_scalar(METRIC_FULL_SCAN_PRECISION, TEST_KEY, epoch, full_scan_precision)
                self._experiment.set_scalar(METRIC_FULL_SCAN_RECALL, TEST_KEY, epoch, full_scan_recall)
                self._experiment.set_scalar(METRIC_FULL_SCAN_F2, TEST_KEY, epoch, full_scan_f2)
                self._experiment.set_scalar(METRIC_FULL_SCAN_PRED_FG_RATIO, TEST_KEY, epoch, full_scan_pred_fg_ratio)

                # Sum across batch dimension (axis 0)
                # batch_dice_sum = dice_no_bg.sum(axis=0)

                num_foreground_classes = self._num_classes if self._binary_mode else (self._num_classes - 1)
                for class_index in range(0, num_foreground_classes):
                    this_class_dices=[dices[class_index] for dices in full_scan_dices_perclass_nobg]
                    if len(this_class_dices)>0:
                        this_class_dice = sum(this_class_dices) / len(this_class_dices)
                    else:
                        this_class_dice = 0.0
                    metric_name = METRIC_FULL_SCAN_CLASS_DICE.format(class_name=self._class_names[class_index])
                    self._experiment.set_scalar(metric_name, TEST_KEY, epoch, this_class_dice)

                # Report fine structure dice for full scans (per class)
                if self._fine_structure_masks is not None:
                    mask_function_label = self._fine_structure_masks.mask_function_label()
                    for seg_fname in self._fine_structure_masks.target_fnames():
                        try:
                            seg_index = self._segmentation_fnames.index(seg_fname)
                            class_name = self._class_names[seg_index]
                        except (ValueError, IndexError) as exc:
                            logging.warning('Failed mapping fine structure mask for %s: %s', seg_fname, exc)
                            continue

                        if class_name in full_scan_fine_structure_dices:
                            dices = full_scan_fine_structure_dices[class_name]
                            if len(dices) > 0:
                                avg_dice = sum(dices) / len(dices)
                                metric_name = METRIC_FULL_SCAN_FINE_STRUCTURE_DICE.format(
                                    mask_function=mask_function_label,
                                    class_name=class_name,
                                )
                                self._experiment.set_scalar(metric_name, TEST_KEY, epoch, avg_dice)

                self._best_full_scan_dice_metric[key], new_best_full_scan_dice = _choose_better(self._best_full_scan_dice_metric[key], full_scan_dice, mode='max')

                if new_best_full_scan_dice:
                    for case_id, (full_scan_dice, pred_seg_filename) in pred_seg_filenames.items():
                        self._experiment.set_file(case_id, pred_seg_filename, epoch=epoch, dice=round(full_scan_dice, 2))

        # Compute and report loss and patch dice
        loss = self._loss[key] / self._num_elements[key]
        patch_dice = self._dice_metric[key] / self._num_elements[key]

        patch_dice_classes = [x /self._num_elements[key] for x in self._dice_metrics_classes[key]]
        foreground_metrics = {
            metric_name: metric_value / self._num_elements[key]
            for metric_name, metric_value in self._foreground_metric_sums[key].items()
        }

        num_foreground_classes = self._num_classes if self._binary_mode else (self._num_classes - 1)
        for class_index in range(0, num_foreground_classes):
            self._experiment.set_scalar(f'{self._class_names[class_index]} patch dice', key, epoch, patch_dice_classes[class_index])
        self._experiment.set_scalar(METRIC_PATCH_DICE, key, epoch, patch_dice)
        self._experiment.set_scalar(METRIC_PATCH_PRECISION, key, epoch, foreground_metrics['precision'])
        self._experiment.set_scalar(METRIC_PATCH_RECALL, key, epoch, foreground_metrics['recall'])
        self._experiment.set_scalar(METRIC_PATCH_F2, key, epoch, foreground_metrics['f2'])
        self._experiment.set_scalar(METRIC_PATCH_PRED_FG_RATIO, key, epoch, foreground_metrics['pred_foreground_ratio'])
        self._experiment.set_scalar(METRIC_LOSS, key, epoch, loss)
        
        # Report fine structure dice for patches (per class)
        if self._fine_structure_masks is not None:
            for class_name, count in self._fine_structure_count[key].items():
                if count > 0:
                    fine_dice = self._fine_structure_dice[key][class_name] / count
                    metric_name = METRIC_FINE_STRUCTURE_PATCH_DICE.format(class_name=class_name)
                    self._experiment.set_scalar(metric_name, key, epoch, fine_dice)
        
        self._best_patch_dice_metric[key], new_best_patch_dice = _choose_better(self._best_patch_dice_metric[key], patch_dice, mode='max')

        return new_best_patch_dice

    def _clear_scalars(self, key: str) -> None:
        self._loss[key] = 0.0
        self._dice_metric[key] = 0.0
        self._foreground_metric_sums[key] = self._new_foreground_metric_sums()
        num_foreground_classes = self._num_classes if self._binary_mode else (self._num_classes - 1)
        self._dice_metrics_classes[key] = [0.0] * num_foreground_classes
        self._fine_structure_dice[key] = {}
        self._fine_structure_count[key] = {}
        self._num_elements[key] = 0
        self._num_debug_samples_reported[key] = 0

    @staticmethod
    def _new_foreground_metric_sums() -> Dict[str, float]:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'dice': 0.0,
            'f2': 0.0,
            'pred_foreground_ratio': 0.0,
        }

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

        # Validation check: for binary mode, allow 0 or 1; for multi-class, check against num_classes
        if self._binary_mode:
            max_allowed_label = 1
        else:
            max_allowed_label = self._num_classes - 1
        
        if torch.min(pred_seg) < 0 or torch.max(pred_seg) > max_allowed_label:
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
            # report the epoch at which the model was saved
            self._experiment.set_scalar('Saved model epoch', 'saved_epoch', epoch, epoch)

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
