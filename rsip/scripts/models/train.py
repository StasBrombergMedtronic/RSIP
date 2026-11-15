import multiprocessing
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to

from rsip.src.modules import PipelineSample, SegmentationPipeline

from typing import Annotated, Set
from functools import partial
import inspect
from time import perf_counter

import typer
from typer import Option
from lightning import Trainer

from rsip.src.typings import TensorDict
from rsip.src.constants import MAIN, MAIN_CONFIG_FILENAME, TUNING_CASES_FOR_CLEARML_FILENAME, TUNING_SET_CASES_FILENAME
from rsip.src.utils.loggers import set_logger
from rsip.src.utils.experiment_manager import ClearMLExperiment, LocalExperiment, Experiment, ExperimentManager
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.case_lists import normalize_case_id, read_case_ids_csv, read_case_ids_txt
from rsip.src.utils.io import load_pretrained_model_weights
from rsip.src.config import Config
from rsip.src.data import SegmentationDataModule, CPMNetV2DataModule, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE, TRAIN_IMG_PATTERN, TRAIN_CONTEXT_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, CASE_ID, SERIES, CPM_TRAIN_IMG_PATTERN, \
    IMG, TRUE_SEG_INDICES, AFFINE, PRED_SEG_INDICES, PRED_SEG_PROBS, TRAIN_FINE_MASK_PATTERN, TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN, TRAIN_PLEURA_SIGNED_EDT_DISTANCE_MAP_PATTERN, TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN, TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN
from rsip.src.models import SegmentationModule, CPMNetV2Module, SegmentationCallback
from rsip.src.data.cpmnetv2 import materialize_original_class_masks


def _crop_callback_input_to_lung_gt(
        inp: TensorDict, cfg: Config,
) -> tuple[TensorDict, tuple[slice, slice, slice], tuple[int, int, int]] | None:
    """Crop a ClearML callback input using its verified sibling GT lung mask.

    This intentionally lives at the callback boundary: the general prediction
    pipeline remains unaware of the GT-only evaluation shortcut.
    """
    source = inp.get('_source_image_filename')
    preprocessor = cfg.data.preprocessor[1] if cfg.data.preprocessor is not None else None
    lung_name = getattr(preprocessor, 'lung_mask_filename', None)
    sibling = Path(source).parent / lung_name if source and lung_name else None
    if sibling is None or not sibling.is_file():
        logging.warning('ClearML callback lung crop unavailable: sibling lung mask was not found.')
        return None
    try:
        image, affine = inp[IMG], inp[AFFINE]
        full_shape = tuple(image.shape[-3:])
        affine_np = affine.detach().cpu().numpy()
        resampled = resample_from_to(nib.load(sibling), (full_shape, affine_np), order=0)
        if resampled.shape != full_shape or not np.allclose(resampled.affine, affine_np, atol=1e-5):
            raise ValueError('resampled mask failed shape/affine verification')
        lung_roi = preprocessor.dilate_roi(np.asanyarray(resampled.dataobj) > 0)
        _, _, slices = preprocessor.crop(
            np.zeros(full_shape, dtype=np.uint8), lung_roi, affine_np)
        if all(part.start == 0 and part.stop == size for part, size in zip(slices, full_shape)):
            return None
        cropped = {
            # Clone: a sliced tensor is otherwise a view that retains the
            # full CT allocation for the duration of callback inference.
            key: (value[(..., *slices)].clone() if isinstance(value, torch.Tensor)
                  and tuple(value.shape[-3:]) == full_shape else value)
            for key, value in inp.items()
        }
        cropped_affine = affine.clone()
        offset = torch.tensor([part.start for part in slices], dtype=affine.dtype, device=affine.device)
        cropped_affine[:3, 3] += cropped_affine[:3, :3] @ offset
        cropped[AFFINE] = cropped_affine
        logging.info('ClearML callback cropped CPM input with verified GT lung mask: %s -> %s.',
                     full_shape, tuple(cropped[IMG].shape[-3:]))
        return cropped, slices, full_shape
    except Exception as exc:  # noqa: BLE001
        logging.warning('ClearML callback lung crop ignored because mask verification failed: %s', exc)
        return None


def _bind_context_patch_scale(augmentations, context_patch_scale):
    if context_patch_scale is None:
        return augmentations

    bound = []
    for probability, augmentation in augmentations:
        if _accepts_context_patch_scale(augmentation):
            augmentation = partial(
                augmentation, context_patch_scale=context_patch_scale)
        bound.append((probability, augmentation))
    return bound


def _accepts_context_patch_scale(augmentation) -> bool:
    try:
        return 'context_patch_scale' in inspect.signature(augmentation).parameters
    except (TypeError, ValueError):
        return False


def main(gpu: Annotated[int, Option(prompt=True, min=0)],
         experiment_manager: Annotated[ExperimentManager, Option(
             prompt=True)] = ExperimentManager.CLEARML.value,
         experiment_name: Annotated[str, Option(prompt=True)] = '',
         scan_directory: Annotated[str, Option(
             prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/',
         patch_directory: Annotated[str, Option(
             prompt=True)] = '/projects/mdt_lungs_seg/ssd/data_prepared/',
         config_path: Annotated[Path, Option(help='Path to the training config JSON.', prompt=True)] = "/workspace/rsip/config/main.json") -> None:
    """Train a vessel segmentation model from scratch using previously prepared data.

            Besides the core PyTorch Lightning loop, the script now:

            * Reads the held-out case identifiers from ``TUNING_SET_CASES_FILENAME`` and passes them to the
                ``SegmentationDataModule`` as ``forbidden_case_ids`` so prepared patches that contain test-set
                cases fail fast instead of silently poisoning the train or validation split.
            * Reads the allow-listed ClearML metrics identifiers from ``TUNING_CASES_FOR_CLEARML_FILENAME`` and
                ensures we only run expensive full-scan evaluation on that reviewed subset.

            Args:
                    gpu: Index of GPU to use for training.
                    experiment_manager: The type of experiment manager to use.
                    experiment_name: The name to be given to a new experiment created by the chosen experiment manager. You can leave this empty and training will produce no side-effects, this is useful for debugging.
                    scan_directory: Directory inside which raw CT image files will be discovered. Test cases may now live alongside all other cases here; only cases listed in ``TUNING_CASES_FOR_CLEARML_FILENAME`` are used for full-scan metric computation.
                    patch_directory: Directory inside which CT image patch and vessel segmentation patch file pairs are discovered and used for the actual training and validation. This should be a directory that was used
                            as `dst_data_directory` of the `scripts/models/prepare.py` script, here too, the data configuration will be used to point to a subdirectory under `patch_directory`.
                    config_path: Config JSON to load. Different loss experiment configs can reuse one prepared dataset when their `data` sections match.
            """
    cfg = Config.from_path(config_path)
    is_detection = cfg.data.pipeline_kind == 'detection-based'
    callbacks = []
    training_cases, validation_cases, test_cases = set(), set(), set()
    held_out_case_ids = read_case_ids_csv(TUNING_SET_CASES_FILENAME)
    metrics_case_ids = read_case_ids_txt(TUNING_CASES_FOR_CLEARML_FILENAME)
    _validate_metrics_case_ids(metrics_case_ids, held_out_case_ids)
    has_fine_mask = cfg.data.fine_structure_masks is not None and cfg.data.fine_structure_masks.has_any_masks()
    has_context_patch = cfg.uses_context_patch_input
    has_pleura_edge_map = cfg.data.edt_maps.pleura_edge_distance_map
    has_pleura_signed_edt_map = cfg.data.edt_maps.pleura_signed_edt_distance_map
    has_airway_signed_edt_map = cfg.data.edt_maps.airway_signed_edt_distance_map
    has_vessel_signed_edt_map = cfg.data.edt_maps.vessel_signed_edt_distance_map
    src_patterns = [TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN]
    if has_context_patch:
        src_patterns.append(TRAIN_CONTEXT_IMG_PATTERN)
    if has_fine_mask:
        src_patterns.append(TRAIN_FINE_MASK_PATTERN)
    if has_pleura_edge_map:
        src_patterns.append(TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN)
    if has_pleura_signed_edt_map:
        src_patterns.append(TRAIN_PLEURA_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    if has_airway_signed_edt_map:
        src_patterns.append(TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    if has_vessel_signed_edt_map:
        src_patterns.append(TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    full_scan_filenames = {}

    raw_seg_patterns = []
    if is_detection:
        assert cfg.data.instance_annotations is not None
        raw_seg_patterns.extend(
            RAW_SEG_PATTERN_BASE + filename
            for filename in cfg.data.instance_annotations.source_object.required_filenames
        )
    else:
        for seg_filename in cfg.data.segmentation_fnames:
            raw_seg_patterns.append(RAW_SEG_PATTERN_BASE + seg_filename)

    manager = DataManager()
    manager.add_src(scan_directory, [RAW_IMG_PATTERN,] + raw_seg_patterns)
    scan_records = manager.discover_src_paths()

    # Create lightning module
    losses = [(weight, loss) for weight, (_, loss, _) in cfg.train.losses]
    if cfg.train.stage_name is not None and cfg.train.stage_loss_multipliers is not None:
        stage_multipliers = cfg.train.stage_loss_multipliers.get(
            cfg.train.stage_name)
        if stage_multipliers is not None:
            if len(stage_multipliers) != len(losses):
                raise ValueError(
                    f'stage_loss_multipliers[{cfg.train.stage_name!r}] must have exactly {len(losses)} entries, '
                    f'got {len(stage_multipliers)}.'
                )
            losses = [
                ((weight * multiplier
                  if isinstance(weight, (int, float))
                  else [class_weight * multiplier for class_weight in weight]), loss)
                for (weight, loss), multiplier in zip(losses, stage_multipliers)
            ]
    augmentations = _bind_context_patch_scale(
        [(prob, aug) for prob, (_, aug, _) in cfg.train.augmentations],
        cfg.data.context_patch_scale if has_context_patch else None,
    )
    # For binary mode, we need 1 segmentation channel (sigmoid); otherwise num_classes (softmax).
    # Auxiliary channels are extra regression outputs and are not part of the segmentation softmax.
    num_segmentation_channels = cfg.num_segmentation_channels
    num_output_channels = cfg.num_output_channels
    if is_detection:
        assert cfg.infer.detection is not None and cfg.data.spacing is not None
        common_detection_kwargs = dict(
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            num_classes=len(cfg.data.segmentation_fnames),
            patch_size=cfg.data.patch_size,
            spacing=cfg.data.spacing,
            net_kwargs=cfg.net.net_kwargs,
            losses=losses,
            infer_kwargs=cfg.infer.detection.model_dump(),
            scheduler_builder=None if cfg.train.scheduler is None else cfg.train.scheduler[1],
            mask_refinement_kwargs=(
                None if cfg.infer.mask_refinement is None
                else cfg.infer.mask_refinement.model_dump()
            ),
            segmentation_weights=cfg.infer.segmentation_weights,
            additional_input_channels=cfg.net.additional_input_channels,
            deep_supervision_weight_mode=cfg.train.deep_supervision_weight_mode,
        )
        module = CPMNetV2Module(
            freeze_detection=cfg.train.freeze_detection,
            using_context_patch_input=False,
            **common_detection_kwargs,
        )
    else:
        module = SegmentationModule(lr=cfg.train.lr,
                                    weight_decay=cfg.train.weight_decay,
                                    num_output_channels=num_output_channels,
                                    num_segmentation_channels=num_segmentation_channels,
                                    net_type=cfg.net.net_type,
                                    ignore_empty_channels=cfg.train.ignore_empty_channels,
                                    deep_supervision_weight_mode=cfg.train.deep_supervision_weight_mode,
                                    net_kwargs=dict(cfg.net.net_kwargs),
                                    augmentations=augmentations,
                                    losses=losses,
                                    additional_input_channels=cfg.net.additional_input_channels,
                                    using_context_patch_input=False,
                                    smooth_gt_masks=cfg.train.smooth_gt_masks,
                                    binary_mode=cfg.train.binary_mode,
                                    target_segmentation_label_indices=cfg.target_segmentation_label_indices)

    # Load pretrained model weights if specified
    if cfg.train.pretrained_experiment_name:
        load_pretrained_model_weights(
            module, cfg.train.pretrained_experiment_name)

    if experiment_name:
        # Create experiment
        experiment_type: Experiment = {ExperimentManager.LOCAL: LocalExperiment,
                                       ExperimentManager.CLEARML: ClearMLExperiment}[experiment_manager]
        experiment = experiment_type.new(experiment_name)
        experiment.set_config(cfg.model_dump())
        experiment.add_tag(MAIN.upper())

        # Prepare full scan filenames for predictions during training
        keys = [IMG, TRUE_SEG_INDICES]
        records = list(scan_records)

        if metrics_case_ids:
            # Skip any scan that is not part of the ClearML metrics set to ensure the
            # expensive end-to-end inference only runs on the intended benchmarks.
            records = [record for record in records if normalize_case_id(
                record[0][CASE_ID]) in metrics_case_ids]
            if not records:
                raise ValueError(
                    f'No scan records found in {scan_directory} for cases listed in {TUNING_CASES_FOR_CLEARML_FILENAME}.')

        if is_detection:
            assert cfg.data.instance_annotations is not None
            reporting_root = Path(
                DataManager().add_src(patch_directory, CPM_TRAIN_IMG_PATTERN, cfg.data.model_dump()).src_directories[0]
            ) / 'clearml-original-masks'
            full_scan_filenames = {}
            logging.info('Preparing CPMNetV2 ClearML ground truth for %d cases in %s.', len(records), reporting_root)
            for index, (attrs, filenames) in enumerate(records, start=1):
                masks = _get_or_materialize_cpm_reporting_masks(
                    filenames[0], filenames[1], reporting_root / attrs[SERIES] / attrs[CASE_ID],
                    cfg.data.instance_annotations, cfg.data.segmentation_fnames,
                    index=index, total=len(records), case_id=attrs[CASE_ID])
                full_scan_filenames[attrs[CASE_ID]] = {IMG: filenames[0], TRUE_SEG_INDICES: masks}
        else:
            full_scan_filenames = {attrs[CASE_ID]: dict(
                zip(keys, [filenames[0], filenames[1:]])) for attrs, filenames in records}
        test_cases.update(full_scan_filenames.keys())

        # Create and adapter so that SegmentationCallback is not aware of src.modules (otherwise we get a circular import)
        seg_module = SegmentationPipeline(
            gpu,
            perform_postprocessing=cfg.infer.perform_postprocessing_clearml_metrics
        ).set_main_model(cfg, module)

        def full_scan_predictor(inp: TensorDict) -> None:
            callback_crop = (
                _crop_callback_input_to_lung_gt(inp, cfg)
                if is_detection and cfg.train.use_lung_gt_in_full_scan_clearml_callback else None)
            predictor_input = inp if callback_crop is None else callback_crop[0]
            if callback_crop is not None:
                # Release callback references to the full-volume CT before
                # the expensive pipeline work begins.
                inp[IMG] = predictor_input[IMG]
                inp[AFFINE] = predictor_input[AFFINE]
            source_image_filename = predictor_input.pop('_source_image_filename', None)
            volumes = {key: tensor for key,
                       tensor in predictor_input.items() if key != AFFINE}
            attributes = ({'_source_image_filename': source_image_filename}
                          if source_image_filename is not None else None)
            sample = PipelineSample(volumes=volumes, affine=predictor_input[AFFINE], attributes=attributes)
            seg_module(sample)

            prediction = sample.volumes[PRED_SEG_INDICES]
            inp[PRED_SEG_INDICES] = prediction
            if callback_crop is not None:
                # Preserve the crop geometry for callback metrics and ClearML
                # artifacts. Do not rebuild a full-volume prediction solely
                # for reporting.
                inp[AFFINE] = predictor_input[AFFINE]
                inp['_clearml_callback_crop_slices'] = callback_crop[1]
            # CPM full-scan inference currently returns discrete detector/semantic
            # labels.  ClearML's full-scan Dice callback consumes those labels,
            # while probability volumes are optional.  Keep them when supplied
            # by a regular segmentation pipeline instead of failing CPM training
            # after an otherwise successful validation epoch.
            if PRED_SEG_PROBS in sample.volumes:
                inp[PRED_SEG_PROBS] = sample.volumes[PRED_SEG_PROBS]


        # Create callback
        callbacks.append(SegmentationCallback(cfg,
                                              experiment,
                                              training_cases,
                                              validation_cases,
                                              test_cases,
                                              full_scan_filenames,
                                              full_scan_predictor,
                                              binary_mode=cfg.train.binary_mode,
                                              full_scan_metrics_every_n_epochs=cfg.train.full_scan_metrics_every_n_epochs,
                                              checkpoint_start_epoch=(
                                                  cfg.train.periodic_checkpoints.start_epoch
                                                  if is_detection and cfg.train.periodic_checkpoints is not None else None),
                                              checkpoint_every_n_epochs=(
                                                  cfg.train.periodic_checkpoints.every_n_epochs
                                                  if is_detection and cfg.train.periodic_checkpoints is not None else None)))

    # The LightningDataModule refuses to load prepared patches if they contain any of the
    # held-out test cases from the tracked CSV, making it impossible to leak evaluation
    # data back into training even when datasets are regenerated by hand.
    if is_detection:
        assert cfg.train.instance_sampling is not None and cfg.data.preprocessor is not None
        datamodule = CPMNetV2DataModule(
            patch_directory,
            cfg.data.model_dump(),
            patch_size=cfg.data.patch_size,
            instance_sampler=cfg.train.instance_sampling[1],
            augmentations=augmentations,
            image_pad_value=cfg.data.preprocessor[1].pad_value,
            num_workers=(multiprocessing.cpu_count() - 1) if cfg.train.num_workers is None else cfg.train.num_workers,
            train_ratio=cfg.train.train_ratio,
            max_num_train_cases=cfg.train.max_num_train_cases,
            training_cases=training_cases,
            validation_cases=validation_cases,
            forbidden_case_ids=held_out_case_ids,
            use_context_patch=has_context_patch,
        )
    else:
        datamodule = SegmentationDataModule(patch_directory, cfg.data.model_dump(), src_patterns,
                                            train_ratio=cfg.train.train_ratio,
                                            use_offline_augs=cfg.train.use_offline_augs,
                                            max_num_train_cases=cfg.train.max_num_train_cases,
                                            training_cases=training_cases,
                                            validation_cases=validation_cases,
                                            forbidden_case_ids=held_out_case_ids,
                                            num_workers=cfg.train.num_workers)

    # Train
    trainer_kwargs = dict(devices=[gpu],
                          logger=False,
                          enable_checkpointing=False,
                          num_sanity_val_steps=0,
                          callbacks=callbacks,
                          max_epochs=cfg.train.max_epochs,
                          accumulate_grad_batches=cfg.train.batch_size)
    if cfg.train.precision is not None:
        trainer_kwargs['precision'] = cfg.train.precision

    trainer = Trainer(**trainer_kwargs)
    trainer.fit(module, datamodule=datamodule)


def _get_or_materialize_cpm_reporting_masks(
    ct_path: str,
    instance_path: str,
    destination: Path,
    instance_annotations,
    segmentation_fnames,
    *,
    index: int,
    total: int,
    case_id: str,
) -> list[str]:
    """Cache ClearML masks until either raw CPM source is newer than the cache."""
    expected = [destination / name for name in segmentation_fnames]
    source_mtime = max(Path(ct_path).stat().st_mtime_ns, Path(instance_path).stat().st_mtime_ns)
    if all(path.is_file() and path.stat().st_mtime_ns >= source_mtime for path in expected):
        logging.info('CPMNetV2 ClearML GT [%d/%d] %s: cache hit.', index, total, case_id)
        return [str(path) for path in expected]

    start = perf_counter()
    logging.info('CPMNetV2 ClearML GT [%d/%d] %s: materializing.', index, total, case_id)
    masks = materialize_original_class_masks(
        ct_path, instance_path, destination, instance_annotations, segmentation_fnames)
    logging.info('CPMNetV2 ClearML GT [%d/%d] %s: finished in %.1fs.',
                 index, total, case_id, perf_counter() - start)
    return masks


def _validate_metrics_case_ids(metrics_case_ids: Set[str], held_out_case_ids: Set[str]) -> None:
    """Ensure the ClearML metrics allow-list is a subset of the tracked held-out set."""
    missing_case_ids = metrics_case_ids - held_out_case_ids
    if missing_case_ids:
        raise ValueError(
            f'Every case listed in {TUNING_CASES_FOR_CLEARML_FILENAME} must also appear in {TUNING_SET_CASES_FILENAME}. '
            f'Missing case ids: {", ".join(sorted(missing_case_ids))}'
        )


if __name__ == '__main__':
    set_logger()
    typer.run(main)
