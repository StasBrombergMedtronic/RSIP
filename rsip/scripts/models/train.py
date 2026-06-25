from rsip.src.modules import PipelineSample, SegmentationPipeline

from typing import Annotated, Set
from pathlib import Path

import typer
from typer import Option
from lightning import Trainer

from rsip.src.typings import TensorDict
from rsip.src.constants import MAIN, MAIN_CONFIG_FILENAME, TEST_CASES_FOR_CLEARML_FILENAME, TEST_SET_CASES_FILENAME
from rsip.src.utils.loggers import set_logger
from rsip.src.utils.experiment_manager import ClearMLExperiment, LocalExperiment, Experiment, ExperimentManager
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.case_lists import normalize_case_id, read_case_ids_csv, read_case_ids_txt
from rsip.src.utils.io import load_pretrained_model_weights
from rsip.src.config import Config
from rsip.src.data import SegmentationDataModule, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE, TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, CASE_ID, \
    IMG, TRUE_SEG_INDICES, AFFINE, PRED_SEG_INDICES, PRED_SEG_PROBS, TRAIN_FINE_MASK_PATTERN, TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN, TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN, TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN
from rsip.src.models import SegmentationModule, SegmentationCallback


def main(gpu: Annotated[int, Option(prompt=True, min=0)],
         experiment_manager: Annotated[ExperimentManager, Option(prompt=True)] = ExperimentManager.CLEARML.value,
         experiment_name: Annotated[str, Option(prompt=True)] = '',
         scan_directory: Annotated[str, Option(prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/',
         patch_directory: Annotated[str, Option(prompt=True)] = '/projects/mdt_lungs_seg/ssd/data_prepared/',
         config_path: Annotated[Path, Option(help='Path to the training config JSON.')] = MAIN_CONFIG_FILENAME) -> None:
    """Train a vessel segmentation model from scratch using previously prepared data.

            Besides the core PyTorch Lightning loop, the script now:

            * Reads the held-out case identifiers from ``TEST_SET_CASES_FILENAME`` and passes them to the
                ``SegmentationDataModule`` as ``forbidden_case_ids`` so prepared patches that contain test-set
                cases fail fast instead of silently poisoning the train or validation split.
            * Reads the allow-listed ClearML metrics identifiers from ``TEST_CASES_FOR_CLEARML_FILENAME`` and
                ensures we only run expensive full-scan evaluation on that reviewed subset.

            Args:
                    gpu: Index of GPU to use for training.
                    experiment_manager: The type of experiment manager to use.
                    experiment_name: The name to be given to a new experiment created by the chosen experiment manager. You can leave this empty and training will produce no side-effects, this is useful for debugging.
                    scan_directory: Directory inside which raw CT image files will be discovered. Test cases may now live alongside all other cases here; only cases listed in ``TEST_CASES_FOR_CLEARML_FILENAME`` are used for full-scan metric computation.
                    patch_directory: Directory inside which CT image patch and vessel segmentation patch file pairs are discovered and used for the actual training and validation. This should be a directory that was used
                            as `dst_data_directory` of the `scripts/models/prepare.py` script, here too, the data configuration will be used to point to a subdirectory under `patch_directory`.
                    config_path: Config JSON to load. Different loss experiment configs can reuse one prepared dataset when their `data` sections match.
            """
    cfg = Config.from_path(config_path)
    callbacks = []
    training_cases, validation_cases, test_cases = set(), set(), set()
    held_out_case_ids = read_case_ids_csv(TEST_SET_CASES_FILENAME)
    metrics_case_ids = read_case_ids_txt(TEST_CASES_FOR_CLEARML_FILENAME)
    _validate_metrics_case_ids(metrics_case_ids, held_out_case_ids)
    has_fine_mask = cfg.data.fine_structure_masks is not None and cfg.data.fine_structure_masks.has_any_masks()
    src_patterns = [TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN]
    if has_fine_mask:
        src_patterns.append(TRAIN_FINE_MASK_PATTERN)
    if cfg.data.pleura_edge_distance_map:
        src_patterns.append(TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN)
    if cfg.data.airway_signed_edt_distance_map:
        src_patterns.append(TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    if cfg.data.vessel_signed_edt_distance_map:
        src_patterns.append(TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    full_scan_filenames = {}

    raw_seg_patterns = []
    for seg_filename in cfg.data.segmentation_fnames:
        raw_seg_patterns.append(RAW_SEG_PATTERN_BASE + seg_filename)

    manager = DataManager()
    manager.add_src(scan_directory, [RAW_IMG_PATTERN,] + raw_seg_patterns)
    scan_records = manager.discover_src_paths()

    # Create lightning module
    losses = [(weight, loss) for weight, (_, loss, _) in cfg.train.losses]
    augmentations = [(prob, aug) for prob, (_, aug, _) in cfg.train.augmentations]
    # For binary mode, we need 1 segmentation channel (sigmoid); otherwise num_classes (softmax).
    # Auxiliary channels are extra regression outputs and are not part of the segmentation softmax.
    num_segmentation_channels = cfg.num_segmentation_channels
    num_output_channels = cfg.num_output_channels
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
                                smooth_gt_masks=cfg.train.smooth_gt_masks,
                                binary_mode=cfg.train.binary_mode)
    

    # Load pretrained model weights if specified
    if cfg.train.pretrained_experiment_name:
        load_pretrained_model_weights(module, cfg.train.pretrained_experiment_name)


    if experiment_name:
        # Create experiment
        experiment_type: Experiment = {ExperimentManager.LOCAL: LocalExperiment, ExperimentManager.CLEARML: ClearMLExperiment}[experiment_manager]
        experiment = experiment_type.new(experiment_name)
        experiment.set_config(cfg.model_dump())
        experiment.add_tag(MAIN.upper())

        # Prepare full scan filenames for predictions during training
        keys = [IMG, TRUE_SEG_INDICES]
        records = list(scan_records)

        if metrics_case_ids:
            # Skip any scan that is not part of the ClearML metrics set to ensure the
            # expensive end-to-end inference only runs on the intended benchmarks.
            records = [record for record in records if normalize_case_id(record[0][CASE_ID]) in metrics_case_ids]
            if not records:
                raise ValueError(f'No scan records found in {scan_directory} for cases listed in {TEST_CASES_FOR_CLEARML_FILENAME}.')

        full_scan_filenames = {attrs[CASE_ID]: dict(zip(keys, [filenames[0], filenames[1:]])) for attrs, filenames in records}
        test_cases.update(full_scan_filenames.keys())

        # Create and adapter so that SegmentationCallback is not aware of src.modules (otherwise we get a circular import)
        seg_module = SegmentationPipeline(
            gpu,
            perform_postprocessing=cfg.infer.perform_postprocessing_clearml_metrics
        ).set_main_model(cfg, module)

        def full_scan_predictor(inp: TensorDict) -> None:
            volumes = {key: tensor for key, tensor in inp.items() if key != AFFINE}
            sample = PipelineSample(volumes=volumes, affine=inp[AFFINE])
            seg_module(sample)
            inp[PRED_SEG_INDICES] = sample.volumes[PRED_SEG_INDICES]
            inp[PRED_SEG_PROBS] = sample.volumes[PRED_SEG_PROBS]

        # Create callback
        callbacks.append(SegmentationCallback(cfg,
                                              experiment,
                                              training_cases,
                                              validation_cases,
                                              test_cases,
                                              full_scan_filenames,
                                              full_scan_predictor,
                                              binary_mode=cfg.train.binary_mode))

    # The LightningDataModule refuses to load prepared patches if they contain any of the
    # held-out test cases from the tracked CSV, making it impossible to leak evaluation
    # data back into training even when datasets are regenerated by hand.
    datamodule = SegmentationDataModule(patch_directory, cfg.data.model_dump(), src_patterns,
                                        train_ratio=cfg.train.train_ratio,
                                        use_offline_augs=cfg.train.use_offline_augs,
                                        max_num_train_cases=cfg.train.max_num_train_cases,
                                        training_cases=training_cases,
                                        validation_cases=validation_cases,
                                        forbidden_case_ids=held_out_case_ids)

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


def _validate_metrics_case_ids(metrics_case_ids: Set[str], held_out_case_ids: Set[str]) -> None:
    """Ensure the ClearML metrics allow-list is a subset of the tracked held-out set."""
    missing_case_ids = metrics_case_ids - held_out_case_ids
    if missing_case_ids:
        raise ValueError(
            f'Every case listed in {TEST_CASES_FOR_CLEARML_FILENAME} must also appear in {TEST_SET_CASES_FILENAME}. '
            f'Missing case ids: {", ".join(sorted(missing_case_ids))}'
        )


if __name__ == '__main__':
    set_logger()
    typer.run(main)
