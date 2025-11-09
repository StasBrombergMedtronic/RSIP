from rsip.src.modules import PipelineSample, SegmentationPipeline

from typing import Annotated

import typer
from typer import Option
from lightning import Trainer

from rsip.src.typings import TensorDict
from rsip.src.constants import MAIN, MAIN_CONFIG_FILENAME
from rsip.src.utils.loggers import set_logger
from rsip.src.utils.experiment_manager import ClearMLExperiment, LocalExperiment, Experiment, ExperimentManager
from rsip.src.utils.data_manager import DataManager
from rsip.src.config import Config
from rsip.src.data import SegmentationDataModule, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE, TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, CASE_ID, TRAIN_INPUT_SEG_PATTERN, \
    IMG, TRUE_SEG_INDICES, INPUT_SEG_INDICES, AFFINE, PRED_SEG_INDICES, PRED_SEG_PROBS
from rsip.src.models import SegmentationModule, SegmentationCallback


def main(gpu: Annotated[int, Option(prompt=True, min=0)],
         main: Annotated[bool, Option(prompt=True)]=True,
         experiment_manager: Annotated[ExperimentManager, Option(prompt=True)] = ExperimentManager.CLEARML,
         experiment_name: Annotated[str, Option(prompt=True)] = '',
         scan_directory: Annotated[str, Option(prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/test_data_nii/',
         patch_directory: Annotated[str, Option(prompt=True)] = '/projects/mdt_lungs_seg/ssd/data_prepared/') -> None:
    """Train a vessel segmentation model from scratch using previously prepared data.

    Args:
        gpu: Index of GPU to use for training.
        main: Whether we are training the main or ROI model. This decides which configuration to use.
        experiment_manager: The type of experiment manager to use.
        experiment_name: The name to be given to a new experiment created by the chosen experiment manager. You can leave this empty and training will produce no side-effects, this is useful for debugging.
        scan_directory: Directory inside which raw CT image files will be discovered. Used to run end-to-end vessel segmentation prediction at each epoch end to compute the `full scan dice` metric.
        patch_directory: Directory inside which CT image patch and vessel segmentation patch file pairs are discovered and used for the actual training and validation. This should be a directory that was used
            as `dst_data_directory` of the `scripts/models/prepare.py` script, here too, the data configuration will be used to point to a subdirectory under `patch_directory`.
    """
    cfg = Config.from_path(MAIN_CONFIG_FILENAME if main else ROI_CONFIG_FILENAME)
    callbacks = []
    training_cases, validation_cases, test_cases = set(), set(), set()
    need_full_input_seg = (cfg.data.input_seg or not cfg.infer.use_sliding_window)
    need_input_seg_patches = cfg.data.input_seg

    # Create lightning data module
    src_patterns = [TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN] + need_input_seg_patches * [TRAIN_INPUT_SEG_PATTERN]
    datamodule = SegmentationDataModule(patch_directory, dict(cfg.data), src_patterns,
                                        train_ratio=cfg.train.train_ratio,
                                        use_offline_augs=cfg.train.use_offline_augs,
                                        max_num_train_cases=cfg.train.max_num_train_cases,
                                        training_cases=training_cases,
                                        validation_cases=validation_cases,
                                        test_cases=test_cases)

    # Create lightning module
    losses = [(weight, loss) for weight, (_, loss, _) in cfg.train.losses]
    augmentations = [(prob, aug) for prob, (_, aug, _) in cfg.train.augmentations]
    module = SegmentationModule(lr=cfg.train.lr,
                                num_output_channels=cfg.data.num_classes,
                                ignore_empty_channels=cfg.train.ignore_empty_channels,
                                augmentations=augmentations,
                                losses=losses,
                                using_input_seg=cfg.data.input_seg,
                                **dict(cfg.net))

    if experiment_name:
        # Create experiment
        experiment_type: Experiment = {ExperimentManager.LOCAL: LocalExperiment, ExperimentManager.CLEARML: ClearMLExperiment}[experiment_manager]
        experiment = experiment_type.new(experiment_name)
        experiment.set_config(cfg.model_dump())
        experiment.add_tag((MAIN if main else ROI).upper())

        # Prepare full scan filenames for predictions during training
        raw_seg_patterns = []
        for seg_filename in cfg.data.segmentation_fnames:
            raw_seg_patterns.append(RAW_SEG_PATTERN_BASE + seg_filename)

        keys = [IMG, TRUE_SEG_INDICES] + need_full_input_seg * [INPUT_SEG_INDICES]

        manager = DataManager()
        manager.add_src(scan_directory, [RAW_IMG_PATTERN,] + raw_seg_patterns)
        records = manager.discover_src_paths()

        full_scan_filenames = {attrs[CASE_ID]: dict(zip(keys, [filenames[0], filenames[1:]])) for attrs, filenames in records}

        # Create and adapter so that SegmentationCallback is not aware of src.modules (otherwise we get a circular import)
        seg_module = SegmentationPipeline(gpu, compute_centerlines=False).set_main_model(cfg, module)

        def full_scan_predictor(inp: TensorDict) -> None:
            volumes = {key: tensor for key, tensor in inp.items() if key != AFFINE}
            sample = PipelineSample(volumes=volumes, affine=inp[AFFINE])
            seg_module(sample)
            inp[PRED_SEG_INDICES] = sample.volumes[PRED_SEG_INDICES]
            inp[PRED_SEG_PROBS] = sample.volumes[PRED_SEG_PROBS]

        # Create callback
        callbacks.append(SegmentationCallback(experiment,
                                              training_cases,
                                              validation_cases,
                                              test_cases,
                                              full_scan_filenames,
                                              full_scan_predictor))

    # Train
    trainer = Trainer(devices=[gpu], logger=False, enable_checkpointing=False, num_sanity_val_steps=0, callbacks=callbacks, max_epochs=cfg.train.max_epochs, accumulate_grad_batches=cfg.train.batch_size)
    trainer.fit(module, datamodule=datamodule)


if __name__ == '__main__':
    set_logger()
    typer.run(main)
