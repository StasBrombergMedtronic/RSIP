from rsip.scripts.models.predict import predict_many_by_model_path

from typing import Annotated, Optional
from pathlib import Path
import logging
import shutil

import typer
from typer import Option
from loop import loop_over

from rsip.src.constants import MAIN_CONFIG_FILENAME, ROI_CONFIG_FILENAME
from rsip.src.utils.loggers import set_logger
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.experiment_manager import ClearMLExperiment, LocalExperiment, Experiment, ExperimentManager
from rsip.src.config import Config
from rsip.src.data import prepare_case, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE, TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, AUG, CENTER, TRAIN_INPUT_SEG_PATTERN, RAW_INPUT_SEG_PATTERN, IMG, TRUE_SEG_INDICES, INPUT_SEG_INDICES


def main(gpu: Annotated[int, Option(prompt=True, min=0)]=0,
         main: Annotated[bool, Option(prompt=True)]=True,
         experiment_manager: Annotated[ExperimentManager, Option(prompt=True)] = ExperimentManager.CLEARML,
         src_data_directory: Annotated[str, Option(prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/',
         dst_data_directory: Annotated[Path, Option(prompt=True)] = '/projects/mdt_lungs_seg/ssd/data_prepared/',
         purge_cache: Annotated[bool, Option(prompt=True)] = False,
         num_workers: Annotated[Optional[int], Option(prompt=True)] = 10) -> None:
    """This script transforms raw data into training data.

    Depending on the configuration, we may need ROI vessel segmentations to be used as either an additional input channel or as ROI definitions for patch inference.

    Inside `dst_data_directory` a subdirectory will be created whose name is the hashed data configuration. This is so training data collections created using different configurations can
    coexist under the same directory without needing to manually switch between them. Also, each such subdirectory is deleted before preparation process starts to ensure we do not end up
    using out-of-date data.

    Args:
        gpu: Index of GPU to be used in case we need to do vessel segmentation predictions.
        main: Whether we are preparing data for the main or ROI model. This decides which configuration to use.
        experiment_manager: The type of experiment manager to use in case we need to do segmentation predictions (will use this manager to download the ROI model and configuration).
        src_data_directory: Directory inside which are the CT image file and ground truth segmentation file pairs will be discovered.
        dst_data_directory: Directory into which the transformed training data will be saved.
        purge_cache: Whether or not to ignore existing cached results for vessel segmentation.
        num_workers: The number of parallel processes across which cases are distributed. 0 means everything is done in the main process/thread.
    """
    cfg = Config.from_path(MAIN_CONFIG_FILENAME if main else ROI_CONFIG_FILENAME)
    need_full_input_seg = (cfg.data.input_seg or not cfg.infer.use_sliding_window)
    need_input_seg_patches = cfg.data.input_seg

    # Prepare source paths and destination path patterns
    manager = DataManager()

    raw_seg_patterns = []
    for seg_filename in cfg.data.segmentation_fnames:
        raw_seg_patterns.append(RAW_SEG_PATTERN_BASE + seg_filename)

    manager.add_src(src_data_directory, [RAW_IMG_PATTERN,] + raw_seg_patterns)
    manager.set_dst(dst_data_directory, [TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, RAW_INPUT_SEG_PATTERN, TRAIN_INPUT_SEG_PATTERN], dict(cfg.data))
    [actual_dst_directory, *_] = manager.dst_directories
    actual_dst_directory = Path(actual_dst_directory)

    if actual_dst_directory.is_dir():
        shutil.rmtree(actual_dst_directory)

    set_logger(actual_dst_directory/'data-prep.log')
    logging.info(f'Preparing data into {actual_dst_directory}')
    cfg.data.to_path(actual_dst_directory/'data-config.json')
    samples, dst_templates = [], []
    records = manager.discover_src_paths()

    for attrs, src_filenames in records:

        src_img_filename =src_filenames[0]
        #(src_img_filename, src_lung_tissue_seg_filename, src_vessels_seg_filename, src_lesions_seg_filename)
        src_seg_filenames = src_filenames[1:]
        dst_img_patch_template, dst_true_seg_patch_template, dst_input_seg_filename, dst_input_seg_patch_filename = manager.form_dst_paths(attrs, skip=[AUG, CENTER])


        sample = {IMG: src_img_filename, TRUE_SEG_INDICES: src_seg_filenames}


        if need_full_input_seg:
            sample[INPUT_SEG_INDICES] = dst_input_seg_filename

        dst_template = {IMG: dst_img_patch_template, TRUE_SEG_INDICES: dst_true_seg_patch_template}

        if need_input_seg_patches:
            dst_template[INPUT_SEG_INDICES] = dst_input_seg_patch_filename

        samples.append(sample)
        dst_templates.append(dst_template)

    # If ROI segmentations are needed for this model, create them in the target directory (we use caching so the model runs only once for the same image)
    if need_full_input_seg:
        if not cfg.data.localization_experiment_name:
            raise TypeError('When preparing data with configuration data.input_seg=true or infer.use_sliding_window=false, the data.localization_experiment_name field must be set.')

        experiment_type: Experiment = {ExperimentManager.LOCAL: LocalExperiment, ExperimentManager.CLEARML: ClearMLExperiment}[experiment_manager]
        experiment = experiment_type.load(cfg.data.localization_experiment_name)
        cache = experiment.get_file_cache('predictions', suffix='.nii.gz')

        roi_model_path, roi_config = experiment.get_model(), experiment.get_config()
        roi_config = Config(**roi_config)
        main_model_path = main_config = None
        predict_many_by_model_path(gpu, roi_model_path, roi_config, main_model_path, main_config, src_data_directory, RAW_IMG_PATTERN, actual_dst_directory, RAW_INPUT_SEG_PATTERN, cache, purge_cache)

    # Run prepare_case function on all cases in multiple processes
    (loop_over(zip(samples, dst_templates)).
     next_call_with(unpacking='*').
     map(prepare_case, **cfg.data.model_dump(exclude=['input_seg', 'localization_experiment_name'])).
     concurrently('processes', num_workers=num_workers).
     show_progress(total=len(samples), desc='Preparing Data').
     exhaust())


if __name__ == '__main__':
    set_logger()
    typer.run(main)
