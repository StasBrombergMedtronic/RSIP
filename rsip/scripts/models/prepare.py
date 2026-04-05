from rsip.scripts.models.predict import predict_many_by_model_path

from typing import Annotated, Optional, Dict, List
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
from rsip.src.utils.google_drive_io import download_sheet_csv
from rsip.src.utils.sample_weights_utils import (default_case_weights,
                                           is_zero_weight_vector,
                                           normalize_case_id,
                                           parse_case_weight_csv,
                                           write_case_weight_mapping)
from rsip.src.data import prepare_case, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE, TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, AUG, CENTER, TRAIN_INPUT_SEG_PATTERN, RAW_INPUT_SEG_PATTERN, IMG, TRUE_SEG_INDICES, INPUT_SEG_INDICES, CASE_ID, TRAIN_FINE_MASK_PATTERN, FINE_STRUCTURE_MASK


def main(gpu: Annotated[int, Option(prompt=True, min=0)]=0,
         main: Annotated[bool, Option(prompt=True)]=True,
         experiment_manager: Annotated[ExperimentManager, Option(prompt=True)] = ExperimentManager.CLEARML.value,
         src_data_directory: Annotated[str, Option(prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii',
         test_data_directory: Annotated[Optional[str], Option(prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/test_data_nii/',
         dst_data_directory: Annotated[Path, Option(prompt=True)] = '/projects/mdt_lungs_seg/ssd/data_prepared',
         purge_cache: Annotated[bool, Option(prompt=True)] = False,
         num_workers: Annotated[Optional[int], Option(prompt=True)] = 0) -> None:
    """Transform raw scans into training patches with reproducible metadata.

            The script handles three responsibilities beyond the historical patch generation logic:

            * It can take an optional ``test_data_directory`` and will refuse to proceed if any of those case
                identifiers appear in the source data, preventing silent leakage of leaderboard scans.
            * It optionally downloads per-case sample weights from a shared Google Sheet. When no
                ``data.sample_weight_source`` is configured (or it is explicitly set to ``"none"``), every case is
                assigned a uniform weight vector of ones so the downstream training code can still consume the
                generated ``class-weights.json`` file.

            Args:
                    gpu: Index of GPU to be used in case we need to do vessel segmentation predictions.
                    main: Whether we are preparing data for the main or ROI model. This decides which configuration to use.
                    experiment_manager: The type of experiment manager to use in case we need to do segmentation predictions (will use this manager to download the ROI model and configuration).
                    src_data_directory: Directory inside which the CT/segmentation pairs are discovered.
                    test_data_directory: Directory that contains held-out test scans; used purely for leakage detection.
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
    manager.set_dst(dst_data_directory,
                    [TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, RAW_INPUT_SEG_PATTERN, TRAIN_INPUT_SEG_PATTERN, TRAIN_FINE_MASK_PATTERN],
                    cfg.data.model_dump())
    [actual_dst_directory, *_] = manager.dst_directories
    actual_dst_directory = Path(actual_dst_directory)

    records = manager.discover_src_paths()

    if test_data_directory:
        # Ensure the held-out scans never show up in the prepared dataset by comparing
        # normalized case IDs before any files are copied over.
        test_manager = DataManager()
        test_manager.add_src(test_data_directory, [RAW_IMG_PATTERN])
        test_records = test_manager.discover_src_paths()
        dataset_case_id_map = {normalize_case_id(attrs[CASE_ID]): attrs[CASE_ID] for attrs, _ in records}
        test_case_id_map = {normalize_case_id(attrs[CASE_ID]): attrs[CASE_ID] for attrs, _ in test_records}
        overlapping_cases = set(dataset_case_id_map) & set(test_case_id_map)
        if overlapping_cases:
            overlap_display = ', '.join(sorted(dataset_case_id_map[case_id] for case_id in overlapping_cases))
            raise ValueError(
                'Test cases found both in the source data directory '
                f'({src_data_directory}) and the provided test data directory ({test_data_directory}): '
                f'{overlap_display}. Remove these cases or prepare a new dataset without them to avoid leaking evaluation data into training.'
            )

    if actual_dst_directory.is_dir():
        shutil.rmtree(actual_dst_directory)

    set_logger(actual_dst_directory/'data-prep.log')
    logging.info(f'Preparing data into {actual_dst_directory}')
    cfg.data.to_path(actual_dst_directory/'data-config.json')
    samples, dst_templates = [], []
    sample_weight_source = (cfg.data.sample_weight_source or '').strip()
    # Allow downstream training to keep consuming ``class-weights.json`` even when no sheet is supplied by
    # deterministically assigning every case a vector of ones.
    use_uniform_case_weights = (not sample_weight_source) or (sample_weight_source.lower() == 'none')
    weight_source_defined = not use_uniform_case_weights

    if weight_source_defined:
        case_weight_mapping = _load_case_weight_mapping(cfg)
    else:
        logging.info('No sample_weight_source configured; assigning weight vector of ones to every case.')
        case_weight_mapping = {}

    default_weights = default_case_weights(
        cfg.data.segmentation_fnames,
        1.0 if use_uniform_case_weights else cfg.data.sample_min_weight)
    missing_weight_cases = set()
    dataset_case_weights: Dict[str, List[float]] = {}
    for attrs, src_filenames in records:

        src_img_filename =src_filenames[0]
        #(src_img_filename, src_lung_tissue_seg_filename, src_vessels_seg_filename, src_lesions_seg_filename)
        src_seg_filenames = src_filenames[1:]
        dst_img_patch_template, dst_true_seg_patch_template, dst_input_seg_filename, dst_input_seg_patch_filename, dst_fine_mask_patch_template = manager.form_dst_paths(attrs, skip=[AUG, CENTER])


        case_id = attrs[CASE_ID]
        normalized_case_id = normalize_case_id(case_id)
        weights = case_weight_mapping.get(normalized_case_id)
        if weights is None:
            if weight_source_defined and normalized_case_id not in missing_weight_cases:
                logging.warning('Missing sample weights for case %s; using defaults.', case_id)
                missing_weight_cases.add(normalized_case_id)
            weights = default_weights
        if is_zero_weight_vector(weights):
            logging.info('Skipping case %s because its weight vector is all zeros.', case_id)
            continue
        sample = {IMG: src_img_filename, TRUE_SEG_INDICES: src_seg_filenames}

        if need_full_input_seg:
            sample[INPUT_SEG_INDICES] = dst_input_seg_filename

        dst_template = {IMG: dst_img_patch_template, TRUE_SEG_INDICES: dst_true_seg_patch_template}

        if need_input_seg_patches:
            dst_template[INPUT_SEG_INDICES] = dst_input_seg_patch_filename

        if cfg.data.fine_structure_masks is not None and cfg.data.fine_structure_masks.has_any_masks():
            dst_template[FINE_STRUCTURE_MASK] = dst_fine_mask_patch_template

        samples.append(sample)
        dst_templates.append(dst_template)

        dataset_case_weights.setdefault(case_id, list(weights))

    write_case_weight_mapping(actual_dst_directory,
                              cfg.data.sample_weights_fname,
                              dataset_case_weights)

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
    data_kwargs = cfg.data.model_dump(exclude=['input_seg',
                                               'localization_experiment_name',
                                               'lesions_rule',
                                               'fine_structure_masks',
                                               'sample_weight_source',
                                               'sample_min_weight',
                                               'sample_weights_fname'])
    # Keep config objects intact; model_dump serializes them to lists.
    data_kwargs['lesions_rule'] = cfg.data.lesions_rule
    data_kwargs['fine_structure_masks'] = cfg.data.fine_structure_masks

    (loop_over(zip(samples, dst_templates)).
     next_call_with(unpacking='*').
     map(prepare_case, **data_kwargs).
     concurrently('processes', num_workers=num_workers).
     show_progress(total=len(samples), desc='Preparing Data').
     exhaust())


def _load_case_weight_mapping(cfg: Config) -> Dict[str, List[float]]:
    """Return a case -> weight vector mapping derived from the configured sheet."""
    source = cfg.data.sample_weight_source
    if not source:
        raise ValueError('sample_weight_source must be provided when sample weighting is enabled.')

    csv_text = download_sheet_csv(source)
    if not csv_text:
        raise RuntimeError(f'Failed to download sample weights CSV from {source}.')

    mapping = parse_case_weight_csv(csv_text,
                                    list(cfg.data.segmentation_fnames),
                                    cfg.data.sample_min_weight)
    if not mapping:
        raise RuntimeError(f'No valid sample weights were found in {source}.')

    return mapping


if __name__ == '__main__':
    set_logger()
    typer.run(main)
