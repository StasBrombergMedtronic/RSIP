from typing import Annotated, Optional, Dict, List, Set, Tuple, Any
from pathlib import Path, PurePosixPath
import logging
import shutil

import typer
from typer import Option
from loop import loop_over

from rsip.src.constants import MAIN_CONFIG_FILENAME, TUNING_SET_CASES_FILENAME
from rsip.src.utils.loggers import set_logger
from rsip.src.utils.data_manager import DataManager
from rsip.src.config import Config
from rsip.src.utils.case_lists import normalize_case_id, read_case_ids_csv
from rsip.src.utils.google_drive_io import download_sheet_csv
from rsip.src.utils.sample_weights_utils import (default_case_weights,
                                                 is_zero_weight_vector,
                                                 parse_case_weight_csv,
                                                 write_case_weight_mapping)
from rsip.src.data import prepare_case, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE, TRAIN_IMG_PATTERN, TRAIN_CONTEXT_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN, AUG, CENTER, IMG, CONTEXT_IMG, TRUE_SEG_INDICES, CASE_ID, SERIES, TRAIN_FINE_MASK_PATTERN, FINE_STRUCTURE_MASK, TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN, PLEURA_EDGE_DISTANCE_MAP, TRAIN_PLEURA_SIGNED_EDT_DISTANCE_MAP_PATTERN, PLEURA_SIGNED_EDT_DISTANCE_MAP, TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN, AIRWAY_SIGNED_EDT_DISTANCE_MAP, TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN, VESSEL_SIGNED_EDT_DISTANCE_MAP, DETECTION_BOXES, CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_CONTEXT_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, CPM_TRAIN_BOXES_PATTERN
from rsip.src.data.cpmnetv2 import prepare_cpmnetv2_case
from rsip.src.data.prepared_cache import write_prepared_cache_manifest


def main(src_data_directory: Annotated[str, Option(prompt=True)] = '/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii',
         dst_data_directory: Annotated[Path, Option(
             prompt=True)] = '/projects/mdt_lungs_seg/ssd/data_prepared',
         num_workers: Annotated[Optional[int], Option(prompt=True)] = 0,
         config_path: Annotated[Path, Option(help='Path to the data/preprocess config JSON.', prompt=True)] = MAIN_CONFIG_FILENAME) -> None:
    """Transform raw scans into training patches and metadata.

    Prepared-data paths are derived from the loaded config's `data` section only, so
    loss-only experiment configs with identical data settings reuse the same cache.
    """
    cfg = Config.from_path(config_path)
    if cfg.data.pipeline_kind == 'detection-based':
        _prepare_cpmnetv2(
            cfg,
            src_data_directory=src_data_directory,
            dst_data_directory=dst_data_directory,
            num_workers=num_workers,
        )
        return

    # Prepare source paths and destination path patterns
    manager = DataManager()

    raw_seg_patterns = []
    for seg_filename in cfg.data.segmentation_fnames:
        raw_seg_patterns.append(RAW_SEG_PATTERN_BASE + seg_filename)

    manager.add_src(src_data_directory, [RAW_IMG_PATTERN,] + raw_seg_patterns)
    has_fine_mask = cfg.data.fine_structure_masks is not None and cfg.data.fine_structure_masks.has_any_masks()
    has_context_patch = cfg.data.context_patch_scale is not None
    has_pleura_edge_map = cfg.data.edt_maps.pleura_edge_distance_map
    has_pleura_signed_edt_map = cfg.data.edt_maps.pleura_signed_edt_distance_map
    has_airway_signed_edt_map = cfg.data.edt_maps.airway_signed_edt_distance_map
    has_vessel_signed_edt_map = cfg.data.edt_maps.vessel_signed_edt_distance_map
    dst_patterns = [TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN]
    if has_context_patch:
        dst_patterns.append(TRAIN_CONTEXT_IMG_PATTERN)
    if has_fine_mask:
        dst_patterns.append(TRAIN_FINE_MASK_PATTERN)
    if has_pleura_edge_map:
        dst_patterns.append(TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN)
    if has_pleura_signed_edt_map:
        dst_patterns.append(TRAIN_PLEURA_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    if has_airway_signed_edt_map:
        dst_patterns.append(TRAIN_AIRWAY_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    if has_vessel_signed_edt_map:
        dst_patterns.append(TRAIN_VESSEL_SIGNED_EDT_DISTANCE_MAP_PATTERN)
    manager.set_dst(dst_data_directory, dst_patterns, cfg.data.model_dump())
    [actual_dst_directory, *_] = manager.dst_directories
    actual_dst_directory = Path(actual_dst_directory)

    records = manager.discover_src_paths()
    records, excluded_dataset_names = _filter_records_by_included_datasets(
        records,
        cfg.data.include_datasets_for_training,
    )
    held_out_case_ids = read_case_ids_csv(TUNING_SET_CASES_FILENAME)
    records, excluded_case_ids = _split_trainable_records(
        records, held_out_case_ids)
    if not records:
        include_text = ''
        if cfg.data.include_datasets_for_training:
            include_text = f' and restricting to datasets {list(cfg.data.include_datasets_for_training)}'
        raise ValueError(
            'No trainable cases remain after excluding held-out cases from '
            f'{TUNING_SET_CASES_FILENAME}{include_text} while preparing data from {src_data_directory}.'
        )

    if actual_dst_directory.is_dir():
        shutil.rmtree(actual_dst_directory)

    set_logger(actual_dst_directory/'data-prep.log')
    logging.info(f'Preparing data into {actual_dst_directory}')
    if excluded_case_ids:
        logging.info(
            'Skipping %d held-out cases from %s during preparation.',
            len(excluded_case_ids),
            TUNING_SET_CASES_FILENAME,
        )
    if cfg.data.include_datasets_for_training:
        logging.info(
            'Restricting preparation to datasets %s; skipped datasets: %s.',
            list(cfg.data.include_datasets_for_training),
            sorted(excluded_dataset_names),
        )
    cfg.data.to_path(actual_dst_directory/'data-config.json')
    write_prepared_cache_manifest(actual_dst_directory, 'segmentation')
    samples, dst_templates = [], []
    sample_weight_source = (cfg.data.sample_weight_source or '').strip()
    # Allow downstream training to keep consuming ``class-weights.json`` even when no sheet is supplied by
    # deterministically assigning every case a vector of ones.
    use_uniform_case_weights = (not sample_weight_source) or (
        sample_weight_source.lower() == 'none')
    weight_source_defined = not use_uniform_case_weights

    if weight_source_defined:
        case_weight_mapping = _load_case_weight_mapping(cfg)
    else:
        logging.info(
            'No sample_weight_source configured; assigning weight vector of ones to every case.')
        case_weight_mapping = {}

    target_segmentation_fnames = cfg.data.target_segmentation_fnames or cfg.data.segmentation_fnames
    default_weights = default_case_weights(
        list(target_segmentation_fnames),
        1.0 if use_uniform_case_weights else cfg.data.sample_min_weight)
    missing_weight_cases = set()
    dataset_case_weights: Dict[str, List[float]] = {}
    for attrs, src_filenames in records:

        src_img_filename = src_filenames[0]
        # (src_img_filename, src_lung_tissue_seg_filename, src_vessels_seg_filename, src_lesions_seg_filename)
        src_seg_filenames = src_filenames[1:]
        dst_paths = manager.form_dst_paths(attrs, skip=[AUG, CENTER])

        case_id = attrs[CASE_ID]
        normalized_case_id = normalize_case_id(case_id)
        weights = case_weight_mapping.get(normalized_case_id)
        if weights is None:
            if weight_source_defined and normalized_case_id not in missing_weight_cases:
                logging.warning(
                    'Missing sample weights for case %s; using defaults.', case_id)
                missing_weight_cases.add(normalized_case_id)
            weights = default_weights
        if is_zero_weight_vector(weights):
            logging.info(
                'Skipping case %s because its weight vector is all zeros.', case_id)
            continue
        sample = {IMG: src_img_filename, TRUE_SEG_INDICES: src_seg_filenames}

        dst_template = {IMG: dst_paths[0], TRUE_SEG_INDICES: dst_paths[1]}
        next_dst_index = 2

        if has_context_patch:
            dst_template[CONTEXT_IMG] = dst_paths[next_dst_index]
            next_dst_index += 1

        if has_fine_mask:
            dst_template[FINE_STRUCTURE_MASK] = dst_paths[next_dst_index]
            next_dst_index += 1

        if has_pleura_edge_map:
            dst_template[PLEURA_EDGE_DISTANCE_MAP] = dst_paths[next_dst_index]
            next_dst_index += 1

        if has_pleura_signed_edt_map:
            dst_template[PLEURA_SIGNED_EDT_DISTANCE_MAP] = dst_paths[next_dst_index]
            next_dst_index += 1

        if has_airway_signed_edt_map:
            dst_template[AIRWAY_SIGNED_EDT_DISTANCE_MAP] = dst_paths[next_dst_index]
            next_dst_index += 1

        if has_vessel_signed_edt_map:
            dst_template[VESSEL_SIGNED_EDT_DISTANCE_MAP] = dst_paths[next_dst_index]

        samples.append(sample)
        dst_templates.append(dst_template)

        dataset_case_weights.setdefault(case_id, list(weights))

    write_case_weight_mapping(actual_dst_directory,
                              cfg.data.sample_weights_fname,
                              dataset_case_weights)

    # Run prepare_case function on all cases in multiple processes
    data_kwargs = cfg.data.model_dump(exclude=['lesions_rule',
                                               'fine_structure_masks',
                                               'edt_maps',
                                               'sample_weight_source',
                                               'sample_min_weight',
                                               'sample_weights_fname',
                                               'include_datasets_for_training',
                                               'target_segmentation_fnames'])
    # Keep config objects intact; model_dump serializes them to lists.
    data_kwargs['lesions_rule'] = cfg.data.lesions_rule
    data_kwargs['fine_structure_masks'] = cfg.data.fine_structure_masks
    data_kwargs.update(cfg.data.edt_maps.model_dump())

    (loop_over(zip(samples, dst_templates)).
     next_call_with(unpacking='*').
     map(prepare_case, **data_kwargs).
     concurrently('processes', num_workers=num_workers).
     show_progress(total=len(samples), desc='Preparing Data').
     exhaust())


def _prepare_cpmnetv2(
    cfg: Config,
    *,
    src_data_directory: str,
    dst_data_directory: Path,
    num_workers: Optional[int],
) -> None:
    """Prepare whole cases while preserving the standard CLI and safety filters."""
    assert cfg.data.instance_annotations is not None
    assert cfg.data.preprocessor is not None and cfg.data.spacing is not None
    annotations = cfg.data.instance_annotations
    preprocessor = cfg.data.preprocessor[1]
    annotation_filenames = tuple(annotations.source_object.required_filenames)
    preprocessing_filenames = tuple(preprocessor.required_filenames)
    if len(annotation_filenames) != 1:
        raise ValueError('The current case-cache writer requires an instance source with exactly one raw file.')
    source_filenames = tuple(dict.fromkeys((*annotation_filenames, *preprocessing_filenames)))
    source_patterns = [RAW_IMG_PATTERN, *(
        RAW_SEG_PATTERN_BASE + filename for filename in source_filenames
    )]

    manager = DataManager().add_src(src_data_directory, source_patterns)
    manager.set_dst(
        dst_data_directory,
        ([CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_CONTEXT_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, CPM_TRAIN_BOXES_PATTERN]
         if cfg.data.context_patch_scale is not None else
         [CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, CPM_TRAIN_BOXES_PATTERN]),
        cfg.data.model_dump(),
    )
    [actual_dst_directory, *_] = manager.dst_directories
    actual_dst_directory = Path(actual_dst_directory)

    records = manager.discover_src_paths()
    records, excluded_dataset_names = _filter_records_by_included_datasets(
        records, cfg.data.include_datasets_for_training)
    records, excluded_case_ids = _split_trainable_records(
        records, read_case_ids_csv(TUNING_SET_CASES_FILENAME))
    if not records:
        raise ValueError('No trainable CPMNetV2 cases remain after dataset and held-out-case filtering.')

    if actual_dst_directory.is_dir():
        shutil.rmtree(actual_dst_directory)
    set_logger(actual_dst_directory / 'data-prep.log')
    logging.info('Preparing CPMNetV2 case cache into %s', actual_dst_directory)
    if excluded_case_ids:
        logging.info('Skipping %d held-out cases.', len(excluded_case_ids))
    if excluded_dataset_names:
        logging.info('Skipped datasets: %s', sorted(excluded_dataset_names))
    cfg.data.to_path(actual_dst_directory / 'data-config.json')
    write_prepared_cache_manifest(actual_dst_directory, 'detection-based')

    work = []
    for attrs, source_paths in records:
        destination = manager.form_dst_paths(attrs)
        discovered = dict(zip(source_filenames, source_paths[1:]))
        annotation_path = discovered[annotation_filenames[0]]
        lung_path = discovered[preprocessing_filenames[0]] if preprocessing_filenames else None
        work.append((
            source_paths[0],
            annotation_path,
            lung_path,
            dict(zip(((IMG, CONTEXT_IMG, TRUE_SEG_INDICES, DETECTION_BOXES)
                      if cfg.data.context_patch_scale is not None else (IMG, TRUE_SEG_INDICES, DETECTION_BOXES)), destination)),
        ))

    (loop_over(work)
     .next_call_with(unpacking='*')
     .map(prepare_cpmnetv2_case,
          instance_annotations=annotations,
          preprocessor=preprocessor,
          segmentation_fnames=cfg.data.segmentation_fnames,
          spacing=cfg.data.spacing,
          orientation=cfg.data.orientation,
          context_patch_scale=cfg.data.context_patch_scale)
     .concurrently('processes', num_workers=num_workers)
     .show_progress(total=len(work), desc='Preparing CPMNetV2 Data')
     .exhaust())


def _load_case_weight_mapping(cfg: Config) -> Dict[str, List[float]]:
    """Return a case -> weight vector mapping derived from the configured sheet."""
    source = cfg.data.sample_weight_source
    if not source:
        raise ValueError(
            'sample_weight_source must be provided when sample weighting is enabled.')

    csv_text = download_sheet_csv(source)
    if not csv_text:
        raise RuntimeError(
            f'Failed to download sample weights CSV from {source}.')

    target_segmentation_fnames = cfg.data.target_segmentation_fnames or cfg.data.segmentation_fnames
    mapping = parse_case_weight_csv(csv_text,
                                    list(target_segmentation_fnames),
                                    cfg.data.sample_min_weight)
    if not mapping:
        raise RuntimeError(f'No valid sample weights were found in {source}.')

    return mapping


def _split_trainable_records(records: List[Tuple[Dict[str, Any], List[str]]],
                             held_out_case_ids: Set[str]) -> Tuple[List[Tuple[Dict[str, Any], List[str]]], Set[str]]:
    """Partition discovered raw-scan records into trainable and held-out subsets."""
    trainable_records = []
    excluded_case_ids = set()

    for attributes, filenames in records:
        case_id = attributes[CASE_ID]
        if normalize_case_id(case_id) in held_out_case_ids:
            excluded_case_ids.add(case_id)
            continue

        trainable_records.append((attributes, filenames))

    return trainable_records, excluded_case_ids


def _filter_records_by_included_datasets(records: List[Tuple[Dict[str, Any], List[str]]],
                                         include_datasets: Tuple[str, ...]) -> Tuple[List[Tuple[Dict[str, Any], List[str]]], Set[str]]:
    """Keep only records whose root dataset folder is explicitly included."""
    if not include_datasets:
        return records, set()

    include_set = set(include_datasets)
    filtered_records = []
    excluded_dataset_names = set()

    for attributes, filenames in records:
        dataset_name = _root_dataset_name(attributes.get(SERIES, ''))
        if dataset_name in include_set:
            filtered_records.append((attributes, filenames))
            continue

        excluded_dataset_names.add(dataset_name)

    return filtered_records, excluded_dataset_names


def _root_dataset_name(series: Any) -> str:
    parts = PurePosixPath(str(series)).parts
    return parts[0] if parts else ''


if __name__ == '__main__':
    set_logger()
    typer.run(main)
