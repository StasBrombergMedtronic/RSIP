from typing import Annotated, List
import os
import logging

import typer
from typer import Option

from rsip.src.utils.io import write_json
from rsip.src.utils.data_manager import DataManager
from rsip.src.data import IMG, PRED_SEG_INDICES, RAW_SEG_PATTERN, CASE_ID, PRED_SEG_PROBS, LUNGS_SEG_INDICES, RAW_CENTERLINES, SMOOTH_CENTERLINES, INPUT_SEG_INDICES
from rsip.src.modules import ReadVolumes, WriteResults, HeadAndVesselSegmentation, PipelineSample, Module, CenterlineExtraction


def main(gpu: Annotated[int, Option(prompt=True, min=0)],
         main_model_path: Annotated[str, Option(prompt=True)] = '',
         main_config_path: Annotated[str, Option(prompt=True)] = '',
         src_img_directory: Annotated[str, Option(prompt=True)] = '/NAS/Medical/Lungs/mdt/nifti',
         src_img_pattern: Annotated[str, Option(prompt=True)] = '{case_id}/CT.nii.gz',
         dst_directory: Annotated[str, Option(prompt=True)] = '/projects/mdt_lubgs/hdd/predictions',
         dst_subdirectory_pattern: Annotated[str, Option(prompt=True)] = '{case_id}',
         skip_already_analyzed_cases: Annotated[bool, Option(prompt=True)] = False) -> None:
    """This scripts performs segmentation and centerline extraction on all CT image files matching the given image file pattern.

    Optionally, CT image files for which a corresponding groundtruth vessel segmentation file exists are skipped.
    Either one of or both ROI/main models may be provided. If using only one model, it can be provided as either ROI or main.

    Args:
        gpu: Index of GPU to be used for vessel segmentation.
        roi_model_path: Path to vessel segmentation ROI model file.
        roi_config_path: Path to vessel segmentation ROI model's configuration file (must be provided if `roi_model_path` is provided).
        main_model_path: Path to vessel segmentation main model file.
        main_config_path: Path to vessel segmentation main model's configuration file (must be provided if `main_model_path` is provided).
        src_img_directory: Directory inside which input CT image files will be discovered.
        src_img_pattern: The pattern to which input CT image files must match inside `src_img_directory`.
        src_true_seg_directory: Optional Directory inside which groundtruth vessel segmentation files (corresponding to the input CT image files) are discovered.
        src_true_seg_pattern: The pattern to which input groundtruth vessel segmentation files match inside `src_img_directory`.
        skip_cases_with_true_seg: Whether or not to skip input CT image files for which a corresponding groundtruth vessel segmentation files exist.
        dst_directory: Directory inside which segmentation and centerline results will be saved.
        dst_subdirectory_pattern: Subdirectory pattern to use when forming the output subdirectory for each input CT file.
        skip_already_analyzed_cases: If True, will skip input CT files for which all output files already exist.
    """
    # Set None defaults
    roi_model_path = os.path.abspath(roi_model_path) if roi_model_path else None
    roi_config_path = os.path.abspath(roi_config_path) if roi_config_path else None
    main_model_path = os.path.abspath(main_model_path) if main_model_path else None
    main_config_path = os.path.abspath(main_config_path) if main_config_path else None

    # Discover data
    data_manager = DataManager().add_src(src_img_directory, src_img_pattern)
    records = data_manager.discover_src_paths()

    if skip_cases_with_true_seg:
        data_manager = DataManager().add_src(src_true_seg_directory, src_true_seg_pattern)
        cases_with_true_seg = {attributes[CASE_ID] for attributes, _ in data_manager.discover_src_paths()}
        records = [(attributes, paths) for attributes, paths in records if attributes[CASE_ID] not in cases_with_true_seg]

    if not records:
        logging.warning(f'Unable to locate image files at {os.path.join(src_img_directory, src_img_pattern)}')

    # Make a note of the models being used in this analysis
    write_json(os.path.join(dst_directory, 'models.json'), {'roi_model': [roi_model_path, roi_config_path], 'main_model': [main_model_path, main_config_path]})

    # Create output filename patterns
    dst_directory_template = os.path.join(dst_directory, dst_subdirectory_pattern)
    volume_filename_templates = {key: os.path.join(dst_directory_template, f'{name}.nii.gz') for key, name in zip([PRED_SEG_PROBS, PRED_SEG_INDICES, LUNGS_SEG_INDICES, INPUT_SEG_INDICES], ['confidence', 'vessels', 'head', 'roi'])}
    centerline_filename_templates = {key: os.path.join(dst_directory_template, f'{name}.txt') for key, name in zip([RAW_CENTERLINES, SMOOTH_CENTERLINES], ['raw_centerlines', 'smooth_centerlines'])}
    mesh_filename_templates = {key: os.path.join(dst_directory_template, f'{name}.stl') for key, name in zip([PRED_SEG_INDICES, LUNGS_SEG_INDICES], ['vessels', 'head'])}

    # Build and run pipeline
    pipeline: List[Module] = [ReadVolumes(),
                              HeadAndVesselSegmentation(gpu).set_roi_model(roi_config_path, roi_model_path).set_main_model(main_config_path, main_model_path),
                              CenterlineExtraction(),
                              WriteResults(volume_filename_templates, centerline_filename_templates, mesh_filename_templates)]

    for i, (attributes, [img_filename]) in enumerate(records):
        sample = PipelineSample(volumes={IMG: img_filename}, attributes=attributes)

        for filename_template in {**volume_filename_templates, **centerline_filename_templates, **mesh_filename_templates}.values():
            if not os.path.exists(filename_template.format(**attributes)):
                break
        else:
            if skip_already_analyzed_cases:
                continue

        for module in pipeline:
            _reprint(f'{i+1}/{len(records)} | Image filename: {img_filename} | Current module running: {module.__class__.__name__}')
            module(sample)


def _reprint(string: str) -> None:
    LINE_FLUSH = '\033[K'
    print(LINE_FLUSH + string, end='\r', flush=True)


if __name__ == '__main__':
    typer.run(main)
