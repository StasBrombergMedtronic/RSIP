from rsip.src.modules import ReadVolumes, WriteResults, SegmentationPipeline, PipelineSample, Module

from typing import Annotated, Optional, List, Sequence, Union, Tuple
from tempfile import TemporaryDirectory
import os
from warnings import warn

from useful_types import StrPath
import typer
from typer import Option
from loop import loop_over
from rsip.src.typings import FileCache
from rsip.src.utils.loggers import set_logger
from rsip.src.utils.data_manager import DataManager
from rsip.src.data import (
    IMG,
    RAW_IMG_PATTERN,
    PRED_SEG_INDICES,
    PRED_SEG_PROBS,
    PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP,
    PRED_AIRWAY_SIGNED_EDT_DISTANCE_MAP,
    PRED_VESSEL_SIGNED_EDT_DISTANCE_MAP,
)
from rsip.src.config import Config
from rsip.scripts.models.download_model import download_model
from rsip.src.utils.multi_model_utils import parse_experiment_name_csv


app = typer.Typer(no_args_is_help=True)


def _add_suffix_to_filename_pattern(pattern: str, suffix: str) -> str:
    if pattern.endswith('.nii.gz'):
        return pattern[:-7] + suffix + '.nii.gz'
    root, ext = os.path.splitext(pattern)
    return root + suffix + ext


def predict_many_by_experiment_name(gpu: int,
                                    main_experiment_name: Optional[str],
                                    src_directory: StrPath,
                                    src_file_pattern: str,
                                    dst_directory: StrPath,
                                    dst_file_pattern: str,
                                    additional_experiments: Optional[List[str]] = None,
                                    compute_centerlines: bool = False,
                                    split_lesions_to_ccs: bool = False,
                                    perform_postprocessing: bool = True,
                                    save_probs: bool = False,
                                    save_edt: bool = False,
                                    segmentation_weights: Optional[Sequence[float]] = None) -> None:
    """"This function performs vessel segmentation on all CT image files matching the given image file pattern using the given experiment name(s).

    Args:
        gpu: Index of GPU to be used for vessel segmentation.
        main_experiment_name: Optional name of the experiment in the ClearML experiment tracking system from which main model and configuration will be downloaded.
        src_directory: Directory inside which input CT image files will be discovered.
        src_file_pattern: The pattern to which input CT image files must match inside `src_directory`.
        dst_directory: Directory inside which output files will be saved.
        dst_file_pattern: File pattern to use when forming the output file names.
        save_probs: If True, save probability maps alongside predicted labels.
        segmentation_weights: Optional per-channel segmentation probability
            multipliers, including background. For old scalar background factor
            `x`, use `[1 / x, 1.0, ...]` with one value per segmentation channel.
    """
    with TemporaryDirectory() as temp_dir:
        main_dir = os.path.join(temp_dir, 'main')
        main_model_path, main_config_path = download_model(
            main_experiment_name, main_dir)

        downloaded_additional_models = _download_additional_models_by_experiment_name(
            additional_experiments,
            temp_dir,
        )

        predict_many_by_model_path(gpu,
                                   main_model_path,
                                   main_config_path,
                                   src_directory,
                                   src_file_pattern,
                                   dst_directory,
                                   dst_file_pattern,
                                   additional_models=downloaded_additional_models,
                                   compute_centerlines=compute_centerlines,
                                   split_lesions_to_ccs=split_lesions_to_ccs,
                                   perform_postprocessing=perform_postprocessing,
                                   save_probs=save_probs,
                                   save_edt=save_edt,
                                   segmentation_weights=segmentation_weights)


def predict_many_by_model_path(gpu: int,
                               main_model_path: Optional[StrPath],
                               main_config_path: Optional[Union[StrPath, Config]],
                               src_directory: StrPath, src_file_pattern: str,
                               dst_directory: StrPath, dst_file_pattern: str,
                               additional_models: Optional[List[Tuple[StrPath,
                                                                      StrPath, str]]] = None,
                               cache: Optional[FileCache] = None,
                               purge_cache: bool = False,
                               compute_centerlines: bool = True,
                               split_lesions_to_ccs: bool = False,
                               perform_postprocessing: bool = True,
                               save_probs: bool = False,
                               save_edt: bool = False,
                               segmentation_weights: Optional[Sequence[float]] = None) -> None:
    """This function performs vessel segmentation on all CT image files matching the given image file pattern using the given model path(s).

    Args:
        gpu: Index of GPU to be used for vessel segmentation.
        main_model_path: Path to vessel segmentation main model file.
        main_config_path: Path to vessel segmentation main model's configuration file (must be provided if `main_model_path` is provided).
        src_directory: Directory inside which input CT image files will be discovered.
        src_file_pattern: The pattern to which input CT image files must match inside `src_directory`.
        dst_directory: Directory inside which output files will be saved.
        dst_file_pattern: File pattern to use when forming the output prediction file names.
        cache: Optional cache object (conforming to the FileCache protocol) using which previosly computed segmentation files will be downloaded to save time (and newly created segmentation files will be uploaded to, to be used in the future).
        purge_cache: If True, will not download from cache (even on cache hit), but will upload to cache.
        save_probs: If True, save probability maps alongside predicted labels.
        segmentation_weights: Optional per-channel segmentation probability
            multipliers, including background. For old scalar background factor
            `x`, use `[1 / x, 1.0, ...]` with one value per segmentation channel.
    """
    # Load data
    data_manager = DataManager().add_src(src_directory, src_file_pattern)
    records = data_manager.discover_src_paths()

    if not records:
        warn(
            f'Unable to locate image files at {os.path.join(src_directory, src_file_pattern)}')

    if len(records) > 1:
        records = loop_over(records).show_progress(
            total=len, desc='Predicting' + ((cache is not None) and (not purge_cache)) * ' (with caching)')

    # Allow CLI overrides to patch nested inference fields without mutating source JSON
    main_config_overrides = {}
    if segmentation_weights is not None:
        main_config_overrides['infer.segmentation_weights'] = segmentation_weights

    volume_templates = {PRED_SEG_INDICES: os.path.join(
        dst_directory, dst_file_pattern)}
    if save_probs:
        volume_templates[PRED_SEG_PROBS] = os.path.join(
            dst_directory, _add_suffix_to_filename_pattern(dst_file_pattern, "_probmat"))
    if save_edt:
        volume_templates[PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP] = os.path.join(
            dst_directory, _add_suffix_to_filename_pattern(dst_file_pattern, "_pleura_signed_edt"))
        volume_templates[PRED_VESSEL_SIGNED_EDT_DISTANCE_MAP] = os.path.join(
            dst_directory, _add_suffix_to_filename_pattern(dst_file_pattern, "_vessel_signed_edt"))
        volume_templates[PRED_AIRWAY_SIGNED_EDT_DISTANCE_MAP] = os.path.join(
            dst_directory, _add_suffix_to_filename_pattern(dst_file_pattern, "_airway_signed_edt"))

    segmentation_pipeline = SegmentationPipeline(gpu, cache, purge_cache,
                                                 compute_centerlines=compute_centerlines,
                                                 split_lesions_to_ccs=split_lesions_to_ccs,
                                                 perform_postprocessing=perform_postprocessing)
    segmentation_pipeline.set_main_model(main_config_path,
                                         main_model_path,
                                         **main_config_overrides)

    for model_path, config_path, model_name in additional_models or []:
        segmentation_pipeline.add_model(config_path,
                                        model_path,
                                        name=model_name,
                                        **main_config_overrides)

    pipeline: List[Module] = [ReadVolumes(),
                              segmentation_pipeline,
                              WriteResults(volume_filename_templates=volume_templates,
                                           save_debug_nifti=True, save_npy_array=False)]

    for attributes, [img_filename] in records:
        sample = PipelineSample(
            volumes={IMG: img_filename},
            attributes={**attributes, '_source_image_filename': img_filename},
        )

        for module in pipeline:
            module(sample)


def _download_additional_models_by_experiment_name(
    experiment_names: Optional[List[str]],
    temp_dir: StrPath,
) -> List[Tuple[StrPath, StrPath, str]]:
    downloaded_models: List[Tuple[StrPath, StrPath, str]] = []
    for idx, experiment_name in enumerate(experiment_names or []):
        model_dir = os.path.join(temp_dir, f'additional_{idx}')
        model_path, config_path = download_model(experiment_name, model_dir)
        downloaded_models.append((model_path, config_path, experiment_name))

    return downloaded_models


@app.command()
def many_using_experiment_name(gpu: Annotated[int, Option(prompt=True, min=0)],
                               main_experiment_name: Annotated[str, Option(
                                   prompt=True)] = '',
                               src_directory: Annotated[str, Option(
                                   prompt=True)] = '/NAS/Medical/Lungd/mdt_lungs/Annotations',
                               src_file_pattern: Annotated[str, Option(
                                   prompt=True)] = RAW_IMG_PATTERN,
                               dst_directory: Annotated[str, Option(
                                   prompt=True)] = '/workspace/preds',
                               dst_file_pattern: Annotated[str, Option(
                                   prompt=True)] = '{case_id}.nii.gz',
                               compute_centerlines: Annotated[bool, Option(
                                   prompt=True)] = True,
                               split_lesions_to_ccs: Annotated[bool, Option(
                                   prompt=True)] = False,
                               perform_postprocessing: Annotated[bool, Option(
                                   prompt=True)] = True,
                               save_probs: Annotated[bool, Option(
                                   prompt=True)] = False,
                               save_edt: Annotated[bool, Option(
                                   prompt=True)] = False,
                               additional_experiments: Annotated[str, Option(
                                   help='Comma-separated experiment names. Existing labels are overwritten and new labels are appended.')] = '',
                               segmentation_weights: Annotated[Optional[List[float]], Option(help='Per-channel segmentation weights, including background. Repeat the option once per channel, e.g. --segmentation-weights 0.2 --segmentation-weights 1 --segmentation-weights 1.')] = None) -> None:
    additional_experiment_names = parse_experiment_name_csv(
        additional_experiments)
    return predict_many_by_experiment_name(gpu,
                                           main_experiment_name or None,
                                           src_directory, src_file_pattern,
                                           dst_directory, dst_file_pattern,
                                           additional_experiments=additional_experiment_names,
                                           compute_centerlines=compute_centerlines,
                                           split_lesions_to_ccs=split_lesions_to_ccs,
                                           perform_postprocessing=perform_postprocessing,
                                           save_probs=save_probs,
                                           save_edt=save_edt,
                                           segmentation_weights=segmentation_weights)


@app.command()
def one_using_experiment_name(gpu: Annotated[int, Option(prompt=True, min=0)] = 0,
                              main_experiment_name: Annotated[str, Option(
                                  prompt=True)] = 'w_bg',
                              src_filename: Annotated[str, Option(
                                  prompt=True)] = '/workspace/debug/debug_full_scan/CT.nii.gz',
                              dst_filename: Annotated[str, Option(
                                  prompt=True)] = '/workspace/debug/debug_full_scan/pred.nii.gz',
                              save_edt: Annotated[bool, Option(prompt=True)] = False) -> None:
    set_logger()
    src_directory, src_file_pattern = os.path.split(src_filename)
    dst_directory, dst_file_pattern = os.path.split(dst_filename)
    return predict_many_by_experiment_name(gpu, main_experiment_name or None, src_directory, src_file_pattern, dst_directory, dst_file_pattern, save_edt=save_edt)


@app.command()
def many_using_model_path(gpu: Annotated[str, Option(prompt=True, min=0)],
                          main_model_path: Annotated[str, Option(
                              prompt=True)] = '',
                          main_config_path: Annotated[str, Option(
                              prompt=True)] = '',
                          src_directory: Annotated[str, Option(
                              prompt=True)] = '/NAS/Medical/Lungs/mdt_lungs/Annotations',
                          src_file_pattern: Annotated[str, Option(
                              prompt=True)] = RAW_IMG_PATTERN,
                          dst_directory: Annotated[str, Option(
                              prompt=True)] = '/workspace/preds',
                          dst_file_pattern: Annotated[str, Option(
                              prompt=True)] = '{case_id}.nii.gz',
                          additional_experiments: Annotated[str, Option(
                              help='Comma-separated experiment names for additional models. Existing labels are overwritten and new labels are appended.')] = '',
                          save_probs: Annotated[bool,
                                                Option(prompt=True)] = False,
                          save_edt: Annotated[bool, Option(prompt=True)] = False):
    additional_experiment_names = parse_experiment_name_csv(
        additional_experiments)

    with TemporaryDirectory() as temp_dir:
        additional_models = _download_additional_models_by_experiment_name(
            additional_experiment_names,
            temp_dir,
        )
        return predict_many_by_model_path(gpu,
                                          main_model_path or None,
                                          main_config_path or None,
                                          src_directory,
                                          src_file_pattern,
                                          dst_directory,
                                          dst_file_pattern,
                                          additional_models=additional_models,
                                          save_probs=save_probs,
                                          save_edt=save_edt)


@app.command()
def one_using_model_path(gpu: Annotated[int, Option(prompt=True, min=0)] = 0,
                         main_model_path: Annotated[str, Option(
                             prompt=True)] = 'C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/models/w_fullscan_dc.ckpt',
                         main_config_path: Annotated[str, Option(
                             prompt=True)] = 'C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/models/w_fullscan_dc.json',
                         src_filename: Annotated[str, Option(
                             prompt=True)] = 'C:/git/gfxEngine/medGfxEngine/volumes/shared/4/ctvolume',
                         dst_filename: Annotated[str, Option(
                             prompt=True)] = 'C:/git/gfxEngine/medGfxEngine/volumes/shared/4/out.npy',
                         save_probs: Annotated[bool,
                                               Option(prompt=True)] = False,
                         save_edt: Annotated[bool, Option(prompt=True)] = False) -> None:
    set_logger()
    src_directory, src_file_pattern = os.path.split(src_filename)
    dst_directory, dst_file_pattern = os.path.split(dst_filename)
    return predict_many_by_model_path(gpu, main_model_path or None, main_config_path or None, src_directory, src_file_pattern, dst_directory, dst_file_pattern, save_probs=save_probs, save_edt=save_edt)


if __name__ == '__main__':
    app()
