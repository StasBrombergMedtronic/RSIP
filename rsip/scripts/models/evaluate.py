from collections import defaultdict
import re
from pathlib import Path
from typing import Any, Annotated, Dict, List, Optional, Sequence, Set, Tuple
from warnings import warn

import nibabel as nib
import typer
from typer import Option
import numpy as np

from useful_types import StrPath
from rsip.src.utils.io import load_nifti_np
from rsip.src.utils.nrrd_io import load_segmentation_nrrd_mask

from clearml import Task

from rsip.src.utils.clearml_utils import download_experiment_artifacts_to_tempdir
from rsip.src.data import RAW_IMG_PATTERN
from rsip.src.models.evaluation import (EvaluationMetrics,
                                        EvaluationRecord,
                                        iter_with_progress,
                                        render_report)
from rsip.src.models.metrics import (LesionDetectionMetric,
                                     PleuraErrorMetric,
                                     VesselConnectivityMetric)
from rsip.src.utils.data_manager.paths import locate_files
from rsip.src.utils.loggers import set_logger

app = typer.Typer(no_args_is_help=True)
VESSEL_CLASS_LABEL = 2  # background=0, lung=1, vessels=2 for default configs
OVERLAP_SEG_NRRD_NAME = 'lesions_overlap.seg.nrrd'
MAYBE_SEGMENT_NAME_FRAGMENTS = ('maybe',)


def _pathify_many(paths: Sequence[StrPath]) -> List[Path]:
    return [Path(path) for path in paths]


def _pathify_nested(paths_by_case: Sequence[Sequence[StrPath]], index: int) -> List[Path]:
    if index >= len(paths_by_case):
        return []
    return [Path(path) for path in paths_by_case[index]]


def _paths_by_case(paths: Sequence[Path]) -> Dict[str, Path]:
    return {path.parent.name: path for path in paths}


def _load_maybe_lesion_ignore_mask(
    lesion_gt_path: Optional[StrPath],
    *,
    expected_shape: Optional[Tuple[int, ...]] = None,
) -> Optional[np.ndarray]:
    if lesion_gt_path is None:
        return None

    overlap_nrrd_path = Path(lesion_gt_path).parent / OVERLAP_SEG_NRRD_NAME
    if not overlap_nrrd_path.exists():
        return None

    try:
        maybe_mask, _ = load_segmentation_nrrd_mask(
            overlap_nrrd_path,
            included_name_fragments=MAYBE_SEGMENT_NAME_FRAGMENTS,
        )
    except Exception as exc:
        warn(
            f'Skipping maybe-lesion exclusion for {lesion_gt_path}: '
            f'failed to load {overlap_nrrd_path}: {exc}'
        )
        return None

    maybe_mask = maybe_mask.astype(bool, copy=False)
    if not np.any(maybe_mask):
        return None

    if expected_shape is not None and maybe_mask.shape != expected_shape:
        warn(
            f'Skipping maybe-lesion exclusion for {lesion_gt_path}: '
            f'overlap mask shape {maybe_mask.shape} does not match lesion GT shape {expected_shape}.'
        )
        return None

    return maybe_mask


def evaluate_using_data_and_predict_paths(pleura_paths: List[StrPath],
                                          lesion_paths: List[StrPath],
                                          vessel_seg_paths: List[StrPath],
                                          airway_paths: List[StrPath],
                                          predict_paths: List[StrPath],
                                          vessels_graph_gt_paths: List[List[StrPath]],
                                          vessels_graph_pred_paths: List[List[StrPath]],
                                          case_paths: Optional[List[StrPath]] = None,
                                          scan_paths: Optional[List[StrPath]] = None,
                                          process_pleura: bool = True,
                                          process_lesions: bool = True,
                                          process_vessels: bool = True) -> List[EvaluationRecord]:
    """Evaluate multiple prediction/GT pairs and return metrics per case.

    Parameters
    ----------
    pleura_paths : list[str | Path]
        Ground-truth pleura segmentation volumes.
    lesion_paths : list[str | Path]
        Ground-truth lesion segmentation volumes.
    vessel_seg_paths : list[str | Path]
        Ground-truth vessel segmentation volumes.
    airway_paths : list[str | Path]
        Ground-truth airway segmentation volumes.
    predict_paths : list[str | Path]
        Predicted volume paths, aligned with `case_paths` (or `pleura_paths`) order.
    vessels_graph_gt_paths : list[list[str | Path]]
        Per-case vessel graph ground-truth paths.
    vessels_graph_pred_paths : list[list[str | Path]]
        Per-case vessel graph prediction paths.
    case_paths : list[str | Path], optional
        Paths used to align cases and predictions. Defaults to `pleura_paths`.
    scan_paths : list[str | Path], optional
        CT scan paths used for spacing fallback and vessel intensity histograms.
    process_pleura : bool
        Whether to compute pleura metrics.
    process_lesions : bool
        Whether to compute lesion metrics.
    process_vessels : bool
        Whether to compute vessel connectivity metrics.

    Returns
    -------
    list[EvaluationRecord]
        Metrics and metadata for each case.
    """
    pleura_gt_paths = _pathify_many(pleura_paths)
    case_paths_list = _pathify_many(
        case_paths) if case_paths is not None else pleura_gt_paths
    scan_paths_list = _pathify_many(scan_paths) if scan_paths else []
    pred_paths = _pathify_many(predict_paths)
    lesion_map = _paths_by_case(_pathify_many(lesion_paths))
    vessel_seg_map = _paths_by_case(_pathify_many(vessel_seg_paths))
    airway_map = _paths_by_case(_pathify_many(airway_paths))
    pleura_map = _paths_by_case(pleura_gt_paths)
    scan_map = _paths_by_case(scan_paths_list)

    if len(case_paths_list) != len(pred_paths):
        raise ValueError(
            'Number of case paths and prediction paths must match.')

    cases: List[Tuple[Path, Path, Optional[Path], Optional[Path], Optional[Path], Optional[Path], Optional[Path], List[Path], List[Path]]] = [
        (
            case_path,
            pred,
            pleura_map.get(case_path.parent.name),
            lesion_map.get(case_path.parent.name),
            vessel_seg_map.get(case_path.parent.name),
            airway_map.get(case_path.parent.name),
            scan_map.get(case_path.parent.name),
            _pathify_nested(vessels_graph_gt_paths, index),
            _pathify_nested(vessels_graph_pred_paths, index),
        )
        for index, (case_path, pred) in enumerate(zip(case_paths_list, pred_paths))
    ]

    evaluations: List[EvaluationRecord] = []
    iterable = iter_with_progress(
        cases, desc='Evaluating', enable=len(cases) > 1)

    for case_path, pred_path, pleura_path, lesion_path, vessel_seg_path, airway_path, scan_path, vessels_graph_gt, vessels_graph_pred in iterable:
        metrics = evaluate_single_gt_pred_pair(
            pleura_gt_path=pleura_path,
            pred_path=pred_path,
            lesion_gt_path=lesion_path,
            vessel_seg_gt_path=vessel_seg_path,
            airway_gt_path=airway_path,
            vessels_graph_gt_paths=vessels_graph_gt,
            vessels_graph_pred_paths=vessels_graph_pred,
            scan_path=scan_path,
            process_pleura=process_pleura,
            process_lesions=process_lesions,
            process_vessels=process_vessels,
        )
        evaluations.append(
            EvaluationRecord(
                gt_path=case_path,
                pred_path=pred_path,
                lesion_path=lesion_path,
                vessels_graph_gt_paths=vessels_graph_gt,
                vessels_graph_pred_paths=vessels_graph_pred,
                metrics=metrics,
                case_id=_infer_case_id(case_path, pred_path),
            )
        )
    return evaluations


def evaluate_single_gt_pred_pair(pleura_gt_path: Optional[StrPath],
                                 lesion_gt_path: Optional[StrPath],
                                 vessels_graph_gt_paths: List[StrPath],
                                 vessels_graph_pred_paths: List[StrPath],
                                 vessel_seg_gt_path: Optional[StrPath],
                                 airway_gt_path: Optional[StrPath],
                                 pred_path: StrPath,
                                 scan_path: Optional[StrPath] = None,
                                 process_pleura: bool = True,
                                 process_lesions: bool = True,
                                 process_vessels: bool = True) -> EvaluationMetrics:
    """Compute metrics for a single GT/prediction pair.

    Loads all provided modalities, applies optional masks, and evaluates the
    requested metric groups (pleura, lesions, vessels).
    """

    pleura_gt_data, _, pleura_gt_header = load_nifti_np(
        str(pleura_gt_path), IAL_orientation=True) if pleura_gt_path is not None else (None, None, None)

    lesion_gt_data, _, lesion_gt_header = load_nifti_np(
        str(lesion_gt_path), IAL_orientation=True) if lesion_gt_path is not None else (None, None, None)

    vessel_seg_gt_data, _, vessel_seg_gt_header = load_nifti_np(
        str(vessel_seg_gt_path), IAL_orientation=True) if vessel_seg_gt_path is not None else (None, None, None)

    airway_gt_data, _, airway_gt_header = load_nifti_np(
        str(airway_gt_path), IAL_orientation=True) if airway_gt_path is not None else (None, None, None)

    pred_data, _, pred_header = load_nifti_np(
        str(pred_path), IAL_orientation=True)

    spacing = None
    for header in (pleura_gt_header, lesion_gt_header, vessel_seg_gt_header, airway_gt_header, pred_header):
        if header is not None:
            spacing = header.get_zooms()[:3]
            break

    pleura_metric = None
    if process_pleura:
        if pleura_gt_data is None:
            warn('Skipping pleura metric because pleura GT was not provided for this case.')
        else:
            pleura_gt_bool = pleura_gt_data.astype(bool)
            if airway_gt_data is not None:
                pleura_gt_bool &= ~airway_gt_data.astype(bool)
            if vessel_seg_gt_data is not None:
                pleura_gt_bool &= ~vessel_seg_gt_data.astype(bool)
            if lesion_gt_data is not None:
                pleura_gt_bool &= ~lesion_gt_data.astype(bool)

            pleura_metric = PleuraErrorMetric().evaluate(
                pred=pred_data,
                gt=pleura_gt_bool,
                spacing=spacing,
            )

    lesion_metric = None
    if process_lesions and lesion_gt_path is not None:
        maybe_lesion_ignore_mask = _load_maybe_lesion_ignore_mask(
            lesion_gt_path,
            expected_shape=lesion_gt_data.shape if lesion_gt_data is not None else None,
        )
        lesion_metric = LesionDetectionMetric().evaluate(
            pred=pred_data,
            gt=lesion_gt_data,
            spacing=spacing,
            ignore_pred_mask=maybe_lesion_ignore_mask,
        )

    vessel_metric = None
    if process_vessels and vessels_graph_gt_paths and vessels_graph_pred_paths:
        if pleura_gt_data is None:
            warn(
                'Skipping vessel metric because pleura GT (lung mask) was not provided for this case.')
        else:
            lung_mask = pleura_gt_data.astype(bool)
            gt_vessel_mask = vessel_seg_gt_data.astype(
                bool) if vessel_seg_gt_data is not None else None
            pred_vessel_mask = pred_data == VESSEL_CLASS_LABEL if pred_data is not None else None
            scan_data = None
            scan_candidate = None
            scan_source = None
            if scan_path is not None:
                scan_candidate = Path(scan_path)
                scan_source = 'pattern'
            elif pleura_gt_path is not None:
                scan_candidate = Path(pleura_gt_path).parent / 'CT.nii.gz'
            if scan_candidate is not None:
                if scan_candidate.exists():
                    try:
                        scan_data, _, _ = load_nifti_np(
                            str(scan_candidate), IAL_orientation=True)
                    except Exception as exc:  # pragma: no cover - best effort scan load
                        warn(
                            f'Failed to load CT scan for vessel intensity histogram from {scan_candidate}: {exc}')
                elif scan_source is not None:
                    warn(
                        f'CT scan not found for vessel intensity histogram at {scan_candidate}')
            vessel_metric = VesselConnectivityMetric().evaluate(
                pred_paths=vessels_graph_pred_paths,
                gt_paths=vessels_graph_gt_paths,
                gt_lung_mask=lung_mask,
                pred_lung_mask=pred_data == 1,
                gt_vessel_mask=gt_vessel_mask,
                pred_vessel_mask=pred_vessel_mask,
                scan_volume=scan_data,
            )
    elif process_vessels:
        warn('Skipping vessel metric because vessel graphs were not provided for this case.')

    return EvaluationMetrics(
        pleura_metric=pleura_metric,
        lesion_metric=lesion_metric,
        vessel_metric=vessel_metric,
    )


def create_report_using_data_and_predict_paths(pleura_paths: List[StrPath],
                                               lesion_paths: List[StrPath],
                                               predict_paths: List[StrPath],
                                               vessel_seg_paths: List[StrPath],
                                               airway_paths: List[StrPath],
                                               vessels_graph_gt_paths: List[List[StrPath]],
                                               vessels_graphs_pred_paths: List[List[StrPath]],
                                               dst_directory: StrPath,
                                               case_paths: Optional[List[StrPath]] = None,
                                               scan_paths: Optional[List[StrPath]] = None,
                                               experiment_name: Optional[str] = None,
                                               include_figures: bool = False,
                                               process_pleura: bool = True,
                                               process_lesions: bool = True,
                                               process_vessels: bool = True,
                                               clearml_logger: Optional[Any] = None) -> Path:
    """Run evaluation for multiple cases and render a Markdown/JSON report."""
    evaluations = evaluate_using_data_and_predict_paths(
        pleura_paths=pleura_paths,
        lesion_paths=lesion_paths,
        vessel_seg_paths=vessel_seg_paths,
        airway_paths=airway_paths,
        predict_paths=predict_paths,
        vessels_graph_gt_paths=vessels_graph_gt_paths,
        vessels_graph_pred_paths=vessels_graphs_pred_paths,
        case_paths=case_paths,
        scan_paths=scan_paths,
        process_pleura=process_pleura,
        process_lesions=process_lesions,
        process_vessels=process_vessels,
    )

    return render_report(
        evaluations=evaluations,
        dst_directory=dst_directory,
        experiment_name=experiment_name,
        include_figures=include_figures,
        process_pleura=process_pleura,
        process_lesions=process_lesions,
        process_vessels=process_vessels,
        clearml_logger=clearml_logger,
    )


def _infer_case_id(gt_path: Optional[Path], pred_path: Path) -> str:
    if gt_path is not None:
        series = gt_path.parent.parent.name
        case_id_part = gt_path.parent.name
        return f'{series}_{case_id_part}'
    series = pred_path.parent.parent.name
    case_id_part = pred_path.parent.name
    return f'{series}_{case_id_part}'


def _discover_paths(directory: StrPath, pattern: str) -> List[Path]:
    directory_path = Path(directory)
    if not directory_path.is_dir():
        raise FileNotFoundError(
            f'Source directory {directory_path} does not exist.')

    path_pattern = str(directory_path / pattern)
    matches = locate_files(path_pattern)
    if not matches:
        warn(f'No files matched pattern "{pattern}" inside "{directory_path}"')
        return []

    return [Path(paths[0]) for _, paths in matches]


def _discover_vessels_map(directory: StrPath, pattern: str) -> Dict[str, List[Path]]:
    directory_path = Path(directory)
    if not directory_path.is_dir():
        raise FileNotFoundError(
            f'Source directory {directory_path} does not exist.')

    path_pattern = str(directory_path / pattern)
    matches = locate_files(path_pattern)
    vessels_map: Dict[str, List[Path]] = defaultdict(list)
    for _, paths in matches:
        path = Path(paths[0])
        case_id = path.parent.name
        vessels_map[case_id].append(path)
    return dict(vessels_map)


def _discover_gt_pred_pairs(gt_directory: StrPath,
                            gt_pattern: str,
                            predict_directory: StrPath,
                            pred_pattern: str) -> Tuple[List[Path], List[Path]]:
    gt_directory_path = Path(gt_directory)
    pred_directory_path = Path(predict_directory)

    if not gt_directory_path.is_dir():
        raise FileNotFoundError(
            f'Source directory {gt_directory_path} does not exist.')

    if not pred_directory_path.is_dir():
        raise FileNotFoundError(
            f'Prediction directory {pred_directory_path} does not exist.')

    gt_pattern_path = str(gt_directory_path / gt_pattern)
    pred_pattern_path = str(pred_directory_path / pred_pattern)

    gt_records = locate_files(gt_pattern_path)
    if not gt_records:
        raise FileNotFoundError(
            f'No ground-truth files discovered using pattern "{gt_pattern}" inside "{gt_directory_path}"')

    paired_records = locate_files(gt_pattern_path, pred_pattern_path)
    if not paired_records:
        raise FileNotFoundError(
            f'No prediction files matched pattern "{pred_pattern}" inside "{pred_directory_path}"')

    gt_paths: List[Path] = []
    pred_paths: List[Path] = []
    matched_gt: Set[str] = set()

    for _, paths in paired_records:
        gt_paths.append(Path(paths[0]))
        pred_paths.append(Path(paths[1]))
        matched_gt.add(paths[0])

    all_gt_paths = {paths[0] for _, paths in gt_records}
    # if all_gt_paths - matched_gt:
    #     raise FileNotFoundError(
    #         'Missing predictions for ground-truth files: ' + ', '.join(sorted(all_gt_paths - matched_gt)))

    return gt_paths, pred_paths


@app.command()
def evaluate_using_paths(gt_path: Annotated[str, Option(
        '--gt-path', prompt=True, help='Directory that stores the ground-truth volumes.')] = '/workspace/data',
        pleura_gt_file_pattern: Annotated[str, Option(
            '--pleura-gt-file-pattern', prompt=True, help='Glob pattern (relative to --gt-path) that selects pleura segmentation volumes.')] = RAW_IMG_PATTERN,
        scan_file_pattern: Annotated[str, Option(
            '--scan-file-pattern', prompt=True, help='Glob pattern (relative to --gt-path) that selects CT scan volumes.')] = RAW_IMG_PATTERN,
        lesion_gt_file_pattern: Annotated[str, Option(
            '--lesion-gt-file-pattern', prompt=True, help='Glob pattern (relative to --gt-path) that selects lesion segmentation files.')] = '{series}/{case_id}/lesions_seg.nii.gz',
        vessels_graph_gt_file_pattern: Annotated[str, Option(
            '--vessels-graph-gt-file-pattern', prompt=True, help='Glob pattern (relative to --gt-path) that selects vessels GT files.')] = '{series}/{case_id}/skeleton_graph_128_{i}.graph',
        airway_gt_file_pattern: Annotated[str, Option(
            '--airway-gt-file-pattern', prompt=True, help='Glob pattern (relative to --gt-path) that selects airway GT files.')] = '{series}/{case_id}/AirwaysSegmentation.nii.gz',
        vessels_seg_gt_file_pattern: Annotated[str, Option(
            '--vessels-seg-gt-file-pattern', prompt=True, help='Glob pattern (relative to --gt-path) that selects vessel segmentation GT files.')] = '{series}/{case_id}/vessels_seg.nii.gz',
        predict_path: Annotated[str, Option(
            '--predict-path', prompt=True, help='Directory that stores the prediction artifacts.')] = '/workspace/predictions',
        pred_file_pattern: Annotated[str, Option(
            '--pred-file-pattern', prompt=True, help='Glob pattern (relative to --predict-path) for prediction files.')] = '{case_id}_pred.nii.gz',
        vessels_pred_file_pattern: Annotated[str, Option(
            '--vessels-pred-file-pattern', prompt=True, help='Glob pattern (relative to --predict-path) for vessels prediction files.')] = '{series}/{case_id}/skeleton_graph_128_{i}.graph',
        report_dir: Annotated[str, Option(
            '--report-dir', prompt=True, help='Directory where evaluation reports will be saved.')] = '/workspace/eval',
        experiment_name: Annotated[Optional[str], Option(
            '--experiment-name', help='Label shown in the report title and directory name.')] = None,
        include_figures: Annotated[bool, Option(
            help='Embed generated figures into report Markdown', show_default=True)] = False,
        process_pleura: Annotated[bool, Option(
            help='Include pleura metric in report', show_default=True)] = True,
        process_lesions: Annotated[bool, Option(
            help='Include lesion metric in report', show_default=True)] = True,
        process_vessels: Annotated[bool, Option(
            help='Include vessel metric in report', show_default=True)] = True,
        max_cases: Annotated[Optional[int], Option(
            '--max-cases', help='Maximum number of cases to process. If not provided, process all cases.')] = None,
        clearml_logger: Annotated[Optional[Any], Option(hidden=True)] = None) -> None:
    """CLI entrypoint: discover files, run evaluation, and save a report."""
    set_logger()

    case_pattern = pleura_gt_file_pattern if process_pleura else scan_file_pattern
    if not case_pattern:
        raise ValueError(
            'Case discovery pattern is empty; provide --scan-file-pattern or --pleura-gt-file-pattern.')

    case_paths, pred_paths = _discover_gt_pred_pairs(
        gt_directory=gt_path,
        gt_pattern=case_pattern,
        predict_directory=predict_path,
        pred_pattern=pred_file_pattern,
    )

    # Limit number of cases if specified
    if max_cases is not None:
        case_paths = case_paths[:max_cases]
        pred_paths = pred_paths[:max_cases]

    pleura_paths: List[Path] = []
    use_pleura = bool(pleura_gt_file_pattern) and (
        process_pleura or pleura_gt_file_pattern != scan_file_pattern)
    if use_pleura:
        pleura_paths = _discover_paths(gt_path, pleura_gt_file_pattern)

    scan_paths = _discover_paths(
        gt_path, scan_file_pattern) if scan_file_pattern else []
    lesion_paths = _discover_paths(gt_path, lesion_gt_file_pattern)
    vessel_seg_paths = _discover_paths(gt_path, vessels_seg_gt_file_pattern)
    airway_paths = _discover_paths(gt_path, airway_gt_file_pattern)

    vessels_graph_gt_map = _discover_vessels_map(
        gt_path, vessels_graph_gt_file_pattern)
    vessels_graph_pred_map = _discover_vessels_map(
        predict_path, vessels_pred_file_pattern)

    vessels_gt_lists = [vessels_graph_gt_map.get(
        Path(case_path).parent.name, []) for case_path in case_paths]
    vessels_pred_lists = [vessels_graph_pred_map.get(
        Path(case_path).parent.name, []) for case_path in case_paths]

    report_path = create_report_using_data_and_predict_paths(
        pleura_paths=pleura_paths,
        lesion_paths=lesion_paths,
        predict_paths=pred_paths,
        vessels_graph_gt_paths=vessels_gt_lists,
        vessels_graphs_pred_paths=vessels_pred_lists,
        vessel_seg_paths=vessel_seg_paths,
        airway_paths=airway_paths,
        case_paths=case_paths,
        scan_paths=scan_paths,
        dst_directory=report_dir,
        experiment_name=experiment_name,
        include_figures=include_figures,
        process_pleura=process_pleura,
        process_lesions=process_lesions,
        process_vessels=process_vessels,
        clearml_logger=clearml_logger,
    )
    typer.echo(f'Report saved to {report_path}')
    return report_path


@app.command()
def evaluate_clearml_experiment(
    experiment_name: Annotated[str, Option(
        '--experiment-name', prompt=True, help='Name of the ClearML experiment to evaluate.')] = 'sarit1full_lesions_dice_equal_cldice_0.1',
    dst_directory: Annotated[Optional[str], Option(
        '--dst-directory', help='Directory where evaluation reports will be saved. If not provided, uses ClearML temporary directory.')] = 'predictions/sarit1full_lesions_dice_equal_cldice_0.1',
):
    """Download ClearML artifacts for an experiment and generate an evaluation report."""

    set_logger()

    clearml_task = Task.current_task()
    if clearml_task is None or clearml_task.name != experiment_name:
        tasks = Task.get_tasks(
            project_name='Segmentation',
            task_name=f'^{re.escape(experiment_name)}$',
            allow_archived=False,
        )
        clearml_task = tasks[0] if tasks else None

    clearml_logger = clearml_task.get_logger() if clearml_task else None

    with download_experiment_artifacts_to_tempdir(experiment_name) as tempdir:
        typer.echo(f'Downloaded experiment artifacts to {tempdir}')
        report_path = evaluate_using_paths(
            gt_path='/NAS/Medical/Lungs/Medtronic/lung_seg/test_data_nii/',
            pleura_gt_file_pattern='{series}/{case_id}/lung_tissue_seg.nii.gz',
            lesion_gt_file_pattern='{series}/{case_id}/lesions_seg.nii.gz',
            vessels_graph_gt_file_pattern='{series}/{case_id}/skeleton_graph_128_{i}.graph',
            predict_path=str(Path(tempdir)),
            pred_file_pattern='{case_id}/{case_id}.nii.gz',
            vessels_pred_file_pattern='{series}/{case_id}/skeleton_graph_128_{i}.graph',
            report_dir=str(
                Path(f'{dst_directory}') if dst_directory else Path(tempdir) / 'eval'),
            experiment_name=experiment_name,
            process_lesions=False,
            process_vessels=False,
            process_pleura=True,
            include_figures=False,
            clearml_logger=clearml_logger,
        )

        # upload the report.md and report.json to ClearML as artifacts, temporarily marking task started if needed
        if clearml_task:
            report_md_path = report_path / 'report.md'
            report_json_path = report_path / 'report.json'

            status = clearml_task.status

            if status not in {'started', 'completed', 'failed', 'stopped', 'in_progress'}:
                raise ValueError(
                    f'Trying to upload artifact to task with unexpected status: {status}'
                )

            if status not in {'started', 'in_progress'}:
                clearml_task.mark_started()

            try:
                clearml_task.upload_artifact(
                    name='evaluation_report_md',
                    artifact_object=report_md_path,
                    wait_on_upload=True,
                )
                clearml_task.upload_artifact(
                    name='evaluation_report_json',
                    artifact_object=report_json_path,
                    wait_on_upload=True,
                )
            finally:
                if status == 'completed':
                    clearml_task.mark_completed()
                elif status == 'failed':
                    clearml_task.mark_failed()
                elif status == 'stopped':
                    clearml_task.mark_stopped()


if __name__ == '__main__':
    experiment = 'unet_sw0.0_clean_vessels'
    src_data_dir = 'C:\\Users\\ITAY_WEISS\\Documents\\lung_seg\\test_data_nii'
    pred_dir = f'C:\\Users\\ITAY_WEISS\\Documents\\lung_seg\\predictions\\{experiment}'

    evaluate_using_paths(experiment_name=experiment,
                         gt_path=src_data_dir,
                         pleura_gt_file_pattern='{series}/{case_id}/lung_tissue_seg.nii.gz',
                         lesion_gt_file_pattern='{series}/{case_id}/lesions_seg.nii.gz',
                         vessels_graph_gt_file_pattern='{series}/{case_id}/skeleton_graph_128_{i}.graph',
                         airway_gt_file_pattern='{series}/{case_id}/AirwaysSegmentation.nii.gz',
                         vessels_seg_gt_file_pattern='{series}/{case_id}/vessels_seg.nii.gz',
                         predict_path=pred_dir,
                         pred_file_pattern='{series}/{case_id}/pred.nii.gz',
                         vessels_pred_file_pattern='{series}/{case_id}/skeleton_graph_128_{i}.graph',
                         report_dir=pred_dir + '/eval',
                         process_lesions=False,
                         process_vessels=True,
                         process_pleura=False,
                         include_figures=True,
                         max_cases=3)
