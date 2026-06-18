"""
Compute centerlines for vessel or airway segmentations.

This script provides a CLI interface similar to evaluate.py and predict.py
for computing centerlines from segmentation predictions.
"""

from pathlib import Path
from typing import Annotated, List, Optional, Union
from warnings import warn

import numpy as np
import typer
from typer import Option
from scipy.ndimage import binary_dilation

from useful_types import StrPath
from deprecated.metrics_eytan.evaluate import evaluate_using_paths
from rsip.src.utils.io import load_nifti_np, save_nifti_np
from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.centerlines.enums_and_configs import (
    EndpointMethod,
    SliceCenteringIntensity,
    TargetMethod,
)
from rsip.src.utils.data_manager.paths import locate_files
from rsip.src.utils.loggers import set_logger
from deprecated.metrics_eytan.evaluation import iter_with_progress


app = typer.Typer(no_args_is_help=True)


def _discover_paths(directory: StrPath, pattern: str) -> List[Path]:
    """Discover files matching a pattern in a directory."""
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


def _parse_labels(labels: Union[int, List[int]]) -> List[int]:
    """Parse labels from int or list to a list of integers."""
    if isinstance(labels, int):
        return [labels]
    return list(labels)


def _create_mask_from_labels(seg: np.ndarray, labels: List[int]) -> np.ndarray:
    """Create a binary mask from a segmentation using specified labels."""
    mask = np.zeros_like(seg, dtype=bool)
    for label in labels:
        mask |= (seg == label)
    return mask


def compute_centerlines_for_case(
    scan_path: Path,
    vessel_seg_path: Path,
    vessel_seg_labels: Union[int, List[int]],
    probab_mat_path: Optional[Path],
    output_dir: Path,
    lung_seg_path: Optional[Path] = None,
    lung_seg_labels: Optional[Union[int, List[int]]] = None,
    centerline_type: str = 'vessels',
    target_map_boundary_dist: float = 5.0,
    IAL_orientation: bool = True,
    only_vessels_in_lung: bool = False,
    save_intermediate: bool = True,
) -> dict:
    """
    Compute centerlines for a single case.

    Parameters
    ----------
    scan_path : Path
        Path to the CT scan NIfTI file.
    vessel_seg_path : Path
        Path to the vessel/airway segmentation NIfTI file.
    vessel_seg_labels : int or List[int]
        Label value(s) in the vessel segmentation to use for centerline computation.
    probab_mat_path : Optional[Path]
        Path to the probability matrix NIfTI file.
    output_dir : Path
        Directory where output files will be saved.
    lung_seg_path : Optional[Path]
        Path to the lung tissue segmentation NIfTI file.
    lung_seg_labels : Optional[int or List[int]]
        Label value(s) in the lung segmentation to use as mask. If None, uses all non-zero labels.
    centerline_type : str
        Type of centerlines to compute ('vessels' or 'airways').
    target_map_boundary_dist : float
        Distance from the segmentation boundary to define the target map.
    IAL_orientation : bool
        Whether to use IAL orientation when loading NIfTI files.
    save_intermediate : bool
        Whether to save intermediate results (velocity map, travel time, etc.).

    Returns
    -------
    dict
        Dictionary containing the computed results.
    """
    # Parse labels (handles both int and list)
    vessel_labels = _parse_labels(vessel_seg_labels)

    # Load data
    scan, affine, header = load_nifti_np(
        scan_path, IAL_orientation=IAL_orientation)
    vessel_seg_data, _, _ = load_nifti_np(
        vessel_seg_path, IAL_orientation=IAL_orientation)

    # Create vessel/tube segmentation mask from specified labels
    tube_seg = _create_mask_from_labels(vessel_seg_data, vessel_labels)

    proba_mat = None
    if probab_mat_path is not None and probab_mat_path.exists():
        proba_mat, _, _ = load_nifti_np(
            probab_mat_path, IAL_orientation=IAL_orientation)

    # Load and process lung segmentation if provided
    lung_seg = None
    if lung_seg_path is not None and lung_seg_path.exists():
        lung_seg_data, _, _ = load_nifti_np(
            lung_seg_path, IAL_orientation=IAL_orientation)
        if lung_seg_labels is not None:
            lung_seg = _create_mask_from_labels(
                lung_seg_data, _parse_labels(lung_seg_labels))
        else:
            # Use all non-zero labels
            lung_seg = (lung_seg_data >= 1)

        if only_vessels_in_lung:
            # Subtract lung tissue from tube segmentation
            lung_seg_dialated = binary_dilation(lung_seg, iterations=5)
            tube_seg = tube_seg & lung_seg_dialated

    # Configure path finder based on centerline type
    if centerline_type == 'vessels':
        path_finder = LungPathsFinder(
            target_map_boundary_dist=target_map_boundary_dist,
            is_distance_in_voxels=True,
            endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
            target_method=TargetMethod.LUNG_SEG,
            slice_centering_intensity=SliceCenteringIntensity.BRIGHT,
            split_tree_to_ccs=True
        )
    elif centerline_type == 'airways':
        path_finder = LungPathsFinder(
            target_map_boundary_dist=target_map_boundary_dist,
            is_distance_in_voxels=True,
            endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
            target_method=TargetMethod.LUNG_AND_DIST,
            split_tree_to_ccs=True
        )
    else:
        raise ValueError(
            "Supporting centerline computation for 'vessels' or 'airways' only")

    # Run centerline computation
    results = path_finder.run(scan, tube_seg, affine,
                              lung_seg=lung_seg, proba_mat=proba_mat)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    save_nifti_np(results['path_img'], affine,
                  None, output_dir / "paths.nii.gz")
    save_nifti_np(results['parent_img'].astype(np.int16),
                  affine, None, output_dir / "parent_img.nii.gz")
    save_nifti_np(results['seg_reachable'].astype(
        np.uint8), affine, None, output_dir / "seg_reachable.nii.gz")

    if save_intermediate:
        save_nifti_np(results['target_map'].astype(
            np.uint8), affine, None, output_dir / "target_map.nii.gz")
        save_nifti_np(results['velocity'], affine, None,
                      output_dir / "velocity_map.nii.gz")
        save_nifti_np(results['travel_time'], affine,
                      None, output_dir / "travel_time.nii.gz")
        save_nifti_np(results['dist_from_boundary'], affine,
                      None, output_dir / "dist_from_boundary.nii.gz")
        save_nifti_np(results['endpoints'].astype(np.uint8),
                      affine, None, output_dir / "endpoints.nii.gz")

    # Delete previous graph files and save new ones
    for file in output_dir.glob('skeleton_graph_128_*.graph'):
        file.unlink()

    volume_trees = results['volume_tree']
    for i, volume_tree in enumerate(volume_trees):
        volume_tree.write(output_dir / f'skeleton_graph_128_{i}.graph')

    return results


def compute_centerlines_using_paths(
    data_path: StrPath,
    scan_file_pattern: str,
    vessel_seg_file_pattern: str,
    vessel_seg_labels: Union[int, List[int]],
    output_path: StrPath,
    lung_seg_file_pattern: Optional[str] = None,
    probab_mat_file_pattern: Optional[str] = None,
    lung_seg_labels: Optional[Union[int, List[int]]] = None,
    centerline_type: str = 'vessels',
    target_map_boundary_dist: float = 5.0,
    only_vessels_in_lung: bool = False,
    save_intermediate: bool = True,
    max_cases: Optional[int] = None,
) -> None:
    """
    Compute centerlines for multiple cases discovered via file patterns.

    Parameters
    ----------
    data_path : StrPath
        Base directory containing all data (scans, segmentations).
    scan_file_pattern : str
        Glob pattern (relative to data_path) for CT scan files.
    vessel_seg_file_pattern : str
        Glob pattern (relative to data_path) for vessel/airway segmentation files.
    vessel_seg_labels : int or List[int]
        Label value(s) in the vessel segmentation to use.
    probab_mat_file_pattern : Optional[str]
        Glob pattern (relative to data_path) for probability matrix files.
    output_path : StrPath
        Directory where output files will be saved.
    lung_seg_file_pattern : Optional[str]
        Glob pattern (relative to data_path) for lung tissue segmentation files.
    lung_seg_labels : Optional[int or List[int]]
        Label value(s) in the lung segmentation to use as mask. If None, uses all non-zero labels.
    centerline_type : str
        Type of centerlines to compute ('vessels' or 'airways').
    target_map_boundary_dist : float
        Distance from the segmentation boundary to define the target map.
    subtruct_lung : bool
        Whether to subtract lung tissue from the vessel segmentation.
    save_intermediate : bool
        Whether to save intermediate results.
    max_cases : Optional[int]
        Maximum number of cases to process. If None, process all cases.
    """
    data_directory = Path(data_path)
    output_directory = Path(output_path)

    if not data_directory.is_dir():
        raise FileNotFoundError(
            f'Data directory {data_directory} does not exist.')

    # Parse labels
    vessel_labels = _parse_labels(vessel_seg_labels)
    lung_labels = _parse_labels(
        lung_seg_labels) if lung_seg_labels is not None else None

    # Discover vessel segmentation files (these define the cases to process)
    vessel_seg_paths = _discover_paths(data_directory, vessel_seg_file_pattern)
    if not vessel_seg_paths:
        raise FileNotFoundError(
            f'No vessel segmentation files found using pattern "{vessel_seg_file_pattern}" in "{data_directory}"')

    # Limit number of cases if specified
    if max_cases is not None:
        vessel_seg_paths = vessel_seg_paths[:max_cases]

    # Process each case
    cases_processed = 0
    iterable = iter_with_progress(
        vessel_seg_paths, desc='Computing centerlines', enable=len(vessel_seg_paths) > 1)
    for vessel_seg_path in iterable:
        case_folder = vessel_seg_path.parent
        case_id = case_folder.name
        series = case_folder.parent.name

        # Construct paths for this case
        scan_pattern_filled = scan_file_pattern.format(
            series=series, case_id=case_id)
        scan_path = data_directory / scan_pattern_filled

        probab_mat_path = None
        if probab_mat_file_pattern:
            probab_mat_pattern_filled = probab_mat_file_pattern.format(
                series=series, case_id=case_id)
            probab_mat_path = data_directory / probab_mat_pattern_filled

        lung_seg_path = None
        if lung_seg_file_pattern:
            lung_pattern_filled = lung_seg_file_pattern.format(
                series=series, case_id=case_id)
            lung_seg_path = data_directory / lung_pattern_filled
            if not lung_seg_path.exists():
                lung_seg_path = None

        # Verify scan exists
        if not scan_path.exists():
            warn(
                f'CT scan not found at {scan_path} for case {case_id}, skipping.')
            continue

        # Determine output directory for this case
        # Format the output path with series and case_id if it contains placeholders
        output_path_str = str(output_directory)
        if '{series}' in output_path_str or '{case_id}' in output_path_str:
            case_output_dir = Path(output_path_str.format(
                series=series, case_id=case_id))
        else:
            case_output_dir = output_directory / series / case_id

        typer.echo(f'Processing case: {series}/{case_id}')

        try:
            results = compute_centerlines_for_case(
                scan_path=scan_path,
                vessel_seg_path=vessel_seg_path,
                vessel_seg_labels=vessel_labels,
                probab_mat_path=probab_mat_path,
                output_dir=case_output_dir,
                lung_seg_path=lung_seg_path,
                lung_seg_labels=lung_labels,
                centerline_type=centerline_type,
                target_map_boundary_dist=target_map_boundary_dist,
                only_vessels_in_lung=only_vessels_in_lung,
                save_intermediate=save_intermediate,
            )

            typer.echo(f'  Target map voxels: {results["target_map"].sum()}')
            typer.echo(f'  Endpoints found: {results["endpoints"].sum()}')
            typer.echo(
                f'  Volume trees created: {len(results["volume_tree"])}')
            cases_processed += 1

        except Exception as e:
            warn(f'Error processing case {case_id}: {e}')
            raise e

    typer.echo(f'Completed processing {cases_processed} cases.')


@app.command()
def compute_using_paths(
    data_path: Annotated[str, Option(
        '--data-path', prompt=True,
        help='Base directory containing all data (scans, segmentations).'
    )] = '/workspace/data',
    scan_file_pattern: Annotated[str, Option(
        '--scan-file-pattern', prompt=True,
        help='Glob pattern (relative to --data-path) for CT scan files.'
    )] = '{series}/{case_id}/CT.nii.gz',
    vessel_seg_file_pattern: Annotated[str, Option(
        '--vessel-seg-file-pattern', prompt=True,
        help='Glob pattern (relative to --data-path) for vessel/airway segmentation files.'
    )] = '{series}/{case_id}/pred.nii.gz',
    vessel_seg_labels: Annotated[List[int], Option(
        '--vessel-seg-labels', prompt=True,
        help='Label value(s) in the vessel segmentation (e.g., --vessel-seg-labels 1 or --vessel-seg-labels 1 2).'
    )] = [1],
    probab_mat_file_pattern: Annotated[Optional[str], Option(
        '--probab-mat-file-pattern',
        help='Glob pattern (relative to --data-path) for probability matrix files.'
    )] = None,
    output_path: Annotated[str, Option(
        '--output-path', prompt=True,
        help='Directory where output files will be saved.'
    )] = '/workspace/output',
    lung_seg_file_pattern: Annotated[Optional[str], Option(
        '--lung-seg-file-pattern',
        help='Glob pattern (relative to --data-path) for lung tissue segmentation files.'
    )] = None,
    lung_seg_labels: Annotated[Optional[List[int]], Option(
        '--lung-seg-labels',
        help='Label value(s) in the lung segmentation (e.g., --lung-seg-labels 1 2). If not provided, uses all non-zero.'
    )] = None,
    centerline_type: Annotated[str, Option(
        '--centerline-type',
        help="Type of centerlines to compute ('vessels' or 'airways')."
    )] = 'vessels',
    target_map_boundary_dist: Annotated[float, Option(
        '--target-map-boundary-dist',
        help='Distance from the segmentation boundary to define the target map.'
    )] = 5.0,
    save_intermediate: Annotated[bool, Option(
        '--save-intermediate/--no-save-intermediate',
        help='Whether to save intermediate results (velocity map, travel time, etc.).'
    )] = True,
    max_cases: Annotated[Optional[int], Option(
        '--max-cases',
        help='Maximum number of cases to process. If not provided, process all cases.'
    )] = None,
    only_vessels_in_lung: Annotated[bool, Option(
        '--subtruct-lung/--no-subtruct-lung',
        help='Whether to subtract lung tissue from the vessel segmentation.'
    )] = False,
) -> None:
    """CLI entrypoint: discover files, compute centerlines, and save results."""
    set_logger()

    compute_centerlines_using_paths(
        data_path=data_path,
        scan_file_pattern=scan_file_pattern,
        vessel_seg_file_pattern=vessel_seg_file_pattern,
        vessel_seg_labels=vessel_seg_labels,
        probab_mat_file_pattern=probab_mat_file_pattern,
        output_path=output_path,
        lung_seg_file_pattern=lung_seg_file_pattern,
        lung_seg_labels=lung_seg_labels,
        centerline_type=centerline_type,
        target_map_boundary_dist=target_map_boundary_dist,
        save_intermediate=save_intermediate,
        max_cases=max_cases,
        only_vessels_in_lung=only_vessels_in_lung
    )


if __name__ == '__main__':
    # Example usage matching my_centerlines.py setup
    data_dir = Path('C:\\Users\\eytans.EYTNAN\\Documents\\lung_seg')
    test_dir = 'test_data_nii'
    experiment = 'unet_sw0.0_clean_vessels'
    num_case = 3

    compute_using_paths(
        data_path=data_dir,
        scan_file_pattern=f'{test_dir}/{{series}}/{{case_id}}/CT.nii.gz',
        vessel_seg_file_pattern=f'predictions/{experiment}/{{series}}/{{case_id}}/pred.nii.nii.gz',
        vessel_seg_labels=2,
        # f'predictions/{experiment}/{{series}}/{{case_id}}/pred_probmat.nii.nii.gz',
        probab_mat_file_pattern=None,
        output_path=data_dir / 'predictions' / experiment,
        lung_seg_file_pattern=f'predictions/{experiment}/{{series}}/{{case_id}}/pred.nii.nii.gz',
        lung_seg_labels=[1, 2, 3, 4],
        centerline_type='vessels',
        max_cases=num_case,
    )

    compute_using_paths(
        data_path=data_dir,
        scan_file_pattern=f'{test_dir}/{{series}}/{{case_id}}/CT.nii.gz',
        vessel_seg_file_pattern=f'{test_dir}/{{series}}/{{case_id}}/vessels_seg.nii.gz',
        vessel_seg_labels=1,
        output_path=data_dir / f'{test_dir}/{{series}}/{{case_id}}',
        lung_seg_file_pattern=f'{test_dir}/{{series}}/{{case_id}}/lung_tissue_seg.nii.gz',
        lung_seg_labels=1,
        centerline_type='vessels',
        only_vessels_in_lung=True,
        max_cases=num_case,
    )

    src_data_dir = str(data_dir / test_dir)
    pred_dir = str(data_dir / 'predictions' / experiment)
    evaluate_using_paths(experiment_name=experiment,
                         gt_path=src_data_dir,
                         pleura_gt_file_pattern='{series}/{case_id}/lung_tissue_seg.nii.gz',
                         lesion_gt_file_pattern='{series}/{case_id}/lesions_seg.nii.gz',
                         vessels_graph_gt_file_pattern='{series}/{case_id}/skeleton_graph_128_{i}.graph',
                         airway_gt_file_pattern='{series}/{case_id}/AirwaysSegmentation.nii.gz',
                         vessels_seg_gt_file_pattern='{series}/{case_id}/vessels_seg.nii.gz',
                         predict_path=pred_dir,
                         pred_file_pattern='{series}/{case_id}/pred.nii.nii.gz',
                         vessels_pred_file_pattern='{series}/{case_id}/skeleton_graph_128_{i}.graph',
                         report_dir=pred_dir + '/eval',
                         process_lesions=False,
                         process_vessels=True,
                         process_pleura=False,
                         include_figures=True,
                         max_cases=num_case)
