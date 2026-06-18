import os
import nrrd
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from collections import defaultdict, namedtuple
from typing import Callable, Dict, List, Optional, Tuple
from scipy.ndimage import distance_transform_edt, label as ndimage_label

from evo.common.voxel_set import VoxelSet
from evo.data_types import ZYXCoordinateInt
from evo.common.base_eval_result import BaseEvalResult
from evo.common.ct_volume_data import CTVolumeDataLoader
from evo.blood_vessel_segmentation.benchmark.blood_vessel_cc_pair_metrics import VesselCCPairMetrics
from evo.utils.io import case_names_from_dir, read_json, get_date_time_str, create_dir, load_nifti_data
from evo.constants import N_A, GT_KEY, PRED_KEY, CASE_ID_KEY, MEAN_ROW_ID, MAX_ROW_ID, MEDIAN_ROW_ID, STD_ROW_ID


DEFAULT_METRICS_PRECISION = 3

CCInfo = namedtuple('CCInfo', ['label', 'size'])

# 26-connectivity (faces + edges + corners) for 3D connected-component labeling.
CC_CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=np.int32)


def validate_gt_pred_shapes(gt_seg: np.ndarray, pred_seg: np.ndarray, case_id: str) -> None:
    if gt_seg.shape != pred_seg.shape:
        raise ValueError(
            f"Case {case_id}: shape mismatch \u2013 GT {gt_seg.shape} vs Pred {pred_seg.shape}")


def _decode_rsip_npy(raw: np.ndarray) -> np.ndarray:
    """Decode RSIP NPY segmentation: handles plain array, dict, or list-of-dicts with 'seg' key."""
    if raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, dict):
        result = np.asarray(raw['seg'])
    elif isinstance(raw, np.ndarray) and raw.dtype == object and len(raw) > 0 and isinstance(raw[0], dict):
        result = np.concatenate([np.asarray(d['seg']) for d in raw], axis=0)
    else:
        result = raw
    return result


def load_gt_pred_seg(gt_pred_files_paths: Dict, case_id: str) -> Tuple[np.ndarray, np.ndarray]:
    gt_file_path = gt_pred_files_paths[GT_KEY]
    pred_seg = _decode_rsip_npy(
        np.load(gt_pred_files_paths[PRED_KEY], allow_pickle=True))

    if gt_file_path.endswith('.vtk'):
        gt_seg = CTVolumeDataLoader.load(
            gt_file_path, override_type=np.uint8).volume
    elif gt_file_path.endswith('.nrrd'):
        gt_seg, _ = nrrd.read(gt_file_path)
    else:
        gt_seg = load_nifti_data(gt_file_path)

    return gt_seg, pred_seg


def process_eval_results(results: list[BaseEvalResult], precision: int = DEFAULT_METRICS_PRECISION, csv_fields: list[str] = None) -> list[dict]:
    results_dict = [r.model_dump() for r in results]
    if csv_fields is not None:
        results_dict = [{k: v for k, v in r.items() if k in csv_fields}
                        for r in results_dict]
    mean_row = {CASE_ID_KEY: MEAN_ROW_ID}
    median_row = {CASE_ID_KEY: MEDIAN_ROW_ID}
    std_row = {CASE_ID_KEY: STD_ROW_ID}
    max_row = {CASE_ID_KEY: MAX_ROW_ID}
    result_keys = results_dict[0].keys()
    numeric_keys = [key for key in result_keys if key != CASE_ID_KEY and
                    any(isinstance(r[key], (int, float)) for r in results_dict)]
    for key in result_keys:
        if key in numeric_keys:
            values = [r[key]
                      for r in results_dict if isinstance(r[key], (int, float))]
            mean_row[key] = round(np.mean(values), precision) if len(
                values) > 0 else N_A
            median_row[key] = round(
                np.median(values), precision) if len(values) > 0 else N_A
            std_row[key] = round(np.std(values), precision) if len(
                values) > 0 else N_A
            max_row[key] = np.max(values) if len(values) > 0 else N_A
        else:
            if key != CASE_ID_KEY:
                mean_row[key] = N_A
                median_row[key] = N_A
                std_row[key] = N_A
                max_row[key] = N_A

    results_dict.append(mean_row)
    results_dict.append(median_row)
    results_dict.append(std_row)
    results_dict.append(max_row)

    return results_dict


def _get_case_id_to_gt_pred_file_paths(gt_dir: str, pred_dir: str, cases_ids: list[str], gt_seg_filename: str, pred_seg_filename: str = 'seg', gt_subdir: str = '') -> dict:
    case_id_to_gt_pred_file_paths = defaultdict(dict)
    skipped = []
    for case_id in cases_ids:
        gt_base = os.path.join(
            gt_dir, case_id, gt_subdir) if gt_subdir else os.path.join(gt_dir, case_id)
        gt_candidates = [
            os.path.join(gt_base, f'{gt_seg_filename}.vtk'),
            os.path.join(gt_base, f'{gt_seg_filename}.nii.gz'),
            os.path.join(gt_base, f'{gt_seg_filename}.nii'),
            os.path.join(gt_base, f'{gt_seg_filename}.seg.nrrd'),
        ]
        gt_path = next((p for p in gt_candidates if os.path.isfile(p)), None)
        if gt_path is None:
            print(
                f"\u26a0 Skipping case {case_id}: no GT file for '{gt_seg_filename}'")
            skipped.append(case_id)
            continue

        pred_path = os.path.join(pred_dir, case_id, f'{pred_seg_filename}.npy')
        if not os.path.isfile(pred_path):
            print(
                f"\u26a0 Skipping case {case_id}: missing '{pred_seg_filename}.npy'")
            skipped.append(case_id)
            continue

        case_id_to_gt_pred_file_paths[case_id][GT_KEY] = gt_path
        case_id_to_gt_pred_file_paths[case_id][PRED_KEY] = pred_path

    if skipped:
        print(
            f"\u26a0 Skipped {len(skipped)} cases due to missing files: {skipped}")
    return case_id_to_gt_pred_file_paths


def _sort_case_ids(ids):
    return sorted(ids, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))


def _get_cases_ids(gt_dir: str, pred_dir: str, specific_cases_ids: list[str] = None) -> list[str]:
    gt_cases_ids = set(case_names_from_dir(gt_dir, specific_cases_ids))
    pred_cases_ids = set(case_names_from_dir(pred_dir, specific_cases_ids))

    common = gt_cases_ids & pred_cases_ids
    gt_only = gt_cases_ids - pred_cases_ids
    pred_only = pred_cases_ids - gt_cases_ids
    if gt_only:
        print(
            f"\u26a0 Cases in GT but not in Pred (will be skipped): {_sort_case_ids(gt_only)}")
    if pred_only:
        print(
            f"\u26a0 Cases in Pred but not in GT (will be skipped): {_sort_case_ids(pred_only)}")
    cases_ids = list(common)

    return cases_ids


def get_mask_based_on_label(volume: np.ndarray, label: int) -> np.ndarray:
    return (volume == label).astype(int)


def get_voxels_of_list_of_regions(regions: list[VoxelSet]) -> set[ZYXCoordinateInt]:
    all_voxels = set()
    for region in regions:
        all_voxels.update(region.coords)

    return all_voxels


def get_overall_regions_coverage_stats(gt_regions: list[VoxelSet], pred_regions: list[VoxelSet], precision: int = 2) -> float:
    all_gt_voxels = get_voxels_of_list_of_regions(gt_regions)
    all_pred_voxels = get_voxels_of_list_of_regions(pred_regions)
    covered_voxels = all_gt_voxels.intersection(all_pred_voxels)
    overall_coverage = round(100 * (len(covered_voxels) / len(all_gt_voxels)),
                             precision) if len(all_gt_voxels) > 0 else N_A
    return overall_coverage


def get_overall_volume_coverage_stats(gt_mask: np.ndarray, pred_mask: np.ndarray, precision: int = 2) -> float:
    num_of_gt_voxels = np.sum(gt_mask)
    covered = np.sum(gt_mask & pred_mask)
    overall_coverage = round(
        100 * float(covered / num_of_gt_voxels), precision) if num_of_gt_voxels > 0 else N_A
    return overall_coverage


def calculate_intersection_union(pred_voxels: set, gt_voxels: set) -> tuple[int, int]:
    intersection = len(pred_voxels & gt_voxels)
    union = len(pred_voxels) + len(gt_voxels) - intersection
    return intersection, union


def calculate_iou(intersection: int, union: int) -> float:
    return round(intersection / union, DEFAULT_METRICS_PRECISION) if union > 0 else N_A


def calculate_dice(intersection: int, len_pred: int, len_gt: int) -> float:
    return round(2 * intersection / (len_pred + len_gt), DEFAULT_METRICS_PRECISION) if (len_pred + len_gt) > 0 else N_A


def calculate_tp_fp_fn(len_pred: int, len_gt: int, intersection: int) -> tuple[int, int, int]:
    tp = intersection
    fp = len_pred - intersection
    fn = len_gt - intersection
    return tp, fp, fn


def calculate_precision(tp: int, fp: int) -> float:
    return round(tp / (tp + fp), DEFAULT_METRICS_PRECISION) if (tp + fp) > 0 else N_A


def calculate_recall(tp: int, fn: int) -> float:
    return round(tp / (tp + fn), DEFAULT_METRICS_PRECISION) if (tp + fn) > 0 else N_A


def calculate_fpr(fp: int, tp: int) -> float:
    return round(fp / (fp + tp), DEFAULT_METRICS_PRECISION) if (fp + tp) > 0 else N_A


def calculate_fnr(fn: int, tp: int) -> float:
    return round(fn / (fn + tp), DEFAULT_METRICS_PRECISION) if (fn + tp) > 0 else N_A


def calculate_f1_score(precision_val: float, recall_val: float) -> float:
    f1_score = N_A
    is_invalid_input = any(isinstance(val, str)
                           for val in (precision_val, recall_val))
    if not is_invalid_input and (precision_val + recall_val) > 0:
        f1_score = round(2 * (precision_val * recall_val) /
                         (precision_val + recall_val), DEFAULT_METRICS_PRECISION)
    return f1_score


def compute_error_distances_from_masks(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fp_mask, fn_mask = pred_mask & ~gt_mask, gt_mask & ~pred_mask
    gt_dist_map = distance_transform_edt(~gt_mask) if np.any(
        fp_mask) and np.any(gt_mask) else None
    pred_dist_map = distance_transform_edt(~pred_mask) if np.any(
        fn_mask) and np.any(pred_mask) else None
    fp_distances = gt_dist_map[fp_mask] if gt_dist_map is not None else np.array([
    ])
    fn_distances = pred_dist_map[fn_mask] if pred_dist_map is not None else np.array([
    ])
    return fp_distances, fn_distances


def compute_max_distance(distances: np.ndarray, precision: int = DEFAULT_METRICS_PRECISION) -> float | str:
    return N_A if len(distances) == 0 else round(float(np.max(distances)), precision)


def compute_mean_distance(distances: np.ndarray, precision: int = DEFAULT_METRICS_PRECISION) -> float | str:
    return N_A if len(distances) == 0 else round(float(np.mean(distances)), precision)


def compute_std_distance(distances: np.ndarray, precision: int = DEFAULT_METRICS_PRECISION) -> float | str:
    return N_A if len(distances) == 0 else round(float(np.std(distances)), precision)


def compute_distance_stats(distances: np.ndarray) -> tuple[float | str, float | str, float | str]:
    return compute_max_distance(distances), compute_mean_distance(distances), compute_std_distance(distances)


def calculate_tp_fp_fn_from_masks(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[int, int, int]:
    tp = int(np.sum(pred_mask & gt_mask))
    fp = int(np.sum(pred_mask & ~gt_mask))
    fn = int(np.sum(gt_mask & ~pred_mask))
    return tp, fp, fn


def calculate_detection_metrics(tp: int, fp: int, fn: int) -> tuple[float, float, float, float, float]:
    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)
    fpr = calculate_fpr(fp, tp)
    fnr = calculate_fnr(fn, tp)
    f1 = calculate_f1_score(precision, recall)
    return precision, recall, fpr, fnr, f1


def compute_cc_count_and_sizes(error_mask: np.ndarray) -> tuple[int, list[int]]:
    if not np.any(error_mask):
        return 0, []
    labeled_array, cc_count = ndimage_label(error_mask, CC_CONNECTIVITY_26)
    cc_sizes = np.bincount(labeled_array.ravel())[1:]
    return int(cc_count), sorted(cc_sizes.tolist(), reverse=True)


def get_benchmark_args(cfg_arg_name: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(f'--{cfg_arg_name}', type=str, required=True)
    parser.add_argument('--gt_dir', type=str, required=True)
    parser.add_argument('--pred_dir', type=str, required=True)
    parser.add_argument('--cases_ids', type=str, nargs='+', default=None)
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Base output directory for evaluation results')
    parser.add_argument('--gt_subdir', type=str, default='',
                        help='Subdirectory under each GT case folder containing the GT file (e.g. "Pleura")')
    return parser.parse_args()


def setup_benchmark(args: argparse.Namespace, cfg_arg_name: str, benchmark_name: str,
                    gt_seg_filename: str, pred_seg_filename: str,
                    params_cls, run_evaluation_fn: Callable,
                    gt_subdir: str = ''):
    output_dir = os.path.join(args.output_dir, get_date_time_str())
    create_dir(output_dir, exist_ok=True, assert_is_empty=False)

    gt_subdir = gt_subdir or getattr(args, 'gt_subdir', '')
    cases_ids = _get_cases_ids(args.gt_dir, args.pred_dir, args.cases_ids)
    case_id_to_gt_pred_file_paths = _get_case_id_to_gt_pred_file_paths(
        args.gt_dir, args.pred_dir, cases_ids, gt_seg_filename=gt_seg_filename, pred_seg_filename=pred_seg_filename, gt_subdir=gt_subdir)

    print(f"\n{'='*80}")
    print(f"{benchmark_name}")
    print(f"{'='*80}")
    print(f"Output directory: {output_dir}")
    print(f"Number of cases: {len(cases_ids)}")
    print(f"{'='*80}\n")

    cfg_file_path = getattr(args, cfg_arg_name)
    eval_cfg = read_json(cfg_file_path)
    eval_params = params_cls(**eval_cfg)
    results = run_evaluation_fn(
        eval_params, case_id_to_gt_pred_file_paths, output_dir, cfg_file_path)

    print(f"\n{'='*80}\n")
    return results


def compute_cc_info(mask: np.ndarray) -> Tuple[np.ndarray, int, List[CCInfo]]:
    if not np.any(mask):
        labeled_array, cc_count, cc_infos = np.zeros_like(
            mask, dtype=np.int32), 0, []
    else:
        labeled_array, cc_count = ndimage_label(mask, CC_CONNECTIVITY_26)
        cc_sizes = np.bincount(labeled_array.ravel())[1:]
        sorted_indices = np.argsort(-cc_sizes)
        cc_infos = [CCInfo(label=int(idx + 1), size=int(cc_sizes[idx]))
                    for idx in sorted_indices]

    return labeled_array, cc_count, cc_infos


def _compute_cc_diameter(coords: np.ndarray) -> float:
    n = len(coords)
    if n <= 1:
        diameter = 0.0
    elif n == 2:
        diameter = float(np.linalg.norm(coords[0] - coords[1]))
    elif n <= 3000:
        diameter = float(cdist(coords, coords).max())
    else:
        start = coords[0]
        dists_sq = np.einsum('ij,ij->i', coords - start, coords - start)
        far1_idx = np.argmax(dists_sq)
        dists_sq = np.einsum('ij,ij->i', coords -
                             coords[far1_idx], coords - coords[far1_idx])
        diameter = float(np.sqrt(dists_sq.max()))

    return diameter


def compute_all_cc_diameters(labeled: np.ndarray) -> Dict[int, float]:
    """Compute the max pairwise voxel distance (diameter) for every CC label in `labeled`.

    Single-pass implementation: extracts all foreground voxel coords once with
    np.argwhere, sorts by label, then slices per CC. Avoids the O(N) scan that
    `np.where(labeled == label)` would do for every CC.
    """
    diam_map: Dict[int, float] = {}
    nz = labeled > 0
    if np.any(nz):
        coords = np.argwhere(nz)
        labels = labeled[nz]
        order = np.argsort(labels, kind='stable')
        coords_sorted = coords[order]
        labels_sorted = labels[order]
        unique, starts = np.unique(labels_sorted, return_index=True)
        ends = np.append(starts[1:], len(labels_sorted))
        for lbl, s, e in zip(unique, starts, ends):
            diam_map[int(lbl)] = _compute_cc_diameter(
                coords_sorted[s:e].astype(np.float64))

    return diam_map


def compute_cc_diameter_stats(mask: np.ndarray, min_diameter: float = 5.0) -> Tuple[int, float, float]:
    """On a binary mask, compute (count, mean_diameter, max_diameter) over CCs whose
    diameter > ``min_diameter``. Diameter = max pairwise voxel distance inside a CC.

    Returns (0, 0.0, 0.0) if no CC passes the threshold.
    """
    if not np.any(mask):
        diams_above = []
    else:
        labeled, _ = ndimage_label(mask, CC_CONNECTIVITY_26)
        diam_map = compute_all_cc_diameters(labeled)
        diams_above = [d for d in diam_map.values() if d > min_diameter]

    if not diams_above:
        result = (0, 0.0, 0.0)
    else:
        result = (len(diams_above),
                  round(float(np.mean(diams_above)), 2),
                  round(float(np.max(diams_above)), 2))

    return result


def _find_best_pred_match(gt_cc: CCInfo, pred_labels_in_gt: np.ndarray,
                          pred_size_map: Dict[int, int]) -> Tuple[Optional[int], Optional[int], int, np.ndarray]:
    """Find the pred CC with the largest overlap with a given GT CC.

    Returns (best_pred_label, best_pred_size, best_intersection, valid_unique_pred_labels).
    """
    unique_pred_labels, counts = np.unique(
        pred_labels_in_gt, return_counts=True)
    in_map = np.array(
        [int(lbl) in pred_size_map for lbl in unique_pred_labels])
    unique_pred_labels = unique_pred_labels[in_map]
    counts = counts[in_map]

    if len(unique_pred_labels) == 0:
        best_pred_label, best_pred_size, best_intersection = None, None, 0
    else:
        best_idx = np.argmax(counts)
        best_pred_label = int(unique_pred_labels[best_idx])
        best_pred_size = pred_size_map[best_pred_label]
        best_intersection = int(counts[best_idx])

    return best_pred_label, best_pred_size, best_intersection, unique_pred_labels


def _compute_pair_metrics(gt_cc: CCInfo, pred_labels_in_gt: np.ndarray,
                          pred_size_map: Dict[int, int],
                          pred_diameter_map: Dict[int, float],
                          min_pred_cc_diameter: float) -> VesselCCPairMetrics:
    """Compute matching metrics between a single GT CC and its overlapping pred CCs."""
    if len(pred_labels_in_gt) == 0:
        best_pred_label, best_pred_size, best_iou, best_recall = None, None, 0.0, 0.0
        num_overlapping, num_overlapping_filtered = 0, 0
    else:
        best_pred_label, best_pred_size, best_intersection, unique_pred_labels = \
            _find_best_pred_match(gt_cc, pred_labels_in_gt, pred_size_map)

        if best_pred_label is None:
            best_iou, best_recall = 0.0, 0.0
            num_overlapping, num_overlapping_filtered = 0, 0
        else:
            best_union = gt_cc.size + best_pred_size - best_intersection
            best_iou = round(best_intersection / best_union,
                             DEFAULT_METRICS_PRECISION) if best_union > 0 else 0.0
            best_recall = round(best_intersection / gt_cc.size,
                                DEFAULT_METRICS_PRECISION) if gt_cc.size > 0 else 0.0
            num_overlapping = int(len(unique_pred_labels))
            num_overlapping_filtered = int(sum(
                1 for lbl in unique_pred_labels
                if pred_diameter_map.get(int(lbl), 0.0) > min_pred_cc_diameter))

    return VesselCCPairMetrics(
        gt_cc_label=gt_cc.label, gt_cc_size=gt_cc.size,
        pred_cc_label=best_pred_label, pred_cc_size=best_pred_size,
        iou=best_iou, recall=best_recall,
        num_overlapping_pred_ccs=num_overlapping,
        num_overlapping_pred_ccs_filtered=num_overlapping_filtered)


def match_gt_to_pred_ccs(gt_labeled: np.ndarray, gt_cc_infos: List[CCInfo],
                         pred_labeled: np.ndarray, pred_cc_infos: List[CCInfo],
                         min_pred_cc_diameter: float = 5.0) -> list:
    """For each GT CC, find the best matching PRED CC and count overlapping PRED CCs.

    `num_overlapping_pred_ccs_filtered` counts only those overlapping pred CCs whose
    max-pairwise-voxel diameter exceeds `min_pred_cc_diameter` (default 5 voxels).
    All pred-CC diameters are precomputed in a single pass for performance.
    """
    gt_flat = gt_labeled.ravel()
    pred_flat = pred_labeled.ravel()
    pred_size_map = {cc.label: cc.size for cc in pred_cc_infos}
    pred_diameter_map = compute_all_cc_diameters(
        pred_labeled) if pred_cc_infos else {}

    results = []
    for gt_cc in gt_cc_infos:
        gt_mask_1d = (gt_flat == gt_cc.label)
        pred_labels_in_gt = pred_flat[gt_mask_1d]
        pred_labels_in_gt = pred_labels_in_gt[pred_labels_in_gt > 0]

        pair_metrics = _compute_pair_metrics(gt_cc, pred_labels_in_gt, pred_size_map,
                                             pred_diameter_map, min_pred_cc_diameter)
        results.append(pair_metrics)

    return results


def count_overlapping_filtered_per_cc(src_labeled: np.ndarray, src_cc_infos: List['CCInfo'],
                                      tgt_labeled: np.ndarray,
                                      tgt_diameter_map: Dict[int, float],
                                      min_diameter: float = 5.0) -> List[int]:
    """For each src CC, count how many distinct tgt CCs overlap it whose diameter > min_diameter.
    Used to mirror `match_gt_to_pred_ccs` in the reverse (pred→gt) direction without
    rebuilding the full pair model.
    """
    src_flat = src_labeled.ravel()
    tgt_flat = tgt_labeled.ravel()
    counts: List[int] = []
    for src_cc in src_cc_infos:
        tgt_in = tgt_flat[src_flat == src_cc.label]
        tgt_in = tgt_in[tgt_in > 0]
        if len(tgt_in) == 0:
            counts.append(0)
            continue
        unique_tgt = np.unique(tgt_in)
        counts.append(int(sum(
            1 for lbl in unique_tgt
            if tgt_diameter_map.get(int(lbl), 0.0) > min_diameter)))
    return counts


def mean_max_nonzero(values: list) -> Tuple[float | str, float | str]:
    nz = [v for v in values if v != 0]
    mean_val, max_val = (round(float(np.mean(nz)), 3), round(
        float(np.max(nz)), 3)) if nz else (N_A, N_A)
    return mean_val, max_val
