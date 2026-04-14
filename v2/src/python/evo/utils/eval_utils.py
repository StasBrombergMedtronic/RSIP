import os
import argparse
import numpy as np
from collections import defaultdict, namedtuple
from typing import Callable, Dict, List, Optional, Tuple
from scipy.ndimage import distance_transform_edt, label as ndimage_label
from scipy.spatial.distance import cdist

from evo.common.voxel_set import VoxelSet
from evo.data_types import ZYXCoordinateInt
from evo.common.base_eval_result import BaseEvalResult
from evo.constants import N_A, GT_KEY, PRED_KEY, CASE_ID_KEY, MEAN_ROW_ID, MAX_ROW_ID
from evo.utils.io import case_names_from_dir, read_json, get_date_time_str, create_dir, load_nifti_data, load_nrrd_data, load_vtk_volume


DEFAULT_METRICS_PRECISION = 3


def validate_gt_pred_shapes(gt_seg: np.ndarray, pred_seg: np.ndarray, case_id: str) -> None:
    if gt_seg.shape != pred_seg.shape:
        raise ValueError(
            f"Case {case_id}: shape mismatch \u2013 GT {gt_seg.shape} vs Pred {pred_seg.shape}")


def _decode_rsip_npy(raw: np.ndarray) -> np.ndarray:
    """Decode RSIP NPY segmentation: handles plain array, dict, or list-of-dicts with 'seg' key."""
    if raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, dict):
        return np.asarray(raw['seg'])
    if isinstance(raw, np.ndarray) and raw.dtype == object and len(raw) > 0 and isinstance(raw[0], dict):
        return np.concatenate([np.asarray(d['seg']) for d in raw], axis=0)
    return raw


def load_gt_pred_seg(gt_pred_files_paths: Dict, case_id: str) -> Tuple[np.ndarray, np.ndarray]:
    gt_file_path = gt_pred_files_paths[GT_KEY]
    pred_seg = _decode_rsip_npy(np.load(gt_pred_files_paths[PRED_KEY], allow_pickle=True))

    if gt_file_path.endswith('.vtk'):
        gt_seg = load_vtk_volume(gt_file_path)
    elif gt_file_path.endswith('.nrrd'):
        gt_seg, header = load_nrrd_data(gt_file_path)
        target_native_shape = (pred_seg.shape[2], pred_seg.shape[1], pred_seg.shape[0])
        if gt_seg.shape != target_native_shape:
            offset_str = header.get('Segmentation_ReferenceImageExtentOffset', '0 0 0')
            offset = [int(x) for x in offset_str.strip().split()]
            full_vol = np.zeros(target_native_shape, dtype=gt_seg.dtype)
            x0, y0, z0 = offset
            sx, sy, sz = gt_seg.shape
            full_vol[x0:x0+sx, y0:y0+sy, z0:z0+sz] = gt_seg
            gt_seg = full_vol
    else:
        gt_seg = load_nifti_data(gt_file_path)

    return gt_seg, pred_seg


def process_eval_results(results: list[BaseEvalResult], precision: int = DEFAULT_METRICS_PRECISION, csv_fields: list[str] = None) -> list[dict]:
    results_dict = [r.model_dump() for r in results]
    if csv_fields is not None:
        results_dict = [{k: v for k, v in r.items() if k in csv_fields} for r in results_dict]
    mean_row = {CASE_ID_KEY: MEAN_ROW_ID}
    max_row = {CASE_ID_KEY: MAX_ROW_ID}
    result_keys = results_dict[0].keys()
    numeric_keys = [key for key in result_keys if key != CASE_ID_KEY and isinstance(results_dict[0][key], (int, float))]
    for key in result_keys:
        if key in numeric_keys:
            values = [r[key] for r in results_dict if r[key] is not None]
            mean_row[key] = round(np.mean(values), precision) if len(values) > 0 else N_A
            max_row[key] = np.max(values) if len(values) > 0 else N_A
        else:
            if key != CASE_ID_KEY:
                mean_row[key] = N_A
                max_row[key] = N_A
    
    results_dict.append(mean_row)
    results_dict.append(max_row)

    return results_dict


def _get_case_id_to_gt_pred_file_paths(gt_dir: str, pred_dir: str, cases_ids: list[str], gt_seg_filename: str, pred_seg_filename: str = 'seg', gt_subdir: str = '') -> dict:
    case_id_to_gt_pred_file_paths = defaultdict(dict)
    skipped = []
    for case_id in cases_ids:
        gt_base = os.path.join(gt_dir, case_id, gt_subdir) if gt_subdir else os.path.join(gt_dir, case_id)
        gt_candidates = [
            os.path.join(gt_base, f'{gt_seg_filename}.vtk'),
            os.path.join(gt_base, f'{gt_seg_filename}.nii.gz'),
            os.path.join(gt_base, f'{gt_seg_filename}.nii'),
            os.path.join(gt_base, f'{gt_seg_filename}.seg.nrrd'),
        ]
        gt_path = next((p for p in gt_candidates if os.path.isfile(p)), None)
        if gt_path is None:
            print(f"\u26a0 Skipping case {case_id}: no GT file for '{gt_seg_filename}'")
            skipped.append(case_id)
            continue
        
        pred_path = os.path.join(pred_dir, case_id, f'{pred_seg_filename}.npy')
        if not os.path.isfile(pred_path):
            print(f"\u26a0 Skipping case {case_id}: missing '{pred_seg_filename}.npy'")
            skipped.append(case_id)
            continue
        
        case_id_to_gt_pred_file_paths[case_id][GT_KEY] = gt_path
        case_id_to_gt_pred_file_paths[case_id][PRED_KEY] = pred_path

    if skipped:
        print(f"\u26a0 Skipped {len(skipped)} cases due to missing files: {skipped}")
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
        print(f"\u26a0 Cases in GT but not in Pred (will be skipped): {_sort_case_ids(gt_only)}")
    if pred_only:
        print(f"\u26a0 Cases in Pred but not in GT (will be skipped): {_sort_case_ids(pred_only)}")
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
    overall_coverage = round(100 * (len(covered_voxels) / len(all_gt_voxels)), precision) if len(all_gt_voxels) > 0 else N_A
    return overall_coverage


def get_overall_volume_coverage_stats(gt_mask: np.ndarray, pred_mask: np.ndarray, precision: int = 2) -> float:
    num_of_gt_voxels = np.sum(gt_mask)
    covered = np.sum(gt_mask & pred_mask)
    overall_coverage = round(100 * float(covered / num_of_gt_voxels), precision) if num_of_gt_voxels > 0 else N_A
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
    is_invalid_input = any(isinstance(val, str) for val in (precision_val, recall_val))
    if not is_invalid_input and (precision_val + recall_val) > 0:
        f1_score = round(2 * (precision_val * recall_val) / (precision_val + recall_val), DEFAULT_METRICS_PRECISION)
    return f1_score


def compute_error_distances_from_masks(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fp_mask, fn_mask = pred_mask & ~gt_mask, gt_mask & ~pred_mask
    gt_dist_map = distance_transform_edt(~gt_mask) if np.any(fp_mask) and np.any(gt_mask) else None
    pred_dist_map = distance_transform_edt(~pred_mask) if np.any(fn_mask) and np.any(pred_mask) else None
    fp_distances = gt_dist_map[fp_mask] if gt_dist_map is not None else np.array([])
    fn_distances = pred_dist_map[fn_mask] if pred_dist_map is not None else np.array([])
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
    labeled_array, cc_count = ndimage_label(error_mask)
    cc_sizes = np.bincount(labeled_array.ravel())[1:]
    return int(cc_count), sorted(cc_sizes.tolist(), reverse=True)


def get_benchmark_args(cfg_arg_name: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(f'--{cfg_arg_name}', type=str, required=True)
    parser.add_argument('--gt_dir', type=str, required=True)
    parser.add_argument('--pred_dir', type=str, required=True)
    parser.add_argument('--cases_ids', type=str, nargs='+', default=None)
    parser.add_argument('--output_dir', type=str, required=True, help='Base output directory for evaluation results')
    parser.add_argument('--gt_subdir', type=str, default='', help='Subdirectory under each GT case folder containing the GT file (e.g. "Pleura")')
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
    eval_params = params_cls.init_from_dict(eval_cfg)
    results = run_evaluation_fn(eval_params, case_id_to_gt_pred_file_paths, output_dir, cfg_file_path)

    print(f"\n{'='*80}\n")
    return results


CCInfo = namedtuple('CCInfo', ['label', 'size'])


def compute_cc_info(mask: np.ndarray) -> Tuple[np.ndarray, int, List[CCInfo]]:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=np.int32), 0, []
    labeled_array, cc_count = ndimage_label(mask)
    cc_sizes = np.bincount(labeled_array.ravel())[1:]
    sorted_indices = np.argsort(-cc_sizes)
    cc_infos = [CCInfo(label=int(idx + 1), size=int(cc_sizes[idx])) for idx in sorted_indices]
    return labeled_array, cc_count, cc_infos


def _compute_cc_diameter(coords: np.ndarray) -> float:
    n = len(coords)
    if n <= 1:
        return 0.0
    if n == 2:
        return float(np.linalg.norm(coords[0] - coords[1]))
    if n <= 3000:
        return float(cdist(coords, coords).max())
    start = coords[0]
    dists_sq = np.einsum('ij,ij->i', coords - start, coords - start)
    far1_idx = np.argmax(dists_sq)
    dists_sq = np.einsum('ij,ij->i', coords - coords[far1_idx], coords - coords[far1_idx])
    return float(np.sqrt(dists_sq.max()))


def _compute_fn_for_pair(gt_labeled: np.ndarray, pred_labeled: np.ndarray,
                         gt_cc_label: int, gt_cc_size: int,
                         pred_cc_label: Optional[int],
                         min_diameter_size: int = 5) -> dict:
    gt_cc_mask = gt_labeled == gt_cc_label
    pred_cc_mask = (pred_labeled == pred_cc_label) if pred_cc_label is not None else np.zeros_like(gt_cc_mask, dtype=bool)
    fn_mask = gt_cc_mask & ~pred_cc_mask
    fn_total = int(fn_mask.sum())
    fn_pct = round(fn_total / max(gt_cc_size, 1) * 100, 1)

    if fn_total == 0:
        return dict(fn_voxels=0, fn_pct=0.0, fn_num_ccs=0, fn_largest_size=0, fn_largest_diameter=0.0)

    fn_labeled, fn_num_ccs = ndimage_label(fn_mask)
    fn_cc_sizes = np.bincount(fn_labeled.ravel())[1:]
    largest_idx = int(np.argmax(fn_cc_sizes))
    largest_size = int(fn_cc_sizes[largest_idx])
    largest_diameter = 0.0
    if largest_size >= min_diameter_size:
        coords = np.array(np.where(fn_labeled == largest_idx + 1)).T
        largest_diameter = round(_compute_cc_diameter(coords.astype(np.float64)), 2)

    return dict(fn_voxels=fn_total, fn_pct=fn_pct, fn_num_ccs=fn_num_ccs,
                fn_largest_size=largest_size, fn_largest_diameter=largest_diameter)


def match_gt_to_pred_ccs(gt_labeled: np.ndarray, gt_cc_infos: List[CCInfo],
                         pred_labeled: np.ndarray, pred_cc_infos: List[CCInfo]) -> list:
    from evo.blood_vessel_segmentation.benchmark.vessel_cc_pair_metrics import VesselCCPairMetrics

    gt_flat = gt_labeled.ravel()
    pred_flat = pred_labeled.ravel()
    pred_size_map = {cc.label: cc.size for cc in pred_cc_infos}

    results = []
    for gt_cc in gt_cc_infos:
        gt_mask_1d = (gt_flat == gt_cc.label)
        pred_labels_in_gt = pred_flat[gt_mask_1d]
        pred_labels_in_gt = pred_labels_in_gt[pred_labels_in_gt > 0]

        best_pred_label = None
        best_pred_size = None
        best_iou = 0.0
        best_recall = 0.0
        num_overlapping = 0

        if len(pred_labels_in_gt) > 0:
            unique_pred_labels, counts = np.unique(pred_labels_in_gt, return_counts=True)
            in_map = np.array([int(lbl) in pred_size_map for lbl in unique_pred_labels])
            unique_pred_labels = unique_pred_labels[in_map]
            counts = counts[in_map]

            if len(unique_pred_labels) > 0:
                best_idx = np.argmax(counts)
                best_pred_label = int(unique_pred_labels[best_idx])
                best_pred_size = pred_size_map[best_pred_label]
                best_intersection = int(counts[best_idx])
                best_union = gt_cc.size + best_pred_size - best_intersection
                best_iou = round(best_intersection / best_union, DEFAULT_METRICS_PRECISION) if best_union > 0 else 0.0
                best_recall = round(best_intersection / gt_cc.size, DEFAULT_METRICS_PRECISION) if gt_cc.size > 0 else 0.0
                num_overlapping = int(len(unique_pred_labels))

        fn_stats = _compute_fn_for_pair(gt_labeled, pred_labeled, gt_cc.label, gt_cc.size, best_pred_label)

        results.append(VesselCCPairMetrics(
            gt_cc_label=gt_cc.label, gt_cc_size=gt_cc.size,
            pred_cc_label=best_pred_label, pred_cc_size=best_pred_size,
            iou=best_iou, recall=best_recall,
            num_overlapping_pred_ccs=num_overlapping,
            **fn_stats))

    return results

