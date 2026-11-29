import json
import os
import traceback
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from dataclasses import dataclass
from typing import Callable, Dict, List

from evo.common.voxel_set import VoxelSet
from evo.constants import GT_KEY, PRED_KEY
from evo.common.base_eval_result import BaseEvalResult
from evo.utils.io import create_dir, write_table_to_txt_tsv_csv
from evo.utils.eval_utils import (validate_gt_pred_shapes, get_mask_based_on_label,_get_cases_ids, _get_case_id_to_gt_pred_file_paths, load_gt_pred_seg,_decode_rsip_npy)

from evo.pleura_detection.benchmark.pleura_det_eval import PleuraDetEval
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams

from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval import VesselSegEval
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_params import VesselSegEvalParams

from evo.lesion_detection.benchmark.lesion_det_eval import LesionDetEval
from evo.lesion_detection.benchmark.lesion_det_eval_params import LesionDetEvalParams

from rsip.benchmarks.lesion_detection.benchmark.lesion_nrrd_filter import drop_filtered_lesion_pairs

# from evo.lung_tree.benchmark.lung_tree_seg_eval import LungTreeSegEval
# from evo.lung_tree.benchmark.lung_tree_seg_eval_params import LungTreeSegEvalParams

# from evo.lung_tree.benchmark.lung_tree_skel_eval import LungTreeSkelEval
# from evo.lung_tree.benchmark.lung_tree_skel_eval_params import LungTreeSkelEvalParams

from evo.skeleton_graph.volume_tree import VolumeTree


@dataclass
class BenchmarkDef:
    name: str
    prefix: str
    kind: str           # "seg" or "skel"
    run_fn: Callable
    enabled: bool = True


def _result_to_prefixed_row(result: BaseEvalResult, prefix: str) -> dict:
    dump = result.model_dump()
    return {f"{prefix}_{k}": dump[k] for k in result.fields() if k != 'case_id'}


# Pleura benchmark params come from the benchmark's own JSON config so a single
# place controls mediastinum zone algorithm parameters.
_PLEURA_CFG_PATH = (
    Path(__file__).resolve().parents[1]
    / "pleura_detection" / "benchmark" / "pleura_det_eval_cfg.json"
)
with open(_PLEURA_CFG_PATH, "r", encoding="utf-8") as _f:
    PLEURA_PARAMS = PleuraDetEvalParams(**json.load(_f))


def _run_pleura(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = PleuraDetEval(PLEURA_PARAMS)
    return evaluator.process(case_id, (gt_seg > 127).astype(int), (pred_seg > 127).astype(int))


# When True, both GT and PRED blood-vessel masks are intersected with the GT pleura
# mask (gt_seg > 127) before evaluation.
BV_FILTER_BY_GT_PLEURA = True

# Lesion benchmark params (including ``filter_by_nrrd_masks`` and ``nrrd_root``)
# come from the benchmark's own JSON config so a single place controls offsets,
# max label, the Dice threshold, and the NRRD filtering options.
_LESION_CFG_PATH = (
    Path(__file__).resolve().parents[1]
    / "lesion_detection" / "benchmark" / "lesion_det_eval_cfg.json"
)
with open(_LESION_CFG_PATH, "r", encoding="utf-8") as _f:
    _lesion_cfg = json.load(_f)
# NRRD filter options are runner-level here; they are not LesionDetEvalParams fields.
LESION_FILTER_BY_NRRD_MASKS = _lesion_cfg.pop("filter_by_nrrd_masks", False)
LESION_NRRD_ROOT = _lesion_cfg.pop("nrrd_root", None)
_lesion_cfg.setdefault("iou_threshold", 0.70)
LESION_PARAMS = LesionDetEvalParams.init_from_dict(_lesion_cfg)


def _run_blood_vessel(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = VesselSegEval(VesselSegEvalParams(1, 1))
    gt_bv = get_mask_based_on_label(gt_content, 1)
    pred_bv = get_mask_based_on_label(pred_content, 1)
    if BV_FILTER_BY_GT_PLEURA:
        gt_pleura = (gt_seg > 127)
        gt_bv = gt_bv & gt_pleura
        pred_bv = pred_bv & gt_pleura
    return evaluator.process(case_id, gt_bv, pred_bv)


# def _run_lung_tree(case_id, gt_seg, pred_seg, gt_content, pred_content):
#     evaluator = LungTreeSegEval(LungTreeSegEvalParams(1, 1))
#     return evaluator.process(case_id, get_mask_based_on_label(gt_content, 1),
#                              get_mask_based_on_label(pred_content, 1))


def _run_lesion(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = LesionDetEval(LESION_PARAMS)
    gt_lesions = VoxelSet.get_voxel_sets_from_npy(
        gt_content, region_label_offset=LESION_PARAMS.gt_lesion_label_offset
    )
    pred_lesions = VoxelSet.get_voxel_sets_from_npy(
        pred_content,
        region_label_offset=LESION_PARAMS.pred_lesion_label_offset,
        max_label=LESION_PARAMS.pred_lesion_label_max,
    )

    if LESION_FILTER_BY_NRRD_MASKS and LESION_NRRD_ROOT:
        nrrd_path = Path(LESION_NRRD_ROOT) / case_id / LESION_PARAMS.nrrd_relative
        gt_lesions, pred_lesions = drop_filtered_lesion_pairs(
            case_id, gt_seg, gt_lesions, pred_lesions,
            nrrd_path, LESION_PARAMS.dice_threshold,
        )

    return evaluator.process(case_id, gt_lesions, pred_lesions)


# --- Skel run functions ---

# def _run_lung_tree_skel(case_id, gt_tree, pred_tree):
#     evaluator = LungTreeSkelEval(LungTreeSkelEvalParams())
#     return evaluator.process(case_id, gt_tree, pred_tree)


BENCHMARKS = [
    BenchmarkDef("pleura",         "pleura",    "seg",  _run_pleura,          enabled=True),
    BenchmarkDef("blood_vessel",   "bv",        "seg",  _run_blood_vessel,    enabled=True),
    BenchmarkDef("lesion",         "lesion",    "seg",  _run_lesion,          enabled=True),
    # BenchmarkDef("lung_tree",      "lung_tree", "seg",  _run_lung_tree,       enabled=False),
    # BenchmarkDef("lung_tree_skel", "skel",      "skel", _run_lung_tree_skel,  enabled=False),
]


def _load_vtk_volume_any_dtype(vtk_file_path: str) -> np.ndarray:
    """Load a VTK STRUCTURED_POINTS file. Respects SCALARS dtype, with a fallback to uint8/uint16
    when the payload size disagrees with the header (some VTK writers leave the SCALARS line as
    'unsigned_short' even when the data is actually 8-bit)."""
    vtk_dtype_map = {
        b'unsigned_char': np.uint8, b'char': np.int8,
        b'unsigned_short': np.uint16, b'short': np.int16,
        b'unsigned_int': np.uint32, b'int': np.int32,
        b'float': np.float32, b'double': np.float64,
    }
    with open(vtk_file_path, 'rb') as f:
        dims = None
        dtype = np.uint8
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith(b'DIMENSIONS'):
                parts = line.split()
                dims = (int(parts[3]), int(parts[2]), int(parts[1]))  # Z, Y, X
            elif line.startswith(b'SCALARS'):
                parts = line.split()
                dtype = vtk_dtype_map.get(parts[2].lower(), np.uint8)
            elif b'LOOKUP_TABLE' in line:
                break
        payload = f.read()

    expected_voxels = int(np.prod(dims))
    expected_bytes = expected_voxels * np.dtype(dtype).itemsize

    if len(payload) != expected_bytes:
        actual_itemsize = len(payload) / expected_voxels
        if actual_itemsize == 1:
            dtype = np.uint8
        elif actual_itemsize == 2:
            dtype = np.uint16
        else:
            raise ValueError(
                f"VTK payload size mismatch in {vtk_file_path}: dims={dims}, "
                f"header dtype={np.dtype(dtype).name}, payload={len(payload)} bytes "
                f"(expected {expected_bytes}); cannot infer real dtype.")

    raw = np.frombuffer(payload, dtype=dtype)
    if raw.dtype.itemsize > 1:  # VTK binary is big-endian
        raw = raw.byteswap().view(raw.dtype.newbyteorder('='))
    return raw.reshape(dims)


def _load_gt_pred_seg_safe(gt_pred_files_paths: dict, case_id: str):
    """Like load_gt_pred_seg, but loads VTK with the correct dtype (handles uint16 CT volumes)."""
    gt_path = gt_pred_files_paths[GT_KEY]
    pred_seg = _decode_rsip_npy(np.load(gt_pred_files_paths[PRED_KEY], allow_pickle=True))
    if gt_path.lower().endswith('.vtk'):
        gt_seg = _load_vtk_volume_any_dtype(gt_path)
    else:
        gt_seg, pred_seg = load_gt_pred_seg(gt_pred_files_paths, case_id)
    return gt_seg, pred_seg


def run_seg_case(case_id: str, gt_pred_files_paths: dict,
                 benchmarks: List[BenchmarkDef],
                 output_dir: str = None) -> Dict[str, dict]:
    gt_seg, pred_seg = _load_gt_pred_seg_safe(gt_pred_files_paths, case_id)
    validate_gt_pred_shapes(gt_seg, pred_seg, case_id)

    gt_content = (gt_seg % 128).astype(np.uint8)
    pred_content = (pred_seg % 128).astype(np.uint8)

    results = {}
    for bm in benchmarks:
        eval_result = bm.run_fn(case_id, gt_seg, pred_seg, gt_content, pred_content)
        results[bm.name] = {"case_id": case_id, **_result_to_prefixed_row(eval_result, bm.prefix)}
    return results


def run_skel_case(case_id: str, gt_dir: str, pred_dir: str,
                  benchmarks: List[BenchmarkDef]) -> Dict[str, dict]:
    gt_tree = VolumeTree.load_tree_from_dir(gt_dir)
    pred_tree = VolumeTree.load_tree_from_dir(pred_dir)

    results = {}
    for bm in benchmarks:
        eval_result = bm.run_fn(case_id, gt_tree, pred_tree)
        results[bm.name] = {"case_id": case_id, **_result_to_prefixed_row(eval_result, bm.prefix)}
    return results


def _print_header(gt_dir: str, pred_dir: str, case_ids: list):
    sep = '=' * 80
    print(f"\n{sep}\nRSIP Unified Benchmark\n{sep}")
    print(f"  GT dir:   {gt_dir}")
    print(f"  Pred dir: {pred_dir}")
    print(f"  Cases:    {sorted(case_ids, key=lambda x: int(x) if x.isdigit() else x)}")
    print(f"{sep}\n")


def _print_results(benchmark_rows: Dict[str, list]):
    sep = '=' * 80
    print(f"\n{sep}\nResults:\n{sep}")
    for name, rows in benchmark_rows.items():
        for row in rows:
            print(f"\n  [{name}] Case {row['case_id']}:")
            for k, v in row.items():
                if k != "case_id":
                    print(f"    {k:30s} {v}")
    print(f"\n{sep}\n")


def _save_results(benchmark_rows: Dict[str, list], output_dir: str):
    create_dir(output_dir, exist_ok=True, assert_is_empty=False)
    for name, rows in benchmark_rows.items():
        if rows:
            csv_path = os.path.join(output_dir, f"{name}_results.csv")
            write_table_to_txt_tsv_csv(rows, csv_path)
            print(f"Results saved to: {csv_path}")


def main():
    GT_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\data\GT_Shuffle"
    PRED_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\data\PRED2"
    CASES_IDS = None # None = all cases, or e.g. ['1', '2', '3']
    OUTPUT_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\data\PRED2"
    GT_SEG_FILENAME = 'correctred_annotation'

    # Skeleton directories per case:  GT = {SKEL_GT_DIR}\{case_id}\AW,  PRED = {SKEL_PRED_DIR}\{case_id}
    SKEL_GT_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\data\GT_Shuffle"
    SKEL_PRED_DIR = r"C:\git\git\Scripts_Bar\RSIP_BM\inference\output\validation_record_839\PRED_v3"
    SKEL_GT_SUBFOLDER = "AW"  # subfolder under {SKEL_GT_DIR}\{case_id}\

    active = [b for b in BENCHMARKS if b.enabled]
    active_seg = [b for b in active if b.kind == "seg"]
    active_skel = [b for b in active if b.kind == "skel"]

    print(f"Active benchmarks: {[b.name for b in active]}")

    # Resolve timestamped output dir up-front so per-case CSVs land in the same run.
    run_output_dir = None
    if OUTPUT_DIR:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_output_dir = os.path.join(OUTPUT_DIR, timestamp)

    benchmark_rows: Dict[str, list] = {b.name: [] for b in active}
    skipped = []

    # --- Segmentation benchmarks ---
    if active_seg:
        cases_ids = CASES_IDS if CASES_IDS else _get_cases_ids(GT_DIR, PRED_DIR)
        case_id_to_paths = _get_case_id_to_gt_pred_file_paths(
            GT_DIR, PRED_DIR, cases_ids, gt_seg_filename=GT_SEG_FILENAME, pred_seg_filename='seg')

        _print_header(GT_DIR, PRED_DIR, list(case_id_to_paths.keys()))

        for case_id, gt_pred_paths in tqdm(case_id_to_paths.items(), desc="Seg Cases"):
            try:
                results = run_seg_case(case_id, gt_pred_paths, active_seg, run_output_dir)
                for name, row in results.items():
                    benchmark_rows[name].append(row)
            except Exception as e:
                print(f"\n  SKIPPING seg case {case_id}: {e}")
                traceback.print_exc()
                skipped.append(case_id)

    # --- Skeleton benchmarks ---
    if active_skel:
        skel_cases = CASES_IDS if CASES_IDS else _get_cases_ids(SKEL_GT_DIR, SKEL_PRED_DIR)
        print(f"\n  Skel cases: {skel_cases}\n")
        for case_id in tqdm(skel_cases, desc="Skel Cases"):
            gt_dir = os.path.join(SKEL_GT_DIR, case_id, SKEL_GT_SUBFOLDER)
            pred_dir = os.path.join(SKEL_PRED_DIR, case_id)
            try:
                results = run_skel_case(case_id, gt_dir, pred_dir, active_skel)
                for name, row in results.items():
                    benchmark_rows[name].append(row)
            except Exception as e:
                print(f"\n  SKIPPING skel case {case_id}: {e}")
                traceback.print_exc()
                skipped.append(case_id)

    if skipped:
        print(f"\nSkipped {len(skipped)} cases: {skipped}")

    if all(len(rows) == 0 for rows in benchmark_rows.values()):
        print("No cases processed.")
        return

    _print_results(benchmark_rows)

    if run_output_dir:
        _save_results(benchmark_rows, run_output_dir)


if __name__ == "__main__":
    main()
