import os
import numpy as np
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List
from tqdm import tqdm

from evo.utils.io import create_dir, write_table_to_txt_tsv_csv
from evo.utils.eval_utils import (validate_gt_pred_shapes, get_mask_based_on_label,
                                  _get_cases_ids, _get_case_id_to_gt_pred_file_paths, load_gt_pred_seg)
from evo.common.voxel_set import VoxelSet
from evo.common.base_eval_result import BaseEvalResult

from evo.pleura_detection.benchmark.pleura_det_eval import PleuraDetEval
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams

from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval import VesselSegEval
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_params import VesselSegEvalParams

from evo.lesion_detection.benchmark.lesion_det_eval import LesionDetEval
from evo.lesion_detection.benchmark.lesion_det_eval_params import LesionDetEvalParams

from evo.lung_tree.benchmark.lung_tree_seg_eval import LungTreeSegEval
from evo.lung_tree.benchmark.lung_tree_seg_eval_params import LungTreeSegEvalParams

from evo.lung_tree.benchmark.lung_tree_skel_eval import LungTreeSkelEval
from evo.lung_tree.benchmark.lung_tree_skel_eval_params import LungTreeSkelEvalParams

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


def _run_pleura(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = PleuraDetEval(PleuraDetEvalParams())
    return evaluator.process(case_id, (gt_seg > 127).astype(int), (pred_seg > 127).astype(int))


def _run_blood_vessel(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = VesselSegEval(VesselSegEvalParams(1, 1))
    return evaluator.process(case_id, get_mask_based_on_label(gt_content, 1),
                             get_mask_based_on_label(pred_content, 1))


def _run_lung_tree(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = LungTreeSegEval(LungTreeSegEvalParams(1, 1))
    return evaluator.process(case_id, get_mask_based_on_label(gt_content, 1),
                             get_mask_based_on_label(pred_content, 1))


def _run_lesion(case_id, gt_seg, pred_seg, gt_content, pred_content):
    evaluator = LesionDetEval(LesionDetEvalParams(3, 3, 0.5, 127))
    gt_lesions = VoxelSet.get_voxel_sets_from_npy(gt_content, region_label_offset=3)
    pred_lesions = VoxelSet.get_voxel_sets_from_npy(pred_content, region_label_offset=3, max_label=127)
    return evaluator.process(case_id, gt_lesions, pred_lesions)


# --- Skel run functions ---

def _run_lung_tree_skel(case_id, gt_tree, pred_tree):
    evaluator = LungTreeSkelEval(LungTreeSkelEvalParams())
    return evaluator.process(case_id, gt_tree, pred_tree)


BENCHMARKS = [
    BenchmarkDef("pleura",         "pleura",    "seg",  _run_pleura,          enabled=True),
    BenchmarkDef("blood_vessel",   "bv",        "seg",  _run_blood_vessel,    enabled=True),
    BenchmarkDef("lesion",         "lesion",    "seg",  _run_lesion,          enabled=True),
    BenchmarkDef("lung_tree",      "lung_tree", "seg",  _run_lung_tree,       enabled=False),
    BenchmarkDef("lung_tree_skel", "skel",      "skel", _run_lung_tree_skel,  enabled=False),
]


def run_seg_case(case_id: str, gt_pred_files_paths: dict,
                 benchmarks: List[BenchmarkDef]) -> Dict[str, dict]:
    gt_seg, pred_seg = load_gt_pred_seg(gt_pred_files_paths, case_id)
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
    GT_DIR = r"\\10.246.45.42\RnD_Data\RnD_Confirmed_to_use_sources\RSIP\Development\Tunning_Ready"
    PRED_DIR = r"\\10.246.45.42\RnD_Data\RnD_Confirmed_to_use_sources\RSIP\Development\Tunning_Ready\PRED_APRIL"
    CASES_IDS = ['1']  # None = all cases, or e.g. ['1', '2', '3']
    OUTPUT_DIR = r"\\10.246.45.42\RnD_Data\RnD_Confirmed_to_use_sources\RSIP\Development\Tunning_Ready\benchmark_results\ALL_BM"

    # Skeleton directories per case:  GT = {SKEL_GT_DIR}\{case_id}\AW,  PRED = {SKEL_PRED_DIR}\{case_id}
    SKEL_GT_DIR = r"\\10.246.45.42\RnD_Data\RnD_Confirmed_to_use_sources\RSIP\Development\Tunning_Ready"
    SKEL_PRED_DIR = r"\\10.246.45.42\RnD_Data\RnD_Confirmed_to_use_sources\RSIP\Development\Tunning_Ready\PRED_APRIL"
    SKEL_GT_SUBFOLDER = "AW"  # subfolder under {SKEL_GT_DIR}\{case_id}\

    active = [b for b in BENCHMARKS if b.enabled]
    active_seg = [b for b in active if b.kind == "seg"]
    active_skel = [b for b in active if b.kind == "skel"]

    print(f"Active benchmarks: {[b.name for b in active]}")

    benchmark_rows: Dict[str, list] = {b.name: [] for b in active}
    skipped = []

    # --- Segmentation benchmarks ---
    if active_seg:
        cases_ids = CASES_IDS if CASES_IDS else _get_cases_ids(GT_DIR, PRED_DIR)
        case_id_to_paths = _get_case_id_to_gt_pred_file_paths(
            GT_DIR, PRED_DIR, cases_ids, gt_seg_filename='ctvol_new', pred_seg_filename='seg')

        _print_header(GT_DIR, PRED_DIR, list(case_id_to_paths.keys()))

        for case_id, gt_pred_paths in tqdm(case_id_to_paths.items(), desc="Seg Cases"):
            try:
                results = run_seg_case(case_id, gt_pred_paths, active_seg)
                for name, row in results.items():
                    benchmark_rows[name].append(row)
            except Exception as e:
                print(f"\n  SKIPPING seg case {case_id}: {e}")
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
                skipped.append(case_id)

    if skipped:
        print(f"\nSkipped {len(skipped)} cases: {skipped}")

    if all(len(rows) == 0 for rows in benchmark_rows.values()):
        print("No cases processed.")
        return

    _print_results(benchmark_rows)

    if OUTPUT_DIR:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_output_dir = os.path.join(OUTPUT_DIR, timestamp)
        _save_results(benchmark_rows, run_output_dir)


if __name__ == "__main__":
    main()
