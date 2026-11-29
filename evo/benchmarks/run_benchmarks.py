import os
import json
import inspect
import argparse
import traceback
import numpy as np
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from evo.data_types import ExtraColumns
from evo.common.voxel_set import VoxelSet
from evo.common.base_eval_result import BaseEvalResult
from evo.utils.io import create_dir, write_table_to_txt_tsv_csv
from evo.pleura_detection.benchmark.pleura_det_eval import PleuraDetEval
from evo.lesion_detection.benchmark.lesion_det_eval import LesionDetEval
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams
from evo.pleura_detection.benchmark.pleura_det_eval_result import PleuraDetEvalResult
from evo.lesion_detection.benchmark.lesion_det_eval_params import LesionDetEvalParams
from evo.lesion_detection.benchmark.lesion_det_eval_result import LesionDetEvalResult
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval import VesselSegEval
from evo.lesion_detection.benchmark.lesion_mask_filter import drop_filtered_lesion_pairs
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_params import VesselSegEvalParams
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_result import VesselSegEvalResult
from evo.constants import CASE_ID_KEY, GT_SEG_FILENAME, PRED_SEG_FILENAME, PLEURA_BIT, PLEURA_MASK_THRESHOLD
from evo.utils.eval_utils import (validate_gt_pred_shapes, get_mask_based_on_label, _get_cases_ids,
                                  _get_case_id_to_gt_pred_file_paths, load_gt_pred_seg, load_ct_spacing_mm)

DEFAULT_RUN_CFG = Path(__file__).with_name("run_benchmarks_cfg.json")
_DESCRIPTION = "Config-driven runner for the RSIP unified benchmarks (see run_benchmarks_cfg.json)."
_SEPARATOR = "=" * 80


@dataclass
class RunParams:
    data_dir: str
    pred_dir: str
    output_dir: Optional[str] = None
    gt_dir: Optional[str] = None
    cases_ids: Optional[list] = None
    gt_seg_filename: str = GT_SEG_FILENAME
    gt_subfolder: str = "correctedGT"
    pred_seg_filename: str = PRED_SEG_FILENAME
    enabled_benchmarks: list = field(default_factory=lambda: [b.name for b in BENCHMARKS])
    include_maybe: bool = False
    include_not_a_nodule: bool = False

    def __post_init__(self):
        self.gt_dir = self.gt_dir or self.data_dir

    @classmethod
    def load(cls, path: Path) -> "RunParams":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


@dataclass
class BenchmarkDef:
    name: str
    prefix: str
    params_cls: type
    cfg_filename: str  # eval config stored next to the params_cls module
    run_fn: Callable[..., tuple[BaseEvalResult, ExtraColumns]]

    def load_params(self) -> Any:
        cfg_path = Path(inspect.getfile(self.params_cls)).with_name(self.cfg_filename)
        with open(cfg_path, "r", encoding="utf-8") as f:
            return self.params_cls(**json.load(f))


def _run_pleura(run_params: RunParams, pleura_params: PleuraDetEvalParams, case_id: str, gt_seg: np.ndarray,
                pred_seg: np.ndarray, gt_content: np.ndarray, pred_content: np.ndarray,
                spacing_mm: Optional[tuple[float, ...]]) -> tuple[PleuraDetEvalResult, ExtraColumns]:
    gt_pleura = (gt_seg > PLEURA_MASK_THRESHOLD).astype(int)
    pred_pleura = (pred_seg > PLEURA_MASK_THRESHOLD).astype(int)
    return PleuraDetEval(pleura_params).process(case_id, gt_pleura, pred_pleura, spacing_mm), {}


def _run_blood_vessel(run_params: RunParams, vessel_params: VesselSegEvalParams, case_id: str, gt_seg: np.ndarray,
                      pred_seg: np.ndarray, gt_content: np.ndarray, pred_content: np.ndarray,
                      spacing_mm: Optional[tuple[float, ...]]) -> tuple[VesselSegEvalResult, ExtraColumns]:
    gt_bv = get_mask_based_on_label(gt_content, vessel_params.gt_vessel_label_offset)
    pred_bv = get_mask_based_on_label(pred_content, vessel_params.pred_vessel_label_offset)
    if vessel_params.filter_by_gt_pleura:
        gt_pleura = gt_seg > PLEURA_MASK_THRESHOLD
        gt_bv, pred_bv = gt_bv & gt_pleura, pred_bv & gt_pleura
    return VesselSegEval(vessel_params).process(case_id, gt_bv, pred_bv, spacing_mm), {}


def _run_lesion(run_params: RunParams, lesion_params: LesionDetEvalParams, case_id: str, gt_seg: np.ndarray,
                pred_seg: np.ndarray, gt_content: np.ndarray, pred_content: np.ndarray,
                spacing_mm: Optional[tuple[float, ...]]) -> tuple[LesionDetEvalResult, ExtraColumns]:
    gt_lesions = VoxelSet.get_voxel_sets_from_npy(gt_content, region_label_offset=lesion_params.gt_lesion_label_offset)
    pred_lesions = VoxelSet.get_voxel_sets_from_npy(pred_content,
                                                    region_label_offset=lesion_params.pred_lesion_label_offset,
                                                    max_label=lesion_params.pred_lesion_label_max)
    num_gt, num_pred = len(gt_lesions), len(pred_lesions)
    if not run_params.include_maybe or not run_params.include_not_a_nodule:
        nrrd_path = Path(run_params.gt_dir) / case_id / lesion_params.nrrd_relative
        gt_lesions, pred_lesions = drop_filtered_lesion_pairs(
            case_id, gt_seg, gt_lesions, pred_lesions, nrrd_path, lesion_params.dice_threshold,
            drop_maybe=not run_params.include_maybe, drop_not_a_nodule=not run_params.include_not_a_nodule,
        )
    filtered = {"gt_filtered": num_gt - len(gt_lesions), "pred_filtered": num_pred - len(pred_lesions)}
    return LesionDetEval(lesion_params).process(case_id, gt_lesions, pred_lesions), filtered


BENCHMARKS = [
    BenchmarkDef("pleura", "pleura", PleuraDetEvalParams, "pleura_det_eval_cfg.json", _run_pleura),
    BenchmarkDef("blood_vessel", "bv", VesselSegEvalParams, "blood_vessel_det_eval_cfg.json", _run_blood_vessel),
    BenchmarkDef("lesion", "lesion", LesionDetEvalParams, "lesion_det_eval_cfg.json", _run_lesion),
]


def _result_to_prefixed_row(result: BaseEvalResult, prefix: str) -> dict:
    dump = result.model_dump()
    return {f"{prefix}_{k}": dump[k] for k in result.fields() if k != CASE_ID_KEY}


def run_seg_case(run_params: RunParams, case_id: str, paths: dict, active: list[tuple[BenchmarkDef, Any]]) -> dict:
    gt_seg, pred_seg = load_gt_pred_seg(paths, case_id)
    validate_gt_pred_shapes(gt_seg, pred_seg, case_id)
    spacing_mm = load_ct_spacing_mm(paths, gt_seg.shape, case_id)
    gt_content = (gt_seg % PLEURA_BIT).astype(np.uint8)
    pred_content = (pred_seg % PLEURA_BIT).astype(np.uint8)
    rows = {}
    for bm, eval_params in active:
        result, extra = bm.run_fn(run_params, eval_params, case_id, gt_seg, pred_seg, gt_content, pred_content,
                                  spacing_mm)
        rows[bm.name] = {CASE_ID_KEY: case_id, **_result_to_prefixed_row(result, bm.prefix),
                         **{f"{bm.prefix}_{k}": v for k, v in extra.items()}}
    return rows


def _print_header(gt_dir: str, pred_dir: str, case_ids: list):
    ordered = sorted(case_ids, key=lambda x: int(x) if x.isdigit() else x)
    print(f"\n{_SEPARATOR}\nRSIP Unified Benchmark\n{_SEPARATOR}")
    print(f"  GT dir:   {gt_dir}\n  Pred dir: {pred_dir}\n  Cases:    {ordered}\n{_SEPARATOR}\n")


def _print_results(benchmark_rows: dict):
    print(f"\n{_SEPARATOR}\nResults:\n{_SEPARATOR}")
    for name, rows in benchmark_rows.items():
        for row in rows:
            print(f"\n  [{name}] Case {row[CASE_ID_KEY]}:")
            for k, v in row.items():
                if k != CASE_ID_KEY:
                    print(f"    {k:30s} {v}")
    print(f"\n{_SEPARATOR}\n")


def _save_results(benchmark_rows: dict, output_dir: str):
    create_dir(output_dir, exist_ok=True, assert_is_empty=False)
    for name, rows in benchmark_rows.items():
        if rows:
            csv_path = os.path.join(output_dir, f"{name}_results.csv")
            write_table_to_txt_tsv_csv(rows, csv_path)
            print(f"Results saved to: {csv_path}")


def _process(desc: str, cases: Iterable[str], get_result: Callable[[str], dict], rows: dict, skipped: list):
    for case_id in tqdm(cases, desc=desc):
        try:
            for name, row in get_result(case_id).items():
                rows[name].append(row)
        except Exception as e:  # noqa: BLE001
            print(f"\n  SKIPPING {desc} {case_id}: {e}")
            traceback.print_exc()
            skipped.append(case_id)


def run(run_params: RunParams):
    active = [(b, b.load_params()) for b in BENCHMARKS if b.name in run_params.enabled_benchmarks]
    print(f"Active benchmarks: {[b.name for b, _ in active]}")

    run_output_dir = (os.path.join(run_params.output_dir, datetime.now().strftime("%Y%m%d_%H%M%S"))
                      if run_params.output_dir else None)
    rows = {b.name: [] for b, _ in active}
    skipped = []

    if active:
        cases = run_params.cases_ids or _get_cases_ids(run_params.gt_dir, run_params.pred_dir)
        paths = _get_case_id_to_gt_pred_file_paths(
            run_params.gt_dir, run_params.pred_dir, cases,
            gt_seg_filename=run_params.gt_seg_filename, pred_seg_filename=run_params.pred_seg_filename,
            gt_subdir=run_params.gt_subfolder,
        )
        _print_header(run_params.gt_dir, run_params.pred_dir, list(paths.keys()))
        _process("Seg Cases", paths.keys(),
                 lambda cid: run_seg_case(run_params, cid, paths[cid], active), rows, skipped)

    if skipped:
        print(f"\nSkipped {len(skipped)} cases: {skipped}")
    if all(not r for r in rows.values()):
        print("No cases processed.")
    else:
        _print_results(rows)
        if run_output_dir:
            _save_results(rows, run_output_dir)


def main():
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument("--config", type=Path, default=DEFAULT_RUN_CFG,
                        help="Path to the run config JSON.")
    args = parser.parse_args()
    run(RunParams.load(args.config))


if __name__ == "__main__":
    main()
