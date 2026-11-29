import os
import numpy as np
from tqdm import tqdm
from typing import Dict, List

from evo.pleura_detection.benchmark.pleura_det_eval import PleuraDetEval
from evo.utils.io import write_table_to_txt_tsv_csv, create_dir, copy_file
from evo.constants import GT_SEG_FILENAME, PRED_SEG_FILENAME, PLEURA_MASK_THRESHOLD
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams
from evo.pleura_detection.benchmark.pleura_det_eval_result import PleuraDetEvalResult
from evo.utils.eval_utils import process_eval_results, get_benchmark_args, setup_benchmark,load_gt_pred_seg, validate_gt_pred_shapes, load_ct_spacing_mm


def run_evaluation_per_case(evaluator: PleuraDetEval, case_id: str, gt_pred_files_paths: Dict) -> PleuraDetEvalResult:
    gt_seg, pred_seg = load_gt_pred_seg(gt_pred_files_paths, case_id)
    validate_gt_pred_shapes(gt_seg, pred_seg, case_id)
    spacing_mm = load_ct_spacing_mm(gt_pred_files_paths, gt_seg.shape, case_id)

    gt_pleura_mask = (gt_seg > PLEURA_MASK_THRESHOLD).astype(int)
    pred_pleura_mask = (pred_seg > PLEURA_MASK_THRESHOLD).astype(int)
    result = evaluator.process(case_id, gt_pleura_mask, pred_pleura_mask, spacing_mm)
    return result


def run_evaluation(pleura_det_eval_params: PleuraDetEvalParams, case_id_to_gt_pred_file_paths: Dict, output_dir: str, config_file_path: str) -> List[PleuraDetEvalResult]:
    results = []
    skipped = []
    evaluator = PleuraDetEval(pleura_det_eval_params)
    for case_id, gt_pred_files_paths in tqdm(case_id_to_gt_pred_file_paths.items(), desc="Cases"):
        try:
            result = run_evaluation_per_case(evaluator, case_id, gt_pred_files_paths)
            results.append(result)
        except Exception as e:
            skipped.append((case_id, str(e)))

    if skipped:
        print(f"\n  Skipped {len(skipped)} cases:")
        for case_id, reason in skipped:
            print(f"    - {case_id}: {reason}")

    create_dir(output_dir, exist_ok=True, assert_is_empty=False)
    results_dict = process_eval_results(results)
    summary_file_path = os.path.join(output_dir, 'all_cases_summary.csv')
    write_table_to_txt_tsv_csv(results_dict, summary_file_path, PleuraDetEvalResult.headers())
    copy_file(config_file_path, output_dir)
    print(f"\nSummary results saved to: {summary_file_path}")
    return results


if __name__ == '__main__':
    CFG_ARG_NAME = 'pleura_det_eval_cfg_file_path'
    args = get_benchmark_args(CFG_ARG_NAME)
    setup_benchmark(args, CFG_ARG_NAME,
                    benchmark_name='Pleura Detection Benchmark Evaluation',
                    gt_seg_filename=GT_SEG_FILENAME, pred_seg_filename=PRED_SEG_FILENAME,
                    params_cls=PleuraDetEvalParams, run_evaluation_fn=run_evaluation)
