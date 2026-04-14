import os
import numpy as np
from tqdm import tqdm
from typing import Dict, List

from evo.pleura_detection.benchmark.pleura_det_eval import PleuraDetEval
from evo.pleura_detection.benchmark.pleura_det_eval_params import PleuraDetEvalParams
from evo.pleura_detection.benchmark.pleura_det_eval_result import PleuraDetEvalResult
from evo.utils.io import write_table_to_txt_tsv_csv, create_dir, copy_file
from evo.utils.eval_utils import (process_eval_results, get_benchmark_args, setup_benchmark,
                                  load_gt_pred_seg, validate_gt_pred_shapes)


def run_evaluation_per_case(evaluator: PleuraDetEval, pleura_det_eval_params: PleuraDetEvalParams, case_id: str, gt_pred_files_paths: Dict) -> PleuraDetEvalResult:
    gt_seg, pred_seg = load_gt_pred_seg(gt_pred_files_paths, case_id)
    validate_gt_pred_shapes(gt_seg, pred_seg, case_id)

    gt_pleura_mask = (gt_seg > 127).astype(int)
    pred_pleura_mask = (pred_seg > 127).astype(int)
    result = evaluator.process(case_id, gt_pleura_mask, pred_pleura_mask)
    return result


def run_evaluation(pleura_det_eval_params: PleuraDetEvalParams, case_id_to_gt_pred_file_paths: Dict, output_dir: str, config_file_path: str) -> List[PleuraDetEvalResult]:
    results = []
    skipped = []
    evaluator = PleuraDetEval(pleura_det_eval_params)
    for case_id, gt_pred_files_paths in tqdm(case_id_to_gt_pred_file_paths.items(), desc="Cases"):
        try:
            result = run_evaluation_per_case(evaluator, pleura_det_eval_params, case_id, gt_pred_files_paths)
            results.append(result)
        except Exception as e:
            print(f"\n  SKIPPING case {case_id}: {e}")
            skipped.append(case_id)

    if skipped:
        print(f"\n  Skipped {len(skipped)} cases: {skipped}")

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
                    gt_seg_filename='ctvol_new', pred_seg_filename='seg',
                    params_cls=PleuraDetEvalParams, run_evaluation_fn=run_evaluation)
