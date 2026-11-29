import os
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Dict, List

from evo.common.voxel_set import VoxelSet
from evo.constants import GT_SEG_FILENAME, PRED_SEG_FILENAME, PLEURA_BIT
from evo.lesion_detection.benchmark.lesion_det_eval import LesionDetEval
from evo.utils.io import write_table_to_txt_tsv_csv, create_dir, copy_file
from evo.lesion_detection.benchmark.lesion_det_eval import LesionPairMetrics
from evo.lesion_detection.benchmark.lesion_det_eval_params import LesionDetEvalParams
from evo.lesion_detection.benchmark.lesion_det_eval_result import LesionDetEvalResult
from evo.lesion_detection.benchmark.lesion_mask_filter import drop_filtered_lesion_pairs
from evo.utils.eval_utils import process_eval_results, get_benchmark_args, setup_benchmark, load_gt_pred_seg, CASE_DIR_KEY


def run_evaluation_per_case(evaluator: LesionDetEval, lesion_det_eval_params: LesionDetEvalParams, case_id: str, gt_pred_files_paths: Dict, case_output_dir: str, config_file_path: str) -> LesionDetEvalResult:
    create_dir(case_output_dir, exist_ok=True, assert_is_empty=False)
    
    gt_lesions_seg, pred_lesions_seg = load_gt_pred_seg(gt_pred_files_paths, case_id)
    gt_content = (gt_lesions_seg % PLEURA_BIT).astype(np.uint8)
    pred_content = (pred_lesions_seg % PLEURA_BIT).astype(np.uint8)
    
    gt_lesions = VoxelSet.get_voxel_sets_from_npy(gt_content, region_label_offset=lesion_det_eval_params.gt_lesion_label_offset)
    pred_lesions = VoxelSet.get_voxel_sets_from_npy(pred_content, region_label_offset=lesion_det_eval_params.pred_lesion_label_offset,
                                                    max_label=lesion_det_eval_params.pred_lesion_label_max)

    if lesion_det_eval_params.filter_by_nrrd_masks:
        nrrd_path = Path(gt_pred_files_paths[CASE_DIR_KEY]) / lesion_det_eval_params.nrrd_relative
        gt_lesions, pred_lesions = drop_filtered_lesion_pairs(
            case_id, gt_lesions_seg, gt_lesions, pred_lesions,
            nrrd_path, lesion_det_eval_params.dice_threshold,
            drop_maybe=lesion_det_eval_params.drop_maybe,
            drop_not_a_nodule=lesion_det_eval_params.drop_not_a_nodule,
        )

    result = evaluator.process(case_id, gt_lesions, pred_lesions)
    
    voxel_results = process_eval_results(result.lesion_pair_metrics)
    results_dict = [{k: v for k, v in r.items()} for r in voxel_results]
    case_file_path = os.path.join(case_output_dir, 'detailed_lesion_pair_metrics.csv')
    write_table_to_txt_tsv_csv(results_dict, case_file_path, LesionPairMetrics.pretty_names)
    
    copy_file(config_file_path, case_output_dir)
    
    return result


def run_evaluation(lesion_det_eval_params: LesionDetEvalParams, case_id_to_gt_pred_file_paths: Dict, output_dir: str, config_file_path: str) -> List[LesionDetEvalResult]:
    results = []
    evaluator = LesionDetEval(lesion_det_eval_params)
    for case_id, gt_pred_files_paths in tqdm(case_id_to_gt_pred_file_paths.items(), desc="Cases"):
        case_output_dir = os.path.join(output_dir, f"case_{case_id}")

        result = run_evaluation_per_case(evaluator, lesion_det_eval_params, case_id, gt_pred_files_paths, case_output_dir, config_file_path)
        results.append(result)
            
    summary_dir = os.path.join(output_dir, "summary")
    create_dir(summary_dir, exist_ok=True, assert_is_empty=False)
    
    results_dict = process_eval_results(results)
    results_dict = [{k: v for k, v in r.items() if k != 'lesion_pair_metrics'} for r in results_dict]
    
    summary_file_path = os.path.join(summary_dir, 'all_cases_summary.csv')
    write_table_to_txt_tsv_csv(results_dict, summary_file_path, LesionDetEvalResult.pretty_names)

    # Every GT-vs-predicted lesion pair across all cases in one file, prefixed with case_id.
    all_pair_rows = [{'case_id': result.case_id, **pair.model_dump()}
                     for result in results for pair in (result.lesion_pair_metrics or [])]
    if all_pair_rows:
        pair_headers = {'case_id': 'case_id', **LesionPairMetrics.pretty_names}
        all_pairs_file_path = os.path.join(summary_dir, 'all_cases_lesion_pair_metrics.csv')
        write_table_to_txt_tsv_csv(all_pair_rows, all_pairs_file_path, pair_headers)

    copy_file(config_file_path, summary_dir)
        
    return results


if __name__ == '__main__':
    CFG_ARG_NAME = 'lesion_det_eval_cfg_file_path'
    args = get_benchmark_args(CFG_ARG_NAME)
    setup_benchmark(args, CFG_ARG_NAME,
                    benchmark_name='Lesion Detection Benchmark Evaluation',
                    gt_seg_filename=GT_SEG_FILENAME, pred_seg_filename=PRED_SEG_FILENAME,
                    params_cls=LesionDetEvalParams, run_evaluation_fn=run_evaluation)
