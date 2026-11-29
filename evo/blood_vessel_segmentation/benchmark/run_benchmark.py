import os
import numpy as np
from tqdm import tqdm
from typing import Dict, List

from evo.utils.io import write_json, write_table_to_txt_tsv_csv, create_dir, copy_file
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval import VesselSegEval
from evo.constants import GT_SEG_FILENAME, PRED_SEG_FILENAME, PLEURA_BIT, PLEURA_MASK_THRESHOLD
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_params import VesselSegEvalParams
from evo.blood_vessel_segmentation.benchmark.blood_vessel_det_eval_result import VesselSegEvalResult
from evo.utils.eval_utils import process_eval_results, get_mask_based_on_label, get_benchmark_args, setup_benchmark, load_gt_pred_seg, validate_gt_pred_shapes, load_ct_spacing_mm


def run_evaluation_per_case(evaluator: VesselSegEval, vessel_seg_eval_params: VesselSegEvalParams, case_id: str, gt_pred_files_paths: Dict, case_output_dir: str) -> VesselSegEvalResult:
    gt_seg, pred_seg = load_gt_pred_seg(gt_pred_files_paths, case_id)
    validate_gt_pred_shapes(gt_seg, pred_seg, case_id)
    spacing_mm = load_ct_spacing_mm(gt_pred_files_paths, gt_seg.shape, case_id)

    gt_content = (gt_seg % PLEURA_BIT).astype(np.uint8)
    pred_content = (pred_seg % PLEURA_BIT).astype(np.uint8)

    gt_vessel_mask = get_mask_based_on_label(gt_content, vessel_seg_eval_params.gt_vessel_label_offset)
    pred_vessel_mask = get_mask_based_on_label(pred_content, vessel_seg_eval_params.pred_vessel_label_offset)

    if vessel_seg_eval_params.filter_by_gt_pleura:
        gt_pleura_mask = (gt_seg > PLEURA_MASK_THRESHOLD)
        gt_vessel_mask = gt_vessel_mask & gt_pleura_mask
        pred_vessel_mask = pred_vessel_mask & gt_pleura_mask

    result = evaluator.process(case_id, gt_vessel_mask, pred_vessel_mask, spacing_mm)

    if result.gt_cc_pair_metrics:
        create_dir(case_output_dir, exist_ok=True, assert_is_empty=False)
        pair_csv_path = os.path.join(case_output_dir, 'gt_cc_pair_metrics.csv')
        pair_headers = ['gt_cc_label', 'gt_cc_size',
                        'pred_cc_label', 'pred_cc_size',
                        'iou', 'recall',
                        'num_overlapping_pred_ccs',
                        'num_overlapping_pred_ccs_filtered']
        write_table_to_txt_tsv_csv(result.gt_cc_pair_metrics, pair_csv_path, pair_headers)

    return result


def _save_csv_summary(results: List[VesselSegEvalResult], output_dir: str) -> str:
    csv_fields = VesselSegEvalResult.fields()
    results_dict = process_eval_results(results, csv_fields=csv_fields)
    summary_file_path = os.path.join(output_dir, 'all_cases_summary.csv')
    write_table_to_txt_tsv_csv(results_dict, summary_file_path, VesselSegEvalResult.headers())
    return summary_file_path


def _save_json_full_results(results: List[VesselSegEvalResult], output_dir: str) -> str:
    json_results = {r.case_id: r.model_dump() for r in results}
    json_file_path = os.path.join(output_dir, 'all_cases_full_results.json')
    write_json(json_results, json_file_path)
    return json_file_path


def run_evaluation(vessel_seg_eval_params: VesselSegEvalParams, case_id_to_gt_pred_file_paths: Dict, output_dir: str, config_file_path: str) -> List[VesselSegEvalResult]:
    results = []
    skipped = []
    evaluator = VesselSegEval(vessel_seg_eval_params)
    for case_id, gt_pred_files_paths in tqdm(case_id_to_gt_pred_file_paths.items(), desc="Cases"):
        try:
            case_output_dir = os.path.join(output_dir, f"case_{case_id}")
            result = run_evaluation_per_case(evaluator, vessel_seg_eval_params, case_id, gt_pred_files_paths, case_output_dir)
            results.append(result)
        except Exception as e:
            print(f"\n  SKIPPING case {case_id}: {e}")
            skipped.append(case_id)

    if skipped:
        print(f"\n  Skipped {len(skipped)} cases: {skipped}")

    create_dir(output_dir, exist_ok=True, assert_is_empty=False)
    summary_file_path = _save_csv_summary(results, output_dir)
    json_file_path = _save_json_full_results(results, output_dir)
    copy_file(config_file_path, output_dir)
    print(f"\nCSV summary saved to: {summary_file_path}")
    print(f"Full results (with CC sizes) saved to: {json_file_path}")
    return results


if __name__ == '__main__':
    CFG_ARG_NAME = 'vessel_seg_eval_cfg_file_path'
    args = get_benchmark_args(CFG_ARG_NAME)
    setup_benchmark(args, CFG_ARG_NAME,
                    benchmark_name='Blood Vessel Segmentation Benchmark Evaluation',
                    gt_seg_filename=GT_SEG_FILENAME, pred_seg_filename=PRED_SEG_FILENAME,
                    params_cls=VesselSegEvalParams, run_evaluation_fn=run_evaluation)
