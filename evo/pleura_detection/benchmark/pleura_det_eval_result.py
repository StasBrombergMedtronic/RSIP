from typing import ClassVar, Union

from evo.constants import N_A
from evo.common.base_eval_result import BaseEvalResult


class PleuraDetEvalResult(BaseEvalResult):
    """Evaluation result for pleura detection at case level."""

    pretty_names: ClassVar[dict[str, str]] = {"case_id": "case_id",
                                              "overall_coverage": "overall_coverage[%]",
                                              "recall": "recall",
                                              "precision": "precision",
                                              "dice": "dice",
                                              "fp_max_dist": "fp_max_dist[voxels]",
                                              "fp_mean_dist": "fp_mean_dist[voxels]",
                                              "fp_std_dist": "fp_std_dist[voxels]",
                                              "fn_max_dist": "fn_max_dist[voxels]",
                                              "fn_mean_dist": "fn_mean_dist[voxels]",
                                              "fn_std_dist": "fn_std_dist[voxels]",
                                              "fp_max_dist_no_mediastinum": "fp_max_dist_no_mediastinum[voxels]",
                                              "fp_mean_dist_no_mediastinum": "fp_mean_dist_no_mediastinum[voxels]",
                                              "fp_std_dist_no_mediastinum": "fp_std_dist_no_mediastinum[voxels]",
                                              "fn_max_dist_no_mediastinum": "fn_max_dist_no_mediastinum[voxels]",
                                              "fn_mean_dist_no_mediastinum": "fn_mean_dist_no_mediastinum[voxels]",
                                              "fn_std_dist_no_mediastinum": "fn_std_dist_no_mediastinum[voxels]",
                                              "fp_max_dist_zone_filled": "fp_max_dist_zone_filled[voxels]",
                                              "fp_mean_dist_zone_filled": "fp_mean_dist_zone_filled[voxels]",
                                              "fp_std_dist_zone_filled": "fp_std_dist_zone_filled[voxels]",
                                              "fn_max_dist_zone_filled": "fn_max_dist_zone_filled[voxels]",
                                              "fn_mean_dist_zone_filled": "fn_mean_dist_zone_filled[voxels]",
                                              "fn_std_dist_zone_filled": "fn_std_dist_zone_filled[voxels]",
                                              "fp_max_dist_zone_zeroed": "fp_max_dist_zone_zeroed[voxels]",
                                              "fp_mean_dist_zone_zeroed": "fp_mean_dist_zone_zeroed[voxels]",
                                              "fp_std_dist_zone_zeroed": "fp_std_dist_zone_zeroed[voxels]",
                                              "fn_max_dist_zone_zeroed": "fn_max_dist_zone_zeroed[voxels]",
                                              "fn_mean_dist_zone_zeroed": "fn_mean_dist_zone_zeroed[voxels]",
                                              "fn_std_dist_zone_zeroed": "fn_std_dist_zone_zeroed[voxels]"}

    case_id: str
    overall_coverage: Union[float, str] = N_A
    recall: Union[float, str] = N_A
    precision: Union[float, str] = N_A
    dice: Union[float, str] = N_A
    fp_max_dist: Union[float, str] = N_A
    fp_mean_dist: Union[float, str] = N_A
    fp_std_dist: Union[float, str] = N_A
    fn_max_dist: Union[float, str] = N_A
    fn_mean_dist: Union[float, str] = N_A
    fn_std_dist: Union[float, str] = N_A
    fp_max_dist_no_mediastinum: Union[float, str] = N_A
    fp_mean_dist_no_mediastinum: Union[float, str] = N_A
    fp_std_dist_no_mediastinum: Union[float, str] = N_A
    fn_max_dist_no_mediastinum: Union[float, str] = N_A
    fn_mean_dist_no_mediastinum: Union[float, str] = N_A
    fn_std_dist_no_mediastinum: Union[float, str] = N_A
    fp_max_dist_zone_filled: Union[float, str] = N_A
    fp_mean_dist_zone_filled: Union[float, str] = N_A
    fp_std_dist_zone_filled: Union[float, str] = N_A
    fn_max_dist_zone_filled: Union[float, str] = N_A
    fn_mean_dist_zone_filled: Union[float, str] = N_A
    fn_std_dist_zone_filled: Union[float, str] = N_A
    fp_max_dist_zone_zeroed: Union[float, str] = N_A
    fp_mean_dist_zone_zeroed: Union[float, str] = N_A
    fp_std_dist_zone_zeroed: Union[float, str] = N_A
    fn_max_dist_zone_zeroed: Union[float, str] = N_A
    fn_mean_dist_zone_zeroed: Union[float, str] = N_A
    fn_std_dist_zone_zeroed: Union[float, str] = N_A
