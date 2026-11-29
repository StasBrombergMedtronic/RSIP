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
                                              "fp_95_dist": "fp_95_dist[voxels]",
                                              "fp_99_dist": "fp_99_dist[voxels]",
                                              "fp_std_dist": "fp_std_dist[voxels]",
                                              "fn_max_dist": "fn_max_dist[voxels]",
                                              "fn_mean_dist": "fn_mean_dist[voxels]",
                                              "fn_95_dist": "fn_95_dist[voxels]",
                                              "fn_99_dist": "fn_99_dist[voxels]",
                                              "fn_std_dist": "fn_std_dist[voxels]",
                                              "fp_max_dist_no_mediastinum": "fp_max_dist_no_mediastinum[voxels]",
                                              "fp_mean_dist_no_mediastinum": "fp_mean_dist_no_mediastinum[voxels]",
                                              "fp_95_dist_no_mediastinum": "fp_95_dist_no_mediastinum[voxels]",
                                              "fp_99_dist_no_mediastinum": "fp_99_dist_no_mediastinum[voxels]",
                                              "fp_std_dist_no_mediastinum": "fp_std_dist_no_mediastinum[voxels]",
                                              "fn_max_dist_no_mediastinum": "fn_max_dist_no_mediastinum[voxels]",
                                              "fn_mean_dist_no_mediastinum": "fn_mean_dist_no_mediastinum[voxels]",
                                              "fn_95_dist_no_mediastinum": "fn_95_dist_no_mediastinum[voxels]",
                                              "fn_99_dist_no_mediastinum": "fn_99_dist_no_mediastinum[voxels]",
                                              "fn_std_dist_no_mediastinum": "fn_std_dist_no_mediastinum[voxels]",
                                              "fp_max_dist_zone_filled": "fp_max_dist_zone_filled[voxels]",
                                              "fp_mean_dist_zone_filled": "fp_mean_dist_zone_filled[voxels]",
                                              "fp_95_dist_zone_filled": "fp_95_dist_zone_filled[voxels]",
                                              "fp_99_dist_zone_filled": "fp_99_dist_zone_filled[voxels]",
                                              "fp_std_dist_zone_filled": "fp_std_dist_zone_filled[voxels]",
                                              "fn_max_dist_zone_filled": "fn_max_dist_zone_filled[voxels]",
                                              "fn_mean_dist_zone_filled": "fn_mean_dist_zone_filled[voxels]",
                                              "fn_95_dist_zone_filled": "fn_95_dist_zone_filled[voxels]",
                                              "fn_99_dist_zone_filled": "fn_99_dist_zone_filled[voxels]",
                                              "fn_std_dist_zone_filled": "fn_std_dist_zone_filled[voxels]",
                                              "fp_max_dist_zone_zeroed": "fp_max_dist_zone_zeroed[voxels]",
                                              "fp_mean_dist_zone_zeroed": "fp_mean_dist_zone_zeroed[voxels]",
                                              "fp_95_dist_zone_zeroed": "fp_95_dist_zone_zeroed[voxels]",
                                              "fp_99_dist_zone_zeroed": "fp_99_dist_zone_zeroed[voxels]",
                                              "fp_std_dist_zone_zeroed": "fp_std_dist_zone_zeroed[voxels]",
                                              "fn_max_dist_zone_zeroed": "fn_max_dist_zone_zeroed[voxels]",
                                              "fn_mean_dist_zone_zeroed": "fn_mean_dist_zone_zeroed[voxels]",
                                              "fn_95_dist_zone_zeroed": "fn_95_dist_zone_zeroed[voxels]",
                                              "fn_99_dist_zone_zeroed": "fn_99_dist_zone_zeroed[voxels]",
                                              "fn_std_dist_zone_zeroed": "fn_std_dist_zone_zeroed[voxels]",
                                              "fp_max_dist_mm": "fp_max_dist[mm]",
                                              "fp_mean_dist_mm": "fp_mean_dist[mm]",
                                              "fp_95_dist_mm": "fp_95_dist[mm]",
                                              "fp_99_dist_mm": "fp_99_dist[mm]",
                                              "fp_std_dist_mm": "fp_std_dist[mm]",
                                              "fn_max_dist_mm": "fn_max_dist[mm]",
                                              "fn_mean_dist_mm": "fn_mean_dist[mm]",
                                              "fn_95_dist_mm": "fn_95_dist[mm]",
                                              "fn_99_dist_mm": "fn_99_dist[mm]",
                                              "fn_std_dist_mm": "fn_std_dist[mm]",
                                              "fp_max_dist_no_mediastinum_mm": "fp_max_dist_no_mediastinum[mm]",
                                              "fp_mean_dist_no_mediastinum_mm": "fp_mean_dist_no_mediastinum[mm]",
                                              "fp_95_dist_no_mediastinum_mm": "fp_95_dist_no_mediastinum[mm]",
                                              "fp_99_dist_no_mediastinum_mm": "fp_99_dist_no_mediastinum[mm]",
                                              "fp_std_dist_no_mediastinum_mm": "fp_std_dist_no_mediastinum[mm]",
                                              "fn_max_dist_no_mediastinum_mm": "fn_max_dist_no_mediastinum[mm]",
                                              "fn_mean_dist_no_mediastinum_mm": "fn_mean_dist_no_mediastinum[mm]",
                                              "fn_95_dist_no_mediastinum_mm": "fn_95_dist_no_mediastinum[mm]",
                                              "fn_99_dist_no_mediastinum_mm": "fn_99_dist_no_mediastinum[mm]",
                                              "fn_std_dist_no_mediastinum_mm": "fn_std_dist_no_mediastinum[mm]",
                                              "fp_max_dist_zone_filled_mm": "fp_max_dist_zone_filled[mm]",
                                              "fp_mean_dist_zone_filled_mm": "fp_mean_dist_zone_filled[mm]",
                                              "fp_95_dist_zone_filled_mm": "fp_95_dist_zone_filled[mm]",
                                              "fp_99_dist_zone_filled_mm": "fp_99_dist_zone_filled[mm]",
                                              "fp_std_dist_zone_filled_mm": "fp_std_dist_zone_filled[mm]",
                                              "fn_max_dist_zone_filled_mm": "fn_max_dist_zone_filled[mm]",
                                              "fn_mean_dist_zone_filled_mm": "fn_mean_dist_zone_filled[mm]",
                                              "fn_95_dist_zone_filled_mm": "fn_95_dist_zone_filled[mm]",
                                              "fn_99_dist_zone_filled_mm": "fn_99_dist_zone_filled[mm]",
                                              "fn_std_dist_zone_filled_mm": "fn_std_dist_zone_filled[mm]",
                                              "fp_max_dist_zone_zeroed_mm": "fp_max_dist_zone_zeroed[mm]",
                                              "fp_mean_dist_zone_zeroed_mm": "fp_mean_dist_zone_zeroed[mm]",
                                              "fp_95_dist_zone_zeroed_mm": "fp_95_dist_zone_zeroed[mm]",
                                              "fp_99_dist_zone_zeroed_mm": "fp_99_dist_zone_zeroed[mm]",
                                              "fp_std_dist_zone_zeroed_mm": "fp_std_dist_zone_zeroed[mm]",
                                              "fn_max_dist_zone_zeroed_mm": "fn_max_dist_zone_zeroed[mm]",
                                              "fn_mean_dist_zone_zeroed_mm": "fn_mean_dist_zone_zeroed[mm]",
                                              "fn_95_dist_zone_zeroed_mm": "fn_95_dist_zone_zeroed[mm]",
                                              "fn_99_dist_zone_zeroed_mm": "fn_99_dist_zone_zeroed[mm]",
                                              "fn_std_dist_zone_zeroed_mm": "fn_std_dist_zone_zeroed[mm]"}

    case_id: str
    overall_coverage: Union[float, str] = N_A
    recall: Union[float, str] = N_A
    precision: Union[float, str] = N_A
    dice: Union[float, str] = N_A
    fp_max_dist: Union[float, str] = N_A
    fp_mean_dist: Union[float, str] = N_A
    fp_95_dist: Union[float, str] = N_A
    fp_99_dist: Union[float, str] = N_A
    fp_std_dist: Union[float, str] = N_A
    fn_max_dist: Union[float, str] = N_A
    fn_mean_dist: Union[float, str] = N_A
    fn_95_dist: Union[float, str] = N_A
    fn_99_dist: Union[float, str] = N_A
    fn_std_dist: Union[float, str] = N_A
    fp_max_dist_no_mediastinum: Union[float, str] = N_A
    fp_mean_dist_no_mediastinum: Union[float, str] = N_A
    fp_95_dist_no_mediastinum: Union[float, str] = N_A
    fp_99_dist_no_mediastinum: Union[float, str] = N_A
    fp_std_dist_no_mediastinum: Union[float, str] = N_A
    fn_max_dist_no_mediastinum: Union[float, str] = N_A
    fn_mean_dist_no_mediastinum: Union[float, str] = N_A
    fn_95_dist_no_mediastinum: Union[float, str] = N_A
    fn_99_dist_no_mediastinum: Union[float, str] = N_A
    fn_std_dist_no_mediastinum: Union[float, str] = N_A
    fp_max_dist_zone_filled: Union[float, str] = N_A
    fp_mean_dist_zone_filled: Union[float, str] = N_A
    fp_95_dist_zone_filled: Union[float, str] = N_A
    fp_99_dist_zone_filled: Union[float, str] = N_A
    fp_std_dist_zone_filled: Union[float, str] = N_A
    fn_max_dist_zone_filled: Union[float, str] = N_A
    fn_mean_dist_zone_filled: Union[float, str] = N_A
    fn_95_dist_zone_filled: Union[float, str] = N_A
    fn_99_dist_zone_filled: Union[float, str] = N_A
    fn_std_dist_zone_filled: Union[float, str] = N_A
    fp_max_dist_zone_zeroed: Union[float, str] = N_A
    fp_mean_dist_zone_zeroed: Union[float, str] = N_A
    fp_95_dist_zone_zeroed: Union[float, str] = N_A
    fp_99_dist_zone_zeroed: Union[float, str] = N_A
    fp_std_dist_zone_zeroed: Union[float, str] = N_A
    fn_max_dist_zone_zeroed: Union[float, str] = N_A
    fn_mean_dist_zone_zeroed: Union[float, str] = N_A
    fn_95_dist_zone_zeroed: Union[float, str] = N_A
    fn_99_dist_zone_zeroed: Union[float, str] = N_A
    fn_std_dist_zone_zeroed: Union[float, str] = N_A
    fp_max_dist_mm: Union[float, str] = N_A
    fp_mean_dist_mm: Union[float, str] = N_A
    fp_95_dist_mm: Union[float, str] = N_A
    fp_99_dist_mm: Union[float, str] = N_A
    fp_std_dist_mm: Union[float, str] = N_A
    fn_max_dist_mm: Union[float, str] = N_A
    fn_mean_dist_mm: Union[float, str] = N_A
    fn_95_dist_mm: Union[float, str] = N_A
    fn_99_dist_mm: Union[float, str] = N_A
    fn_std_dist_mm: Union[float, str] = N_A
    fp_max_dist_no_mediastinum_mm: Union[float, str] = N_A
    fp_mean_dist_no_mediastinum_mm: Union[float, str] = N_A
    fp_95_dist_no_mediastinum_mm: Union[float, str] = N_A
    fp_99_dist_no_mediastinum_mm: Union[float, str] = N_A
    fp_std_dist_no_mediastinum_mm: Union[float, str] = N_A
    fn_max_dist_no_mediastinum_mm: Union[float, str] = N_A
    fn_mean_dist_no_mediastinum_mm: Union[float, str] = N_A
    fn_95_dist_no_mediastinum_mm: Union[float, str] = N_A
    fn_99_dist_no_mediastinum_mm: Union[float, str] = N_A
    fn_std_dist_no_mediastinum_mm: Union[float, str] = N_A
    fp_max_dist_zone_filled_mm: Union[float, str] = N_A
    fp_mean_dist_zone_filled_mm: Union[float, str] = N_A
    fp_95_dist_zone_filled_mm: Union[float, str] = N_A
    fp_99_dist_zone_filled_mm: Union[float, str] = N_A
    fp_std_dist_zone_filled_mm: Union[float, str] = N_A
    fn_max_dist_zone_filled_mm: Union[float, str] = N_A
    fn_mean_dist_zone_filled_mm: Union[float, str] = N_A
    fn_95_dist_zone_filled_mm: Union[float, str] = N_A
    fn_99_dist_zone_filled_mm: Union[float, str] = N_A
    fn_std_dist_zone_filled_mm: Union[float, str] = N_A
    fp_max_dist_zone_zeroed_mm: Union[float, str] = N_A
    fp_mean_dist_zone_zeroed_mm: Union[float, str] = N_A
    fp_95_dist_zone_zeroed_mm: Union[float, str] = N_A
    fp_99_dist_zone_zeroed_mm: Union[float, str] = N_A
    fp_std_dist_zone_zeroed_mm: Union[float, str] = N_A
    fn_max_dist_zone_zeroed_mm: Union[float, str] = N_A
    fn_mean_dist_zone_zeroed_mm: Union[float, str] = N_A
    fn_95_dist_zone_zeroed_mm: Union[float, str] = N_A
    fn_99_dist_zone_zeroed_mm: Union[float, str] = N_A
    fn_std_dist_zone_zeroed_mm: Union[float, str] = N_A
