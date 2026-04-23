import numpy as np
from typing import Tuple
from scipy.spatial import cKDTree

from evo.skeleton_graph.volume_tree import VolumeTree
from evo.skeleton_graph.run_interpolation_tree import interp_graph
from evo.lung_tree.benchmark.lung_tree_skel_eval_params import LungTreeSkelEvalParams
from evo.lung_tree.benchmark.lung_tree_skel_eval_result import LungTreeSkelEvalResult


class LungTreeSkelEval:
    precision_digits = 5

    def __init__(self, params: LungTreeSkelEvalParams):
        self.params = params

    # -- Coverage: % of GT nodes matched by a nearby pred node --
    def _get_coverage_stats(self, gt_coords: np.ndarray, pred_coords: np.ndarray,
                            gt_radii: np.ndarray) -> Tuple[float, int, int]:
        pred_tree = cKDTree(pred_coords)
        thresholds = np.maximum(self.params.min_coverage_threshold,
                                self.params.dist_thresh_ratio * gt_radii)
        dists, _ = pred_tree.query(gt_coords, k=1)
        num_gt_nodes = len(gt_coords)
        num_matched = int(np.sum(dists <= thresholds))
        coverage = 100.0 * (num_matched / num_gt_nodes) if num_gt_nodes else 0.0
        return coverage, num_matched, num_gt_nodes

    # -- Nearest-neighbor distances (both directions) --
    @staticmethod
    def _nn_distances(gt_coords: np.ndarray, pred_coords: np.ndarray
                      ) -> Tuple[float, float, float, float]:
        tree_gt = cKDTree(gt_coords)
        tree_pred = cKDTree(pred_coords)

        d_pred_to_gt, _ = tree_gt.query(pred_coords, k=1)
        d_gt_to_pred, _ = tree_pred.query(gt_coords, k=1)

        return (float(np.max(d_pred_to_gt)),
                float(np.mean(d_pred_to_gt)),
                float(np.max(d_gt_to_pred)),
                float(np.mean(d_gt_to_pred)))

    # -- Radius comparison: for each pred node, compare to nearest GT --
    @staticmethod
    def _radius_comparison(gt_coords: np.ndarray, gt_radii: np.ndarray,
                           pred_coords: np.ndarray, pred_radii: np.ndarray
                           ) -> Tuple[float, float, float]:
        tree_gt = cKDTree(gt_coords)
        _, nearest_gt_idx = tree_gt.query(pred_coords, k=1)

        matched_gt_radii = gt_radii[nearest_gt_idx]
        diff = pred_radii - matched_gt_radii
        abs_diff = np.abs(diff)
        pct_diff = np.where(matched_gt_radii > 0,
                            100.0 * diff / matched_gt_radii, 0.0)

        return (float(np.mean(abs_diff)),
                float(np.mean(diff)),
                float(np.mean(pct_diff)))

    # -- Main entry point --
    def process(self, case_id: str, gt_tree: VolumeTree, pred_tree: VolumeTree) -> LungTreeSkelEvalResult:
        assert gt_tree.shape == pred_tree.shape, "GT and prediction trees have different shapes!"
        gt_tree = interp_graph(gt_tree)
        pred_tree = interp_graph(pred_tree)

        gt_coords = gt_tree.coords_xyz
        pred_coords = pred_tree.coords_xyz
        gt_radii = gt_tree.radii
        pred_radii = pred_tree.radii

        coverage, num_matched, num_gt_nodes = self._get_coverage_stats(gt_coords, pred_coords, gt_radii)
        max_d_p2g, mean_d_p2g, max_d_g2p, mean_d_g2p = self._nn_distances(gt_coords, pred_coords)
        mean_abs_r_diff, mean_signed_r_diff, mean_pct_r_diff = self._radius_comparison(
            gt_coords, gt_radii, pred_coords, pred_radii)

        p = self.precision_digits
        return LungTreeSkelEvalResult(
            case_id=case_id,
            gt_nodes=num_gt_nodes,
            pred_nodes=len(pred_coords),
            coverage=round(coverage, p),
            matched_nodes=num_matched,
            max_dist_pred_to_gt=round(max_d_p2g, p),
            mean_dist_pred_to_gt=round(mean_d_p2g, p),
            max_dist_gt_to_pred=round(max_d_g2p, p),
            mean_dist_gt_to_pred=round(mean_d_g2p, p),
            abs_radius_diff=round(mean_abs_r_diff, p),
            signed_radius_diff=round(mean_signed_r_diff, p),
            pct_radius_diff=round(mean_pct_r_diff, p),
        )
