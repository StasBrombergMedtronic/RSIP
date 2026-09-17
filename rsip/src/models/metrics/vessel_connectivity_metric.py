from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import label as sk_label

from evo.skeleton_graph.volume_tree import VolumeTree
from evo.skeleton_graph.run_interpolation_tree import interp_graph

from .metric_base import Metric, MetricResult

StrPath = Union[str, Path]


def _laplacian_smooth_positions(graph: nx.Graph, positions: Dict[Any, np.ndarray], *, iterations: int = 1, lam: float = 0.5) -> Dict[Any, np.ndarray]:
    if iterations <= 0 or graph.number_of_nodes() == 0:
        return positions

    cur = positions.copy()
    for _ in range(iterations):
        nxt: Dict[Any, np.ndarray] = {}
        for node, pos in cur.items():
            neigh = [nbr for nbr in graph.neighbors(node) if nbr in cur]
            if not neigh:
                nxt[node] = pos
                continue
            mean_neighbor = np.mean([cur[n] for n in neigh], axis=0)
            nxt[node] = (1.0 - lam) * pos + lam * mean_neighbor
        cur = nxt
    return cur


def _sample_mask_points(mask: Optional[np.ndarray],
                        voxel_size: Tuple[float, float, float],
                        *,
                        sample_prob: float = 0.1,
                        rng: Optional[np.random.Generator] = None,
                        surface_only: bool = False,
                        return_component_labels: bool = False) -> np.ndarray:
    """Return a sparse set of mask voxels (in mm) for visualization.

    When return_component_labels is True, a component id is appended as a 4th column.
    """
    if mask is None:
        return np.zeros((0, 4), dtype=float) if return_component_labels else np.zeros((0, 3), dtype=float)
    mask = np.asarray(mask) > 0
    if mask.size == 0:
        return np.zeros((0, 4), dtype=float) if return_component_labels else np.zeros((0, 3), dtype=float)

    component_labels: Optional[np.ndarray] = None
    if return_component_labels:
        component_labels = sk_label(mask, connectivity=1, background=0)

    if surface_only:
        inner = (
            np.roll(mask, 1, axis=0)
            & np.roll(mask, -1, axis=0)
            & np.roll(mask, 1, axis=1)
            & np.roll(mask, -1, axis=1)
            & np.roll(mask, 1, axis=2)
            & np.roll(mask, -1, axis=2)
        )
        mask = mask & ~inner

    sample_prob = float(sample_prob)
    if sample_prob <= 0.0:
        return np.zeros((0, 4), dtype=float) if return_component_labels else np.zeros((0, 3), dtype=float)

    coords_idx = np.argwhere(mask)
    if coords_idx.size == 0:
        return np.zeros((0, 4), dtype=float) if return_component_labels else np.zeros((0, 3), dtype=float)
    if sample_prob < 1.0:
        rng = np.random.default_rng(0) if rng is None else rng
        keep = rng.random(coords_idx.shape[0]) < sample_prob
        coords_idx = coords_idx[keep]
        if coords_idx.size == 0:
            return np.zeros((0, 4), dtype=float) if return_component_labels else np.zeros((0, 3), dtype=float)
    coords_mm = coords_idx.astype(float) * np.asarray(voxel_size, dtype=float)
    if not return_component_labels:
        return coords_mm
    labels = component_labels[coords_idx[:, 0], coords_idx[:, 1], coords_idx[:, 2]]
    return np.column_stack((coords_mm, labels.astype(float)))


def _sample_lung_surface_points(lung_mask: np.ndarray,
                                voxel_size: Tuple[float, float, float],
                                *,
                                sample_prob: float = 0.1,
                                rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Return a sparse set of surface voxels (in mm) for visualization."""
    return _sample_mask_points(
        lung_mask, voxel_size, sample_prob=sample_prob, rng=rng, surface_only=True)


def _histogram(values: np.ndarray, bins: int = 10) -> Dict[float, int]:
    if values.size == 0:
        return {}
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {}
    min_val = float(clean.min())
    max_val = float(clean.max())
    if max_val == min_val:
        return {max_val: int(clean.size)}
    counts, edges = np.histogram(clean, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {float(center): int(count) for center, count in zip(centers, counts)}


def _sample_scan_intensities(nodes: Sequence[Any],
                             scan: Optional[np.ndarray]) -> np.ndarray:
    if scan is None:
        return np.zeros((0,), dtype=float)
    scan_arr = np.asarray(scan)
    scan_arr = np.squeeze(scan_arr)
    if scan_arr.ndim != 3:
        return np.zeros((0,), dtype=float)
    shape = scan_arr.shape
    intensities: List[float] = []
    for node in nodes:
        coords = np.asarray(getattr(node, 'zyx_vox', None), dtype=float)
        if coords.shape != (3,):
            continue
        idx = np.rint(coords).astype(int)
        if np.any(idx < 0) or np.any(idx >= shape):
            continue
        intensities.append(float(scan_arr[tuple(idx)]))
    if not intensities:
        return np.zeros((0,), dtype=float)
    return np.asarray(intensities, dtype=float)


@dataclass(frozen=True)
class VesselConnectivityResult(MetricResult):
    recall: float
    precision: float
    fn_median: float
    fn_mean: float
    fn_max: float
    fp_median: float
    fp_mean: float
    fp_max: float
    fn_radii_hist: Dict[float, int] = field(default_factory=dict)
    fp_radii_hist: Dict[float, int] = field(default_factory=dict)
    fn_intensity_hist: Dict[float, int] = field(default_factory=dict)
    fp_intensity_hist: Dict[float, int] = field(default_factory=dict)
    gt_lung_trace_points: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=float))
    gt_vessel_trace_points: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=float))
    pred_vessel_trace_points: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=float))
    gt_graph: nx.Graph = field(default_factory=nx.Graph)
    pred_graph: nx.Graph = field(default_factory=nx.Graph)
    fn_graph: nx.Graph = field(default_factory=nx.Graph)
    fp_graph: nx.Graph = field(default_factory=nx.Graph)

    def to_serializable(self) -> Dict[str, Any]:
        # Avoid dataclasses.asdict recursion into large graphs; return only scalar metrics.
        return {
            'metric_name': self.metric_name,
            'recall': self.recall,
            'precision': self.precision,
            'fn_median': self.fn_median,
            'fn_mean': self.fn_mean,
            'fn_max': self.fn_max,
            'fp_median': self.fp_median,
            'fp_mean': self.fp_mean,
            'fp_max': self.fp_max,
            'fn_radii_hist': self.fn_radii_hist,
            'fp_radii_hist': self.fp_radii_hist,
            'fn_intensity_hist': self.fn_intensity_hist,
            'fp_intensity_hist': self.fp_intensity_hist,
            'gt_lung_trace_points': self.gt_lung_trace_points.tolist(),
            'gt_vessel_trace_points': self.gt_vessel_trace_points.tolist(),
            'pred_vessel_trace_points': self.pred_vessel_trace_points.tolist(),
        }


class VesselConnectivityMetric(Metric[VesselConnectivityResult]):
    def __init__(self, metric_name: str = 'vessel_metric') -> None:
        self._metric_name = metric_name

    @property
    def name(self) -> str:
        return self._metric_name

    def evaluate(
        self,
        pred_paths: Sequence[StrPath],
        gt_paths: Sequence[StrPath],
        gt_lung_mask: np.ndarray,
        pred_lung_mask: np.ndarray,
        gt_vessel_mask: Optional[np.ndarray] = None,
        pred_vessel_mask: Optional[np.ndarray] = None,
        vessel_sample_prob: float = 0.15,
        scan_volume: Optional[np.ndarray] = None,
    ) -> VesselConnectivityResult:
        if not gt_paths:
            raise ValueError(
                'At least one ground-truth vessel tree path is required.')
        if not pred_paths:
            raise ValueError(
                'At least one prediction vessel tree path is required.')

        non_interp_gt_trees = [VolumeTree.load(path) for path in gt_paths]
        gt_trees = [interp_graph(tree) for tree in non_interp_gt_trees]
        non_interp_pred_trees = [VolumeTree.load(path) for path in pred_paths]
        pred_trees = [interp_graph(tree) for tree in non_interp_pred_trees]

        all_trees = gt_trees + pred_trees
        first_voxel_size = all_trees[0].voxel_size if all_trees else None
        if first_voxel_size is None:
            raise ValueError(
                'Unable to determine voxel size for vessel trees.')
        if not all(tree.voxel_size == first_voxel_size for tree in all_trees):
            raise ValueError(
                'Voxel sizes are not consistent across vessel trees.')

        first_volume_size = all_trees[0].shape
        if not all(tree.shape == first_volume_size for tree in all_trees):
            raise ValueError(
                'Volume sizes are not consistent across vessel trees.')

        pred_coords_mm = np.concatenate([
            np.array([node.zyx_mm(first_voxel_size) for node in tree.nodes])
            for tree in pred_trees
        ])
        pred_tree = cKDTree(pred_coords_mm)

        pred_lung_coords_mm = np.array(np.nonzero(
            pred_lung_mask)).T * np.array(first_voxel_size)
        pred_lung_tree = cKDTree(pred_lung_coords_mm)

        gt_coords_mm = np.concatenate([
            np.array([node.zyx_mm(first_voxel_size) for node in tree.nodes])
            for tree in gt_trees
        ])
        gt_tree = cKDTree(gt_coords_mm)

        gt_lung_coords_mm = np.array(np.nonzero(
            gt_lung_mask)).T * np.array(first_voxel_size)
        gt_lung_tree = cKDTree(gt_lung_coords_mm)

        gt_lung_trace_points = _sample_lung_surface_points(
            gt_lung_mask, tuple(first_voxel_size), sample_prob=0.1)
        gt_vessel_trace_points = _sample_mask_points(
            gt_vessel_mask,
            tuple(first_voxel_size),
            sample_prob=vessel_sample_prob,
            rng=np.random.default_rng(1),
            surface_only=True,
            return_component_labels=True,
        )
        pred_vessel_trace_points = _sample_mask_points(
            pred_vessel_mask,
            tuple(first_voxel_size),
            sample_prob=vessel_sample_prob,
            rng=np.random.default_rng(2),
            surface_only=True,
            return_component_labels=True,
        )

        gt_graph = nx.Graph()
        pred_graph = nx.Graph()
        fn_nodes: set[Any] = set()
        fp_nodes: set[Any] = set()
        node_to_label: Dict[Any, Tuple[float, float, float, float, int]] = {}
        gt_near_lung_nodes = 0
        pred_near_lung_nodes = 0

        gt_missed_cc_sizes: List[int] = []
        for tree in gt_trees:
            tree_nodes = list(tree.nodes)
            coords = [tuple(node.zyx_mm(first_voxel_size))
                      for node in tree_nodes]
            tree_vox = np.array(coords)
            distances, _ = pred_tree.query(tree_vox)
            lung_distances, _ = gt_lung_tree.query(tree_vox)
            for i, node in enumerate(tree_nodes):
                near_lung = lung_distances[i] < max(1, 2 * node.radius)
                if near_lung:
                    gt_near_lung_nodes += 1
                    if distances[i] >= max(2, 0.4 * node.radius):
                        fn_nodes.add(node)
                if node.parent is not None:
                    gt_graph.add_edge(node, node.parent)
        fn_graph = nx.Graph()
        fn_graph.add_nodes_from(fn_nodes)
        for node in fn_nodes:
            if node.parent in fn_nodes:
                fn_graph.add_edge(node, node.parent)
            for child in node.child:
                if child in fn_nodes:
                    fn_graph.add_edge(node, child)
        connected_components = list(nx.connected_components(fn_graph))
        gt_missed_cc_sizes = [len(component)
                              for component in connected_components]

        fn_median = float(np.median(gt_missed_cc_sizes)
                          ) if gt_missed_cc_sizes else 0.0
        fn_max = float(max(gt_missed_cc_sizes)) if gt_missed_cc_sizes else 0.0
        fn_mean = float(np.mean(gt_missed_cc_sizes)
                        ) if gt_missed_cc_sizes else 0.0

        pred_missed_cc_sizes: List[int] = []
        for tree in pred_trees:
            tree_nodes = list(tree.nodes)
            coords = [tuple(node.zyx_mm(first_voxel_size))
                      for node in tree_nodes]
            tree_vox = np.array(coords)
            distances, _ = gt_tree.query(tree_vox)
            lung_distances, _ = pred_lung_tree.query(tree_vox)
            for i, node in enumerate(tree_nodes):
                near_lung = lung_distances[i] < max(1, 2 * node.radius)
                if near_lung:
                    pred_near_lung_nodes += 1
                    if distances[i] >= max(2, 0.4 * node.radius):
                        fp_nodes.add(node)
                if node.parent is not None:
                    pred_graph.add_edge(node, node.parent)
        fp_graph = nx.Graph()
        fp_graph.add_nodes_from(fp_nodes)
        for node in fp_nodes:
            if node.parent in fp_nodes:
                fp_graph.add_edge(node, node.parent)
        connected_components = list(nx.connected_components(fp_graph))
        pred_missed_cc_sizes = [len(component)
                                for component in connected_components]

        fp_median = float(np.median(pred_missed_cc_sizes)
                          ) if pred_missed_cc_sizes else 0.0
        fp_max = float(max(pred_missed_cc_sizes)
                       ) if pred_missed_cc_sizes else 0.0
        fp_mean = float(np.mean(pred_missed_cc_sizes)
                        ) if pred_missed_cc_sizes else 0.0

        fn_count = float(len(fn_nodes))
        gt_tp = max(float(gt_near_lung_nodes) - fn_count, 0.0)
        recall = gt_tp / \
            float(gt_near_lung_nodes) if gt_near_lung_nodes > 0 else 1.0

        fp_count = float(len(fp_nodes))
        pred_tp = max(float(pred_near_lung_nodes) - fp_count, 0.0)
        precision = pred_tp / \
            float(pred_near_lung_nodes) if pred_near_lung_nodes > 0 else 1.0

        fn_radii_hist = _histogram(
            np.array([node.radius for node in fn_nodes], dtype=float))
        fp_radii_hist = _histogram(
            np.array([node.radius for node in fp_nodes], dtype=float))
        fn_intensity_hist = _histogram(
            _sample_scan_intensities(fn_nodes, scan_volume))
        fp_intensity_hist = _histogram(
            _sample_scan_intensities(fp_nodes, scan_volume))

        def _sparsify_interploated_graphs(graph: nx.Graph, missed_graph: nx.Graph, non_interp_trees: List[VolumeTree]) -> Tuple[nx.Graph, nx.Graph]:
            sparsified_graph = nx.Graph()
            sparsified_missed_graph = nx.Graph()
            for tree in non_interp_trees:
                for node in tree.nodes:
                    if node.parent is None:
                        continue
                    sparsified_graph.add_edge(node, node.parent)
                    interp_path = nx.shortest_path(
                        graph, source=node, target=node.parent)
                    missed_node_head = None
                    missed_node_tail = None
                    for interp_node in interp_path:
                        if interp_node in missed_graph:
                            if missed_node_head is None:
                                missed_node_head = interp_node
                            missed_node_tail = interp_node
                        elif (missed_node_head is not None) and (missed_node_tail is not None):
                            if missed_node_head == missed_node_tail:
                                sparsified_missed_graph.add_node(
                                    missed_node_head)
                            else:
                                sparsified_missed_graph.add_edge(
                                    missed_node_head, missed_node_tail)
                            missed_node_head = None
                            missed_node_tail = None
                    else:
                        if (missed_node_head is not None) and (missed_node_tail is not None):
                            if missed_node_head == missed_node_tail:
                                sparsified_missed_graph.add_node(
                                    missed_node_head)
                            else:
                                sparsified_missed_graph.add_edge(
                                    missed_node_head, missed_node_tail)
            return sparsified_graph, sparsified_missed_graph

        def _add_labels(positions: Dict[Any, np.ndarray]) -> None:
            for node, pos in positions.items():
                radius = float(getattr(node, 'radius', 0.0))
                node_to_label[node] = (
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    radius,
                    id(node),
                )

        gt_positions = {n: np.asarray(
            n.zyx_mm(first_voxel_size), dtype=float) for n in gt_graph.nodes}
        pred_positions = {n: np.asarray(
            n.zyx_mm(first_voxel_size), dtype=float) for n in pred_graph.nodes}
        gt_positions = _laplacian_smooth_positions(
            gt_graph, gt_positions, iterations=1, lam=0.5)
        pred_positions = _laplacian_smooth_positions(
            pred_graph, pred_positions, iterations=1, lam=0.5)
        _add_labels(gt_positions)
        _add_labels(pred_positions)

        gt_graph, fn_graph = _sparsify_interploated_graphs(
            gt_graph, fn_graph, non_interp_gt_trees)
        pred_graph, fp_graph = _sparsify_interploated_graphs(
            pred_graph, fp_graph, non_interp_pred_trees)

        def relabel(graph: nx.Graph) -> nx.Graph:
            return nx.relabel_nodes(graph, node_to_label, copy=True)
        return VesselConnectivityResult(
            metric_name=self.name,
            recall=float(recall),
            precision=float(precision),
            fn_median=fn_median,
            fn_mean=fn_mean,
            fn_max=fn_max,
            fp_median=fp_median,
            fp_mean=fp_mean,
            fp_max=fp_max,
            fn_radii_hist=fn_radii_hist,
            fp_radii_hist=fp_radii_hist,
            fn_intensity_hist=fn_intensity_hist,
            fp_intensity_hist=fp_intensity_hist,
            gt_graph=relabel(gt_graph),
            pred_graph=relabel(pred_graph),
            fn_graph=relabel(fn_graph),
            fp_graph=relabel(fp_graph),
            gt_lung_trace_points=gt_lung_trace_points,
            gt_vessel_trace_points=gt_vessel_trace_points,
            pred_vessel_trace_points=pred_vessel_trace_points,
        )


__all__ = ['VesselConnectivityMetric', 'VesselConnectivityResult']
