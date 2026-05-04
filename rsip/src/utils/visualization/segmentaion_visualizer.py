"""Small utilities to create Plotly 3D mesh visualizations from volumetric masks.

Uses skimage.measure.marching_cubes to extract surfaces and plotly.graph_objects
to render interactive Mesh3d HTML files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from skimage.measure import marching_cubes
import plotly.graph_objects as go

from rsip.src.utils.volumes.mask_ops import binary_dilation_np


def _to_plotly_float16(values: np.ndarray) -> np.ndarray:
    """Normalize numeric coordinates to float16 just before they hit Plotly."""
    return np.asarray(values, dtype=np.float16)


def _safe_marching_cubes(volume: np.ndarray, level: float = 0.5, step_size: int = 1) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Run marching_cubes and return (vertices, faces) or None on failure.

    Handles trivial volumes (empty / constant) gracefully.
    """
    if not isinstance(volume, np.ndarray):
        volume = np.asarray(volume)

    if volume.dtype == np.bool_:
        volume = volume.astype(np.uint8, copy=False)

    # marching_cubes requires a volume with some variation
    if volume.size == 0 or np.all(volume <= level - 1e-12):
        return None

    try:
        verts, faces, _, _ = marching_cubes(
            volume, level=level, step_size=step_size)
        return verts, faces
    except Exception:
        # Any failure (for example, degenerate volume) -> return None
        return None


def create_mesh(vertices: np.ndarray, faces: np.ndarray, color: str, name: str, opacity: float = 0.5) -> go.Mesh3d:
    """Create a Plotly Mesh3d trace from marching_cubes vertices/faces.

    vertices: (N, 3) array
    faces: (M, 3) array of indices
    """
    coords = _to_plotly_float16(vertices)
    x, y, z = coords.T
    i, j, k = faces.T
    return go.Mesh3d(
        x=x, y=y, z=z,
        i=i, j=j, k=k,
        color=color,
        opacity=opacity,
        name=name,
        showlegend=True,
    )


def make_segmentation_comparison_figure(gt: np.ndarray,
                                        pred: np.ndarray,
                                        include_only_errors: bool = False,
                                        step_size: int = 2,
                                        spacing: Optional[Tuple[float,
                                                                float, float]] = None,
                                        representation: str = 'mesh',
                                        sample_fraction: float = 0.1) -> Optional[go.Figure]:
    """Visualize GT vs prediction volumes and their errors as 3D meshes/points.

    Parameters
    ----------
    gt, pred : np.ndarray
        Volumetric masks to compare (foreground > 0).
    include_only_errors : bool
        When True, show only FP/FN; otherwise include GT/pred surfaces too.
    step_size : int
        Marching-cubes step size (higher is faster/coarser).
    spacing : tuple[float, float, float] | None
        Physical voxel spacing used to scale vertex coordinates.
    representation : str
        'mesh' uses marching-cubes surfaces; 'sparse' plots sampled points.
    sample_fraction : float
        Fraction of foreground voxels to keep in sparse mode (0–1).

    Returns
    -------
    go.Figure | None
        3D Plotly figure, or None if no meshes/points can be produced.
    """
    if not isinstance(gt, np.ndarray):
        gt = np.asarray(gt)
    if not isinstance(pred, np.ndarray):
        pred = np.asarray(pred)

    representation = (representation or 'mesh').lower()
    sample_fraction = max(0.0, min(1.0, sample_fraction))

    def _points_trace(mask: np.ndarray, color: str, name: str) -> Optional[go.Scatter3d]:
        coords = np.argwhere(mask)
        if coords.size == 0:
            return None
        if 0.0 < sample_fraction < 1.0:
            rng = np.random.default_rng()
            keep = rng.random(len(coords)) < sample_fraction
            coords = coords[keep]
            if coords.size == 0:
                return None
        if spacing:
            coords = coords * np.array(spacing)
        coords = _to_plotly_float16(coords)
        x, y, z = coords.T
        return go.Scatter3d(
            x=x, y=y, z=z,
            mode='markers',
            marker=dict(size=2, color=color, opacity=0.7),
            name=name,
            showlegend=True,
        )

    # Binary masks for prediction / ground truth
    gt_mask = gt.astype(bool)
    pred_mask = pred.astype(bool)

    if not (gt_mask.any() or pred_mask.any()):
        return None

    traces = []

    # Ground truth and prediction meshes (skip when only errors are requested)
    if not include_only_errors:
        if representation == 'mesh':
            gt_mc = _safe_marching_cubes(
                gt_mask, level=0.5, step_size=step_size)
            if gt_mc is not None:
                verts, faces = gt_mc
                if spacing:
                    verts = verts * np.array(spacing)
                traces.append(create_mesh(
                    verts, faces, color='blue', name='Ground Truth', opacity=0.4))

            pred_mc = _safe_marching_cubes(
                pred_mask, level=0.5, step_size=step_size)
            if pred_mc is not None:
                verts, faces = pred_mc
                if spacing:
                    verts = verts * np.array(spacing)
                traces.append(create_mesh(
                    verts, faces, color='red', name='Prediction', opacity=0.35))
        else:
            gt_trace = _points_trace(gt_mask, 'blue', 'Ground Truth')
            if gt_trace is not None:
                traces.append(gt_trace)
            pred_trace = _points_trace(pred_mask, 'red', 'Prediction')
            if pred_trace is not None:
                traces.append(pred_trace)

    # False positives (predicted but not in GT)
    fp_mask = np.logical_and(pred_mask, np.logical_not(gt_mask))
    if representation == 'mesh':
        fp_mc = _safe_marching_cubes(
            fp_mask, level=0.5, step_size=max(1, step_size))
        if fp_mc is not None:
            verts, faces = fp_mc
            if spacing:
                verts = verts * np.array(spacing)
            traces.append(create_mesh(
                verts, faces, color='green', name='False Positives', opacity=0.65))
    else:
        fp_trace = _points_trace(fp_mask, 'green', 'False Positives')
        if fp_trace is not None:
            traces.append(fp_trace)

    # False negatives (GT but not predicted)
    fn_mask = np.logical_and(gt_mask, np.logical_not(pred_mask))
    if representation == 'mesh':
        fn_mc = _safe_marching_cubes(
            fn_mask, level=0.5, step_size=max(1, step_size))
        if fn_mc is not None:
            verts, faces = fn_mc
            if spacing:
                verts = verts * np.array(spacing)
            traces.append(create_mesh(
                verts, faces, color='orange', name='False Negatives', opacity=0.6))
    else:
        fn_trace = _points_trace(fn_mask, 'orange', 'False Negatives')
        if fn_trace is not None:
            traces.append(fn_trace)

    if not traces:
        return None

    fig = go.Figure()
    for t in traces:
        fig.add_trace(t)

    fig.update_layout(
        scene=dict(aspectmode='data'),
        width=900,
        height=800,
        legend_title_text='Segmentation',
        title='Segmentation comparison (GT vs Prediction and errors)'
    )

    return fig


def write_segmentation_comparison_html(gt: np.ndarray,
                                       pred: np.ndarray,
                                       out_path: Path,
                                       step_size: int = 2,
                                       spacing: Optional[Tuple[float, float, float]] = None) -> Optional[Path]:
    """Make the segmentation comparison figure and write to out_path (HTML).

    Returns the path when saved, otherwise None.
    """
    fig = make_segmentation_comparison_figure(
        gt, pred, step_size=step_size, spacing=spacing)
    if fig is None:
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs='cdn', full_html=True)
    return out_path


def _dilate_mask(mask: np.ndarray, *, iterations: int = 2) -> np.ndarray:
    mask = np.asarray(mask) > 0 if mask is not None else np.asarray([])
    if mask.size == 0:
        return mask
    return binary_dilation_np(mask, iterations=iterations)


def make_vessel_segmentation_figure(gt_mask: np.ndarray,
                                    pred_mask: np.ndarray,
                                    fn_mask: Optional[np.ndarray] = None,
                                    fp_mask: Optional[np.ndarray] = None,
                                    *,
                                    spacing: Optional[Tuple[float,
                                                            float, float]] = None,
                                    iterations: int = 2,
                                    level: float = 0.5,
                                    step_size: int = 1) -> Optional[go.Figure]:
    """Build a combined vessel figure showing GT, prediction, and optional FP/FN.

    Masks are dilated slightly for visual continuity, then converted to meshes
    with marching cubes. Returns None if no non-empty masks remain.
    """
    gt_mask = _dilate_mask(gt_mask, iterations=iterations)
    pred_mask = _dilate_mask(pred_mask, iterations=iterations)
    fn_mask = _dilate_mask(fn_mask, iterations=iterations)
    fp_mask = _dilate_mask(fp_mask, iterations=iterations)

    meshes = [
        (gt_mask, 'blue', 'Ground Truth', 0.35),
        (pred_mask, 'red', 'Prediction', 0.35),
        (fp_mask, 'green', 'False Positives', 0.65),
        (fn_mask, 'orange', 'False Negatives', 0.6),
    ]

    fig = go.Figure()
    added = False

    for mask, color, name, opacity in meshes:
        if mask.size == 0 or not mask.any():
            continue
        marching = _safe_marching_cubes(
            mask, level=level, step_size=step_size)
        if marching is None:
            continue
        verts, faces = marching
        if spacing:
            verts = verts * np.array(spacing)
        fig.add_trace(create_mesh(verts, faces, color=color,
                                  name=name, opacity=opacity))
        added = True

    if not added:
        return None

    fig.update_layout(
        scene=dict(aspectmode='data'),
        width=900,
        height=800,
        legend_title_text='Segmentation',
        title='Vessel segmentation comparison (provided FP/FN)',
    )

    return fig
