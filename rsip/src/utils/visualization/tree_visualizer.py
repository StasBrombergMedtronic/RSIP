"""Plotly helpers to visualize skeleton graphs and apply simple Laplacian smoothing."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import plotly.graph_objects as go


def _float16_breaks(values: Iterable[Optional[float]]) -> List[Optional[np.float16]]:
    """Coerce numeric lists with separators into float16 while preserving None breaks."""
    return [np.float16(val) if val is not None else None for val in values]


def _graph_to_line_trace(graph: Optional[nx.Graph], *, color: str, name: str, width: float = 3.0, dash: Optional[str] = None) -> Optional[go.Scatter3d]:
    if graph is None or graph.number_of_edges() == 0:
        return None

    xs: List[Optional[float]] = []
    ys: List[Optional[float]] = []
    zs: List[Optional[float]] = []

    for u, v in graph.edges():
        xs.extend([u[0], v[0], None])
        ys.extend([u[1], v[1], None])
        zs.extend([u[2], v[2], None])

    if not xs:
        return None
    xs = _float16_breaks(xs)
    ys = _float16_breaks(ys)
    zs = _float16_breaks(zs)

    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode='lines',
        name=name,
        line=dict(color=color, width=width, dash=dash),
        opacity=0.9,
        hoverinfo='skip',
    )


def _points_trace(points_mm: Optional[np.ndarray], *, color: str, name: str, size: float = 2.0, opacity: float = 0.15, sample: int = 3000) -> Optional[go.Scatter3d]:
    if points_mm is None or points_mm.size == 0:
        return None
    coords = points_mm
    if sample and coords.shape[0] > sample:
        idx = np.linspace(0, coords.shape[0] - 1, num=sample, dtype=int)
        coords = coords[idx]
    coords = np.asarray(coords, dtype=np.float16)
    return go.Scatter3d(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        mode='markers',
        name=name,
        marker=dict(size=size, color=color, opacity=opacity),
        hoverinfo='skip',
    )


def make_vessel_graph_figure(gt_graph: Any,
                             pred_graph: Any,
                             fn_graph: Any,
                             fp_graph: Any,
                             gt_lung_trace_points: Optional[np.ndarray] = None,
                             gt_vessel_trace_points: Optional[np.ndarray] = None,
                             pred_vessel_trace_points: Optional[np.ndarray] = None) -> Optional[go.Figure]:
    """Render vessel skeleton graphs (GT/pred/FP/FN) and optional lung/vessel samples."""

    traces = [
        _graph_to_line_trace(gt_graph, color='blue', name='Ground Truth'),
        _graph_to_line_trace(pred_graph, color='red', name='Prediction'),
        _graph_to_line_trace(fp_graph, color='green',
                             name='False Detections', width=2.0),
        _graph_to_line_trace(fn_graph, color='orange',
                             name='Missed Detections', width=2.0),
        _points_trace(gt_lung_trace_points,
                      color='rgba(0, 0, 255, 0.4)',
                      name='GT lung surface',
                      size=1.5,
                      opacity=0.5,
                      sample=4000),
        _points_trace(gt_vessel_trace_points,
                      color='rgb(0, 160, 255)',
                      name='GT vessel segmentation',
                      size=1.5,
                      opacity=0.35,
                      sample=12000),
        _points_trace(pred_vessel_trace_points,
                      color='rgb(255, 120, 120)',
                      name='Pred vessel segmentation',
                      size=1.5,
                      opacity=0.35,
                      sample=12000),
    ]

    traces = [trace for trace in traces if trace is not None]
    if not traces:
        return None

    fig = go.Figure(traces)
    fig.update_layout(
        scene=dict(aspectmode='data'),
        width=900,
        height=800,
        legend_title_text='Vessel graphs',
        title='Vessel connectivity graphs (GT vs Prediction)',
    )
    return fig


__all__ = ['make_vessel_graph_figure']
