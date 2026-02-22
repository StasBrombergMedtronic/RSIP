"""Plotly helpers to visualize skeleton graphs and apply simple Laplacian smoothing."""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import plotly.graph_objects as go

_COMPONENT_SYMBOLS: Tuple[str, ...] = (
    'circle',
    'circle-open',
    'cross',
    'diamond',
    'diamond-open',
    'square',
    'square-open',
    'x',
)


def _float16_breaks(values: Iterable[Optional[float]]) -> List[Optional[np.float16]]:
    """Coerce numeric lists with separators into float16 while preserving None breaks."""
    return [np.float16(val) if val is not None else None for val in values]


def _graph_to_line_trace(graph: Optional[nx.Graph], *, color: str, name: str, width: float = 3.0, dash: Optional[str] = None, legendgroup: Optional[str] = None) -> Optional[go.Scatter3d]:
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
        legendgroup=legendgroup,
    )


def _node_xyz_radius(node: Any) -> Optional[Tuple[float, float, float, Optional[float]]]:
    if isinstance(node, (tuple, list, np.ndarray)) and len(node) >= 3:
        x, y, z = float(node[0]), float(node[1]), float(node[2])
        radius: Optional[float] = None
        if len(node) >= 5:
            radius = float(node[3])
        elif len(node) == 4:
            candidate = node[3]
            if isinstance(candidate, (int, float, np.floating)):
                value = float(candidate)
                if abs(value) < 1000:
                    radius = value
        return x, y, z, radius
    return None


def _graph_node_trace(graph: Optional[nx.Graph], *, color: str, name: str, size: float = 5.0, endpoint_only: bool = False, legendgroup: Optional[str] = None) -> Optional[go.Scatter3d]:
    if graph is None or graph.number_of_nodes() == 0:
        return None

    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    radii: List[float] = []

    for node in graph.nodes():
        if endpoint_only and graph.degree(node) != 1:
            continue
        coords = _node_xyz_radius(node)
        if coords is None:
            continue
        x, y, z, radius = coords
        xs.append(x)
        ys.append(y)
        zs.append(z)
        radii.append(float(radius) if radius is not None else np.nan)

    if not xs:
        return None

    return go.Scatter3d(
        x=np.asarray(xs, dtype=np.float16),
        y=np.asarray(ys, dtype=np.float16),
        z=np.asarray(zs, dtype=np.float16),
        mode='markers',
        name=name,
        marker=dict(size=size, color='rgba(0, 0, 0, 0)', line=dict(width=0)),
        customdata=np.asarray(radii, dtype=np.float32)[:, None],
        hovertemplate='x: %{x:.2f} mm<br>y: %{y:.2f} mm<br>z: %{z:.2f} mm<br>r: %{customdata[0]:.2f} mm<extra></extra>',
        opacity=1.0,
        showlegend=False,
        legendgroup=legendgroup,
    )


def _node_xyz_radius(node: Any) -> Optional[Tuple[float, float, float, Optional[float]]]:
    if isinstance(node, (tuple, list, np.ndarray)) and len(node) >= 3:
        x, y, z = float(node[0]), float(node[1]), float(node[2])
        radius: Optional[float] = None
        if len(node) >= 5:
            radius = float(node[3])
        elif len(node) == 4:
            candidate = node[3]
            if isinstance(candidate, (int, float, np.floating)):
                value = float(candidate)
                if abs(value) < 1000:
                    radius = value
        return x, y, z, radius
    return None


def _graph_node_trace(graph: Optional[nx.Graph], *, color: str, name: str, size: float = 5.0, endpoint_only: bool = False, legendgroup: Optional[str] = None) -> Optional[go.Scatter3d]:
    if graph is None or graph.number_of_nodes() == 0:
        return None

    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    radii: List[float] = []

    for node in graph.nodes():
        if endpoint_only and graph.degree(node) != 1:
            continue
        coords = _node_xyz_radius(node)
        if coords is None:
            continue
        x, y, z, radius = coords
        xs.append(x)
        ys.append(y)
        zs.append(z)
        radii.append(float(radius) if radius is not None else np.nan)

    if not xs:
        return None

    return go.Scatter3d(
        x=np.asarray(xs, dtype=np.float16),
        y=np.asarray(ys, dtype=np.float16),
        z=np.asarray(zs, dtype=np.float16),
        mode='markers',
        name=name,
        marker=dict(size=size, color='rgba(0, 0, 0, 0)', line=dict(width=0)),
        customdata=np.asarray(radii, dtype=np.float32)[:, None],
        hovertemplate='x: %{x:.2f} mm<br>y: %{y:.2f} mm<br>z: %{z:.2f} mm<br>r: %{customdata[0]:.2f} mm<extra></extra>',
        opacity=1.0,
        showlegend=False,
        legendgroup=legendgroup,
    )


def _points_trace(points_mm: Optional[np.ndarray], *, color: str, name: str, size: float = 2.0, opacity: float = 0.15, sample: int = 3000) -> Optional[go.Scatter3d]:
    if points_mm is None or points_mm.size == 0:
        return None
    coords = np.asarray(points_mm)
    component_labels: Optional[np.ndarray] = None
    if coords.ndim == 2 and coords.shape[1] >= 4:
        component_labels = coords[:, 3]
        coords = coords[:, :3]
    if sample and coords.shape[0] > sample:
        idx = np.linspace(0, coords.shape[0] - 1, num=sample, dtype=int)
        coords = coords[idx]
        if component_labels is not None:
            component_labels = component_labels[idx]
    coords = np.asarray(coords, dtype=np.float16)
    marker_kwargs = dict(size=size, color=color, opacity=opacity)
    if component_labels is not None:
        labels = component_labels.astype(int, copy=False)
        symbols = _COMPONENT_SYMBOLS
        marker_kwargs['symbol'] = [
            symbols[(label - 1) % len(symbols)] if label > 0 else symbols[0]
            for label in labels
        ]
    return go.Scatter3d(
        x=coords[:, 0],
        y=coords[:, 1],
        z=coords[:, 2],
        mode='markers',
        name=name,
        marker=marker_kwargs,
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
        _graph_to_line_trace(gt_graph, color='blue',
                             name='Ground Truth', legendgroup='gt'),
        _graph_to_line_trace(pred_graph, color='red',
                             name='Prediction', legendgroup='pred'),
        _graph_to_line_trace(gt_graph, color='blue',
                             name='Ground Truth', legendgroup='gt'),
        _graph_to_line_trace(pred_graph, color='red',
                             name='Prediction', legendgroup='pred'),
        _graph_to_line_trace(fp_graph, color='green',
                             name='False Detections', width=2.0, legendgroup='fp'),
        _graph_to_line_trace(fn_graph, color='orange',
                             name='Missed Detections', width=2.0, legendgroup='fn'),
    ]
    traces.extend([
        _graph_node_trace(gt_graph, color='blue',
                          name='Ground Truth nodes', legendgroup='gt'),
        _graph_node_trace(pred_graph, color='red',
                          name='Prediction nodes', legendgroup='pred'),
        _graph_node_trace(fp_graph, color='green',
                          name='False Detection nodes', size=2.5, legendgroup='fp'),
        _graph_node_trace(fn_graph, color='orange',
                          name='Missed Detection nodes', size=2.5, legendgroup='fn'),
        _points_trace(gt_lung_trace_points,
                      color='rgba(0, 0, 255, 0.4)',
                      name='GT lung surface',
                      size=1.5,
                      opacity=0.5,
                      sample=4000),
        _points_trace(gt_vessel_trace_points,
                      color='rgb(0, 160, 255)',
                      name='GT vessel segmentation',
                      size=3.0,
                      opacity=0.7,
                      sample=12000),
        _points_trace(pred_vessel_trace_points,
                      color='rgb(255, 120, 120)',
                      name='Pred vessel segmentation',
                      size=3.0,
                      opacity=0.7,
                      sample=12000),
    ])

    traces = [trace for trace in traces if trace is not None]
    if not traces:
        return None

    fig = go.Figure(traces)
    fig.update_layout(
        scene=dict(aspectmode='data'),
        width=900,
        height=800,
        legend=dict(groupclick='togglegroup'),
        legend_title_text='Vessel graphs',
        title='Vessel connectivity graphs (GT vs Prediction)',
    )
    return fig


__all__ = ['make_vessel_graph_figure']
