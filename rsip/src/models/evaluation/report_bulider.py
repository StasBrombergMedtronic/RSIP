from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean, median
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from warnings import warn

import nibabel as nib
import numpy as np
import plotly.graph_objects as go

from loop import loop_over
from useful_types import StrPath

from rsip.src.models.metrics import (LesionDetectionResult,
                                     MetricResult,
                                     PleuraErrorResult,
                                     VesselConnectivityResult)
from rsip.src.utils.visualization.segmentaion_visualizer import (
    make_segmentation_comparison_figure,
)
from rsip.src.utils.visualization.tree_visualizer import make_vessel_graph_figure


from rsip.src.models.metrics.lesion_detection_metric import LESION_CLASS_LABEL


@dataclass
class EvaluationMetrics:
    pleura_metric: Optional[PleuraErrorResult] = None
    lesion_metric: Optional[LesionDetectionResult] = None
    vessel_metric: Optional[VesselConnectivityResult] = None

    def as_dict(self) -> Dict[str, Optional[MetricResult]]:
        return {
            'pleura_metric': self.pleura_metric,
            'lesion_metric': self.lesion_metric,
            'vessel_metric': self.vessel_metric,
        }

    def as_serializable_dict(self) -> Dict[str, Any]:
        serialized: Dict[str, Any] = {}
        for key, value in self.as_dict().items():
            serialized[key] = value.to_serializable(
            ) if value is not None else None
        return serialized


@dataclass
class EvaluationRecord:
    gt_path: Path
    pred_path: Path
    lesion_path: Optional[Path]
    vessels_graph_gt_paths: List[Path]
    vessels_graph_pred_paths: List[Path]
    metrics: EvaluationMetrics
    case_id: str


@dataclass
class ReportContext:
    evaluations: List[EvaluationRecord]
    report_dir: Path
    figures_dir: Path
    markdown_lines: List[str]
    experiment_name: Optional[str]
    generated_at: str
    json_payload: Dict[str, Any]
    clearml_logger: Optional[Any] = None
    include_figures: bool = False
    process_pleura: bool = True
    process_lesions: bool = True
    process_vessels: bool = True


ReportBuilder = Callable[[ReportContext], None]
FieldOrder = Sequence[Tuple[str, str]]


def iter_with_progress(items: Sequence[Any], *, desc: str, enable: bool):
    if enable and len(items) > 1:
        return loop_over(items).show_progress(total=len(items), desc=desc)
    return items


def _ensure_case_dir(record: EvaluationRecord, figures_dir: Path) -> Path:
    series_dir = record.gt_path.parent.parent.name
    case_dir = record.gt_path.parent.name
    target_dir = figures_dir / series_dir / case_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def _write_segmentation_figure(record: EvaluationRecord,
                               context: ReportContext,
                               *,
                               gt: np.ndarray = None,
                               pred: np.ndarray = None,
                               gt_path: Path = None,
                               pred_path: Path = None,
                               filename: str,
                               spacing: Optional[Sequence[float]] = None,
                               pred_transform: Optional[Callable[[
                                   Any], Any]] = None,
                               step_size: int = 2,
                               representation: str = 'mesh',
                               clearml_title: Optional[str] = None,
                               clearml_series: str = 'segmentation',
                               include_only_errors: bool = False) -> Optional[str]:
    gt_img = None
    pred_img = None
    if gt is None and gt_path is not None:
        gt_img = nib.load(str(gt_path))
        gt = np.asanyarray(gt_img.dataobj)
    if pred is None and pred_path is not None:
        pred_img = nib.load(str(pred_path))
        pred = np.asanyarray(pred_img.dataobj)

    if spacing is not None:
        spacing_tuple = tuple(float(s) for s in spacing[:3])
    elif gt_img is not None:
        spacing_tuple = tuple(float(s) for s in gt_img.header.get_zooms()[:3])
    elif pred_img is not None:
        spacing_tuple = tuple(float(s)
                              for s in pred_img.header.get_zooms()[:3])
    else:
        spacing_tuple = (1.0, 1.0, 1.0)
    if pred_transform is not None:
        pred = pred_transform(pred)
    case_dir = _ensure_case_dir(record, context.figures_dir)
    fig_path = case_dir / filename
    figure = make_segmentation_comparison_figure(
        gt, pred, spacing=spacing_tuple, include_only_errors=include_only_errors, step_size=step_size, representation=representation)
    if figure is None:
        warn(f'Failed to build segmentation figure for {record.case_id}')
        return None

    _report_plotly_figure(
        context.clearml_logger,
        title=clearml_title or f'Segmentation ({record.case_id})',
        series=clearml_series,
        figure=figure,
    )

    figure.write_html(fig_path, include_plotlyjs='cdn', full_html=True)
    return fig_path.relative_to(context.report_dir).as_posix()


def _link_case_id(case_id: str, figure_rel_path: Optional[str], *, enable: bool) -> str:
    if enable and figure_rel_path:
        # Use HTML anchor so most markdown renderers open in a browser tab/window.
        safe_href = figure_rel_path
        return f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer">{case_id}</a>'
    return case_id


def _mean_metrics(field_order: FieldOrder, summary_values: Dict[str, List[float]]) -> Dict[str, float]:
    means: Dict[str, float] = {}
    for key, _ in field_order:
        values = summary_values.get(key)
        if values:
            means[key] = fmean(values)
    return means


def _median_metrics(field_order: FieldOrder, summary_values: Dict[str, List[float]]) -> Dict[str, float]:
    medians: Dict[str, float] = {}
    for key, _ in field_order:
        values = summary_values.get(key)
        if values:
            medians[key] = median(values)
    return medians


def _append_mean_row(rows: List[List[str]], field_order: FieldOrder, summary_means: Dict[str, float]) -> None:
    if not summary_means:
        return
    mean_row = ['Mean']
    for key, _ in field_order:
        mean_row.append(_fmt_float(summary_means.get(key)))
    rows.append(mean_row)


def _append_median_row(rows: List[List[str]], field_order: FieldOrder, summary_medians: Dict[str, float]) -> None:
    if not summary_medians:
        return
    median_row = ['Median']
    for key, _ in field_order:
        median_row.append(_fmt_float(summary_medians.get(key)))
    rows.append(median_row)


def _max_metrics(field_order: FieldOrder, summary_values: Dict[str, List[float]]) -> Dict[str, float]:
    maxima: Dict[str, float] = {}
    for key, _ in field_order:
        values = summary_values.get(key)
        if values:
            maxima[key] = max(values)
    return maxima


def _append_max_row(rows: List[List[str]], field_order: FieldOrder, summary_maxima: Dict[str, float]) -> None:
    if not summary_maxima:
        return
    max_row = ['Max']
    for key, _ in field_order:
        max_row.append(_fmt_float(summary_maxima.get(key)))
    rows.append(max_row)


def _clean_metrics_for_json(metrics: EvaluationMetrics) -> Dict[str, Any]:
    return metrics.as_serializable_dict()


def _resolve_clearml_logger(logger: Optional[Any]) -> Optional[Any]:
    if logger is None:
        return None
    if hasattr(logger, 'report_plotly'):
        return logger
    if hasattr(logger, 'get_logger'):
        try:
            resolved = logger.get_logger()
        except Exception as exc:  # pragma: no cover - best-effort logger resolution
            warn(f'Failed to resolve ClearML logger via get_logger(): {exc}')
            return None
        if hasattr(resolved, 'report_plotly'):
            return resolved
    warn('Provided ClearML logger does not expose report_plotly; skipping ClearML reporting.')
    return None


def _report_plotly_figure(logger: Optional[Any], *, title: str, series: str, figure: Optional[go.Figure], iteration: int = 0) -> None:
    if logger is None or figure is None:
        return
    try:
        logger.report_plotly(title=title, series=series,
                             iteration=iteration, figure=figure)
    except Exception as exc:  # pragma: no cover - ClearML reporting is best effort
        warn(f'Failed to report Plotly figure "{title}" to ClearML: {exc}')


def render_report(evaluations: List[EvaluationRecord],
                  dst_directory: StrPath,
                  experiment_name: Optional[str],
                  *,
                  include_figures: bool = False,
                  process_pleura: bool = True,
                  process_lesions: bool = True,
                  process_vessels: bool = True,
                  clearml_logger: Optional[Any] = None) -> Path:
    if not evaluations:
        raise ValueError('No evaluation metrics available to create a report.')

    report_dir = _prepare_report_directory(dst_directory, experiment_name)
    figures_dir = report_dir / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)

    generated_at = datetime.utcnow().replace(microsecond=0).isoformat() + 'Z'
    markdown_lines = _initial_markdown_lines(
        experiment_name, len(evaluations), generated_at)
    cases_payload = [
        {
            'case_id': record.case_id,
            'gt_path': str(record.gt_path),
            'pred_path': str(record.pred_path),
            'lesion_path': str(record.lesion_path) if record.lesion_path else None,
            'vessels_graph_gt_paths': [str(p) for p in record.vessels_graph_gt_paths],
            'vessels_graph_pred_paths': [str(p) for p in record.vessels_graph_pred_paths],
            'metrics': _clean_metrics_for_json(record.metrics),
        }
        for record in evaluations
    ]
    json_payload: Dict[str, Any] = {
        'experiment_name': experiment_name,
        'generated_at': generated_at,
        'case_count': len(evaluations),
        'cases': cases_payload,
        'sections': {},
    }
    context = ReportContext(
        evaluations=evaluations,
        report_dir=report_dir,
        figures_dir=figures_dir,
        markdown_lines=markdown_lines,
        experiment_name=experiment_name,
        generated_at=generated_at,
        json_payload=json_payload,
        clearml_logger=_resolve_clearml_logger(clearml_logger),
        include_figures=include_figures,
        process_pleura=process_pleura,
        process_lesions=process_lesions,
        process_vessels=process_vessels,
    )

    for builder in REPORT_BUILDERS:
        builder(context)

    markdown_path = report_dir / 'report.md'
    markdown_path.write_text(
        '\n'.join(context.markdown_lines), encoding='utf-8')
    # json_path = report_dir / 'report.json'
    # json_path.write_text(json.dumps(
    #     context.json_payload, indent=2), encoding='utf-8')
    return report_dir


def _prepare_report_directory(dst_directory: StrPath, experiment_name: Optional[str]) -> Path:
    base_dir = Path(dst_directory)
    base_dir.mkdir(parents=True, exist_ok=True)

    slug_source = experiment_name or 'report'
    slug = re.sub(r'[^0-9A-Za-z_.-]+', '_', slug_source).strip('_') or 'report'
    report_dir = base_dir / slug

    if report_dir.exists():
        timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        report_dir = base_dir / f'{slug}_{timestamp}'

    report_dir.mkdir(parents=True, exist_ok=True)
    return report_dir


def _initial_markdown_lines(experiment_name: Optional[str], case_count: int, generated_at: str) -> List[str]:
    title = experiment_name or 'Evaluation report'
    return [
        f'# {title}',
        '',
        f'- Generated: {generated_at}',
        f'- Number of evaluated cases: {case_count}',
        '',
    ]


def report_pleura_metric(context: ReportContext) -> None:
    if not context.process_pleura:
        return

    pleura_records: List[List[str]] = []
    summary_values: Dict[str, List[float]] = defaultdict(list)
    per_case_json: List[Dict[str, Any]] = []
    histogram_sources: Dict[str, List[Dict[Any, Any]]] = {
        'fn_hist': [],
        'fp_hist': [],
    }

    field_order: List[Tuple[str, str]] = [
        ('recall', 'Recall'),
        # ('precision', 'Precision'),
        ('fn_median', 'Missed Detection distances - median'),
        ('fn_max', 'Missed Detection distances - max'),
        # ('fn_mean', 'Missed Detection distances - mean'),
        ('fp_median', 'False Detection distances - median'),
        ('fp_max', 'False Detection distances - max'),
        # ('fp_mean', 'False Detection distances - mean'),
    ]

    iterable = iter_with_progress(
        context.evaluations,
        desc='Generating pleura figures',
        enable=context.include_figures,
    )

    for record in iterable:
        pleura_metric = record.metrics.pleura_metric
        if pleura_metric is None:
            continue

        case_id = record.case_id
        row = [case_id]
        metric_values: Dict[str, Optional[float]] = {}

        for key, _ in field_order:
            value = getattr(pleura_metric, key, None)
            row.append(_fmt_float(value))
            float_value = _safe_float(value)
            metric_values[key] = float_value
            if float_value is not None:
                summary_values[key].append(float_value)

        pleura_records.append(row)

        segmentation_path: Optional[str] = None

        histograms_for_case: Dict[str, Dict[Any, Any]] = {}
        for hist_key in histogram_sources:
            hist = getattr(pleura_metric, hist_key, None)
            if isinstance(hist, dict) and hist:
                histogram_copy = dict(hist)
                histogram_sources[hist_key].append(histogram_copy)
                histograms_for_case[hist_key] = histogram_copy

        case_entry: Dict[str, Any] = {
            'case_id': case_id,
            'metrics': metric_values,
        }
        if histograms_for_case:
            case_entry['histograms'] = histograms_for_case

        if context.include_figures and histograms_for_case:
            case_histograms = histograms_for_case.copy()
            fn_fp_hist = _merge_hist_dicts(
                case_histograms.get('fn_hist'),
                case_histograms.get('fp_hist'),
            )
            if fn_fp_hist:
                case_histograms['fn_fp_hist'] = fn_fp_hist
            figure = _pleura_histogram(case_histograms)
            if figure:
                _report_plotly_figure(
                    context.clearml_logger,
                    title=f'Pleura histogram ({case_id})',
                    series='pleura_case',
                    figure=figure,
                )
                case_dir = _ensure_case_dir(record, context.figures_dir)
                figure_path = case_dir / 'pleura_histogram.html'
                figure.write_html(
                    figure_path, include_plotlyjs='cdn', full_html=True)
                relative_path = figure_path.relative_to(context.report_dir)
                case_entry['pleura_figure'] = relative_path.as_posix()

        if context.include_figures or context.clearml_logger:
            try:
                relative_path = _write_segmentation_figure(
                    record,
                    context,
                    gt=pleura_metric.gt,
                    pred=pleura_metric.pred,
                    spacing=pleura_metric.spacing,
                    filename='pleura_segmentation_3d.html',
                    clearml_title=f'Pleura segmentation ({case_id})',
                    clearml_series='pleura_segmentation',
                    include_only_errors=True,
                    representation='sparse',
                )
                segmentation_path = relative_path
                case_entry['segmentation_figure'] = relative_path
            except Exception as exc:  # pragma: no cover - visualization best effort
                warn(
                    f'Failed to create 3D segmentation comparison for {case_id}: {exc}')

        row[0] = _link_case_id(case_id, segmentation_path,
                               enable=context.include_figures)
        per_case_json.append(case_entry)

    if not pleura_records:
        return

    summary_means = _mean_metrics(field_order, summary_values)
    summary_maxima = _max_metrics(field_order, summary_values)
    _append_mean_row(pleura_records, field_order, summary_means)
    _append_max_row(pleura_records, field_order, summary_maxima)

    headers = ['Case ID'] + [label for _, label in field_order]
    context.markdown_lines.append('## Pleura metric')
    context.markdown_lines.append('')
    context.markdown_lines.append('### Per-case metrics')
    context.markdown_lines.append(_markdown_table(headers, pleura_records))
    context.markdown_lines.append('')

    combined_histograms = {
        hist_key: _combine_histograms(hist_list)
        for hist_key, hist_list in histogram_sources.items()
    }

    fn_fp_hist = _merge_hist_dicts(
        combined_histograms.get('fn_hist'),
        combined_histograms.get('fp_hist'),
    )
    if fn_fp_hist:
        combined_histograms['fn_fp_hist'] = fn_fp_hist

    figure = _pleura_histogram(combined_histograms)
    figure_path_str: Optional[str] = None
    _report_plotly_figure(
        context.clearml_logger,
        title='Pleura histograms (combined)',
        series='pleura_overall',
        figure=figure,
    )
    if figure is not None and context.include_figures:
        figure_path = context.figures_dir / 'pleura_fn_fp_f_histogram.html'
        figure.write_html(figure_path, include_plotlyjs='cdn', full_html=True)
        relative_path = figure_path.relative_to(context.report_dir)
        figure_path_str = relative_path.as_posix()

    context.json_payload.setdefault('sections', {})['pleura_metric'] = {
        'per_case_metrics': per_case_json,
        'mean_metrics': summary_means,
        'max_metrics': summary_maxima,
        'combined_histograms': {
            key: value for key, value in combined_histograms.items() if value
        },
        **({'histogram_figure': figure_path_str} if figure_path_str else {}),
    }


def report_lesion_metric(context: ReportContext) -> None:
    if not context.process_lesions:
        return

    lesion_records: List[List[str]] = []
    summary_values: Dict[str, List[float]] = defaultdict(list)
    per_case_json: List[Dict[str, Any]] = []
    total_tp = 0
    total_gt = 0

    field_order: List[Tuple[str, str]] = [
        ('false_detections', 'False Detections'),
        ('recall', 'Recall'),
    ]

    iterable = iter_with_progress(
        context.evaluations,
        desc='Generating lesion figures',
        enable=context.include_figures,
    )

    for record in iterable:
        lesion_metric = record.metrics.lesion_metric
        if lesion_metric is None:
            continue

        case_id = record.case_id
        row = [case_id]
        metric_values: Dict[str, Optional[float]] = {}

        for key, _ in field_order:
            value = getattr(lesion_metric, key, None)
            row.append(_fmt_float(value))
            float_value = _safe_float(value)
            metric_values[key] = float_value
            if float_value is not None:
                summary_values[key].append(float_value)

        if lesion_metric.gt_lesions_evaluated > 0:
            total_tp += lesion_metric.tp
            total_gt += lesion_metric.tp + lesion_metric.fn

        lesion_records.append(row)

        case_entry: Dict[str, Any] = {
            'case_id': case_id,
            'metrics': metric_values,
        }

        lesion_figure_path: Optional[str] = None

        if context.include_figures and record.lesion_path:
            try:
                relative_path = _write_segmentation_figure(
                    record,
                    context,
                    gt_path=record.lesion_path,
                    pred_path=record.pred_path,
                    filename='lesion_segmentation_3d.html',
                    pred_transform=lambda array: array == LESION_CLASS_LABEL,
                    clearml_title=f'Lesion segmentation ({case_id})',
                    clearml_series='lesion_segmentation',
                )
                lesion_figure_path = relative_path
                case_entry['lesion_figure'] = relative_path
            except Exception as exc:  # pragma: no cover
                warn(
                    f'Failed to create 3D lesion segmentation comparison for {case_id}: {exc}')

        row[0] = _link_case_id(case_id, lesion_figure_path,
                               enable=context.include_figures)
        per_case_json.append(case_entry)

    if not lesion_records:
        return

    summary_means = _mean_metrics(field_order, summary_values)
    summary_maxima = _max_metrics(field_order, summary_values)
    _append_mean_row(lesion_records, field_order, summary_means)
    _append_max_row(lesion_records, field_order, summary_maxima)

    headers = ['Case ID'] + [label for _, label in field_order]
    context.markdown_lines.append('## Lesion metric')
    context.markdown_lines.append('')
    global_recall = None if total_gt == 0 else total_tp / float(total_gt)
    context.markdown_lines.append(
        f'- Global recall (lesion cases): {_fmt_float(global_recall)}')
    context.markdown_lines.append('')
    context.markdown_lines.append('### Per-case metrics')
    context.markdown_lines.append(_markdown_table(headers, lesion_records))
    context.markdown_lines.append('')

    context.json_payload.setdefault('sections', {})['lesion_metric'] = {
        'per_case_metrics': per_case_json,
        'mean_metrics': summary_means,
        'max_metrics': summary_maxima,
        'global_recall_lesion_cases': global_recall,
    }


def report_vessel_metric(context: ReportContext) -> None:
    if not context.process_vessels:
        return

    vessel_records: List[List[str]] = []
    summary_values: Dict[str, List[float]] = defaultdict(list)
    per_case_json: List[Dict[str, Any]] = []
    histogram_sources: Dict[str, List[Dict[Any, Any]]] = {
        'fn_radii_hist': [],
        'fp_radii_hist': [],
        'fn_intensity_hist': [],
        'fp_intensity_hist': [],
    }

    field_order: List[Tuple[str, str]] = [
        ('recall', 'Recall'),
        # ('precision', 'Precision'),
        ('fn_max', 'max - missed detection blobs sizes'),
        ('fn_median', 'median - missed detection blobs sizes'),
        # ('fn_mean', 'mean - missed detection blobs sizes'),
        ('fp_max', 'max - false detection blobs sizes'),
        ('fp_median', 'median - false detection blobs sizes'),
        # ('fp_mean', 'mean - false detection blobs sizes'),
    ]

    iterable = iter_with_progress(
        context.evaluations,
        desc='Generating vessel figures',
        enable=len(context.evaluations) > 1,
    )

    for record in iterable:
        vessel_metric = record.metrics.vessel_metric
        if vessel_metric is None:
            continue

        case_id = record.case_id
        row = [case_id]
        metric_values: Dict[str, Optional[float]] = {}

        for key, _ in field_order:
            value = getattr(vessel_metric, key, None)
            row.append(_fmt_float(value))
            float_value = _safe_float(value)
            metric_values[key] = float_value
            if float_value is not None:
                summary_values[key].append(float_value)

        vessel_records.append(row)

        case_entry: Dict[str, Any] = {
            'case_id': case_id,
            'metrics': metric_values,
        }
        histograms_for_case: Dict[str, Dict[Any, Any]] = {}
        for hist_key in histogram_sources:
            hist = getattr(vessel_metric, hist_key, None)
            if isinstance(hist, dict) and hist:
                histogram_copy = dict(hist)
                histogram_sources[hist_key].append(histogram_copy)
                histograms_for_case[hist_key] = histogram_copy
        if histograms_for_case:
            case_entry['histograms'] = histograms_for_case

        segmentation_graph_path: Optional[str] = None
        radii_hist_path: Optional[str] = None
        intensity_hist_path: Optional[str] = None

        if context.include_figures:
            try:
                segmentation_fig = make_vessel_graph_figure(
                    vessel_metric.gt_graph,
                    vessel_metric.pred_graph,
                    vessel_metric.fn_graph,
                    vessel_metric.fp_graph,
                    vessel_metric.gt_lung_trace_points,
                    vessel_metric.gt_vessel_trace_points,
                    vessel_metric.pred_vessel_trace_points,
                )

                if segmentation_fig:
                    _report_plotly_figure(
                        context.clearml_logger,
                        title=f'Vessel segmentation ({case_id})',
                        series='vessel_segmentation',
                        figure=segmentation_fig,
                    )
                    case_dir = _ensure_case_dir(record, context.figures_dir)
                    segmentation_path = case_dir / 'vessel_segmentation_graph.html'
                    segmentation_fig.write_html(
                        segmentation_path, include_plotlyjs='cdn', full_html=True)
                    segmentation_graph_path = segmentation_path.relative_to(
                        context.report_dir).as_posix()
                    case_entry['segmentation_mesh'] = segmentation_graph_path
            except Exception as exc:
                warn(
                    f'Failed to build vessel graph figure for {case_id}: {exc}')

        if context.include_figures and histograms_for_case:
            case_dir = _ensure_case_dir(record, context.figures_dir)
            radii_fig = _vessel_histogram(
                histograms_for_case.get('fn_radii_hist'),
                histograms_for_case.get('fp_radii_hist'),
                title=f'Vessel radii histogram ({case_id})',
                xaxis_title='Radius',
            )
            if radii_fig:
                _report_plotly_figure(
                    context.clearml_logger,
                    title=f'Vessel radii histogram ({case_id})',
                    series='vessel_hist_radii',
                    figure=radii_fig,
                )
                radii_path = case_dir / 'vessel_radii_histogram.html'
                radii_fig.write_html(
                    radii_path, include_plotlyjs='cdn', full_html=True)
                radii_hist_path = radii_path.relative_to(
                    context.report_dir).as_posix()
                case_entry['radii_histogram'] = radii_hist_path

            intensity_fig = _vessel_histogram(
                histograms_for_case.get('fn_intensity_hist'),
                histograms_for_case.get('fp_intensity_hist'),
                title=f'Vessel intensity histogram ({case_id})',
                xaxis_title='Intensity',
            )
            if intensity_fig:
                _report_plotly_figure(
                    context.clearml_logger,
                    title=f'Vessel intensity histogram ({case_id})',
                    series='vessel_hist_intensity',
                    figure=intensity_fig,
                )
                intensity_path = case_dir / 'vessel_intensity_histogram.html'
                intensity_fig.write_html(
                    intensity_path, include_plotlyjs='cdn', full_html=True)
                intensity_hist_path = intensity_path.relative_to(
                    context.report_dir).as_posix()
                case_entry['intensity_histogram'] = intensity_hist_path

        row[0] = _link_case_id(
            case_id, segmentation_graph_path, enable=context.include_figures)
        per_case_json.append(case_entry)

    if not vessel_records:
        return

    summary_means = _mean_metrics(field_order, summary_values)
    summary_maxima = _max_metrics(field_order, summary_values)
    _append_mean_row(vessel_records, field_order, summary_means)
    _append_max_row(vessel_records, field_order, summary_maxima)

    headers = ['Case ID'] + [label for _, label in field_order]
    context.markdown_lines.append('## Vessel metric')
    context.markdown_lines.append('')
    context.markdown_lines.append('### Per-case metrics')
    context.markdown_lines.append(_markdown_table(headers, vessel_records))
    context.markdown_lines.append('')

    combined_histograms = {
        hist_key: _combine_histograms(hist_list)
        for hist_key, hist_list in histogram_sources.items()
    }

    combined_radii_path: Optional[str] = None
    combined_intensity_path: Optional[str] = None
    if context.include_figures:
        radii_fig = _vessel_histogram(
            combined_histograms.get('fn_radii_hist'),
            combined_histograms.get('fp_radii_hist'),
            title='Vessel radii histogram (combined)',
            xaxis_title='Radius',
        )
        if radii_fig:
            _report_plotly_figure(
                context.clearml_logger,
                title='Vessel radii histogram (combined)',
                series='vessel_hist_radii_combined',
                figure=radii_fig,
            )
            radii_path = context.figures_dir / 'vessel_radii_histogram.html'
            radii_fig.write_html(
                radii_path, include_plotlyjs='cdn', full_html=True)
            combined_radii_path = radii_path.relative_to(
                context.report_dir).as_posix()

        intensity_fig = _vessel_histogram(
            combined_histograms.get('fn_intensity_hist'),
            combined_histograms.get('fp_intensity_hist'),
            title='Vessel intensity histogram (combined)',
            xaxis_title='Intensity',
        )
        if intensity_fig:
            _report_plotly_figure(
                context.clearml_logger,
                title='Vessel intensity histogram (combined)',
                series='vessel_hist_intensity_combined',
                figure=intensity_fig,
            )
            intensity_path = context.figures_dir / 'vessel_intensity_histogram.html'
            intensity_fig.write_html(
                intensity_path, include_plotlyjs='cdn', full_html=True)
            combined_intensity_path = intensity_path.relative_to(
                context.report_dir).as_posix()

    if context.include_figures and (combined_radii_path or combined_intensity_path):
        context.markdown_lines.append('### Combined histograms')
        if combined_radii_path:
            context.markdown_lines.append(
                f'- Radii histogram: [radii]({combined_radii_path})')
        if combined_intensity_path:
            context.markdown_lines.append(
                f'- Intensity histogram: [intensity]({combined_intensity_path})')
        context.markdown_lines.append('')

    if context.include_figures:
        histogram_lines: List[str] = []
        for case_entry in per_case_json:
            radii_path = case_entry.get('radii_histogram')
            intensity_path = case_entry.get('intensity_histogram')
            if radii_path or intensity_path:
                links = []
                if radii_path:
                    links.append(f'[radii]({radii_path})')
                if intensity_path:
                    links.append(f'[intensity]({intensity_path})')
                histogram_lines.append(
                    f'- {case_entry["case_id"]}: {", ".join(links)}')
        if histogram_lines:
            context.markdown_lines.append('### Per-case histograms')
            context.markdown_lines.extend(histogram_lines)
            context.markdown_lines.append('')

    vessel_section: Dict[str, Any] = {
        'per_case_metrics': per_case_json,
        'mean_metrics': summary_means,
        'max_metrics': summary_maxima,
    }
    if any(combined_histograms.values()):
        vessel_section['combined_histograms'] = {
            key: value for key, value in combined_histograms.items() if value
        }
    histogram_figures = {
        'radii': combined_radii_path,
        'intensity': combined_intensity_path,
    }
    if any(histogram_figures.values()):
        vessel_section['histogram_figures'] = {
            key: value for key, value in histogram_figures.items() if value
        }
    context.json_payload.setdefault('sections', {})[
        'vessel_metric'] = vessel_section


def _pleura_histogram(combined_histograms: Dict[str, Dict[str, float]]) -> Optional[go.Figure]:
    traces = []
    legend_map = {
        'fn_hist': 'FN',
        'fp_hist': 'FP',
        'f_hist': 'F',
    }

    for hist_key, legend in legend_map.items():
        combined = combined_histograms.get(hist_key)
        if not combined:
            continue
        bins = list(combined.keys())
        counts = _float16_counts(list(combined.values()))
        traces.append(go.Bar(name=legend, x=bins, y=counts, opacity=0.65))

    fn_hist = combined_histograms.get('fn_hist', {})
    fp_hist = combined_histograms.get('fp_hist', {})
    if fn_hist or fp_hist:
        all_bins = sorted(set(fn_hist.keys()) | set(fp_hist.keys()), key=lambda x: float(
            x) if str(x).replace('.', '', 1).isdigit() else x)
        fn_counts = _float16_counts(
            [fn_hist.get(bin_key, 0.0) for bin_key in all_bins])
        fp_counts = _float16_counts(
            [fp_hist.get(bin_key, 0.0) for bin_key in all_bins])
        traces.append(go.Bar(
            name='FN+FP: FN',
            x=all_bins,
            y=fn_counts,
            marker_color='rgba(31, 119, 180, 0.7)',
            opacity=1.0,
            offsetgroup='fnfp',
            legendgroup='fnfp',
            showlegend=True,
        ))
        traces.append(go.Bar(
            name='FN+FP: FP',
            x=all_bins,
            y=fp_counts,
            marker_color='rgba(255, 127, 14, 0.7)',
            opacity=1.0,
            offsetgroup='fnfp',
            base=fn_counts,
            legendgroup='fnfp',
            showlegend=True,
        ))

    if not traces:
        return None

    figure = go.Figure(traces)
    figure.update_layout(
        title='Pleura metric histograms',
        barmode='overlay',
        xaxis_title='Bin',
        yaxis_title='Count',
        legend_title='Metric',
    )
    return figure


def _sorted_hist_bins(bins: Sequence[Any]) -> List[Any]:
    return sorted(bins, key=lambda x: _histogram_sort_key((str(x), 0.0)))


def _vessel_histogram(fn_hist: Optional[Dict[Any, Any]],
                      fp_hist: Optional[Dict[Any, Any]],
                      *,
                      title: str,
                      xaxis_title: str) -> Optional[go.Figure]:
    fn_hist = fn_hist or {}
    fp_hist = fp_hist or {}
    if not fn_hist and not fp_hist:
        return None

    all_bins = _sorted_hist_bins(set(fn_hist.keys()) | set(fp_hist.keys()))
    fn_counts = _float16_counts(
        [float(fn_hist.get(bin_key, 0.0)) for bin_key in all_bins])
    fp_counts = _float16_counts(
        [float(fp_hist.get(bin_key, 0.0)) for bin_key in all_bins])

    figure = go.Figure()
    figure.add_bar(
        name='FN',
        x=all_bins,
        y=fn_counts,
        marker_color='rgba(31, 119, 180, 0.7)',
        opacity=0.7,
    )
    figure.add_bar(
        name='FP',
        x=all_bins,
        y=fp_counts,
        marker_color='rgba(255, 127, 14, 0.7)',
        opacity=0.7,
    )
    figure.update_layout(
        title=title,
        barmode='overlay',
        xaxis_title=xaxis_title,
        yaxis_title='Count',
        legend_title='Type',
    )
    return figure


def _combine_histograms(histograms: List[Dict[Any, Any]]) -> Dict[str, float]:
    combined: Dict[str, float] = {}
    for histogram in histograms:
        for bin_label, count in histogram.items():
            label = str(bin_label)
            combined[label] = combined.get(label, 0.0) + float(count)

    sorted_items = sorted(combined.items(), key=_histogram_sort_key)
    return {label: count for label, count in sorted_items}


def _merge_hist_dicts(*hist_dicts: Optional[Dict[str, float]]) -> Dict[str, float]:
    combined: Dict[str, float] = {}
    for hist in hist_dicts:
        if not hist:
            continue
        for bin_label, count in hist.items():
            combined[bin_label] = combined.get(bin_label, 0.0) + float(count)

    sorted_items = sorted(combined.items(), key=_histogram_sort_key)
    return {label: count for label, count in sorted_items}


def _float16_counts(values: Sequence[float]) -> np.ndarray:
    """Cast histogram counts to float16 when they reach the plotting layer."""
    return np.asarray(values, dtype=np.float16)


def _histogram_sort_key(item: Tuple[str, float]) -> Tuple[int, Any]:
    label, _value = item
    try:
        return (0, float(label))
    except ValueError:
        return (1, label)


def _markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    separator = '| ' + ' | '.join(['---'] * len(headers)) + ' |'
    header_line = '| ' + ' | '.join(headers) + ' |'
    body_lines = ['| ' + ' | '.join(row) + ' |' for row in rows]
    return '\n'.join([header_line, separator, *body_lines])


def _fmt_float(value: Optional[Any], precision: int = 4) -> str:
    if value is None:
        return 'NA'
    try:
        return f'{float(value):.{precision}f}'
    except (TypeError, ValueError):
        return 'NA'


def _safe_float(value: Optional[Any]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


REPORT_BUILDERS: List[ReportBuilder] = [
    report_pleura_metric,
    report_lesion_metric,
    report_vessel_metric,
]


__all__ = [
    'EvaluationMetrics',
    'EvaluationRecord',
    'ReportContext',
    'REPORT_BUILDERS',
    'iter_with_progress',
    'render_report',
]
