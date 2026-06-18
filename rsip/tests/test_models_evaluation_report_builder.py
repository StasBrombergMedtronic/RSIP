from pathlib import Path
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go

from rsip.src.models.evaluation import report_bulider as report_builder
from rsip.src.models.evaluation.report_bulider import EvaluationMetrics, EvaluationRecord, ReportContext


def _make_context(tmp_path: Path) -> ReportContext:
    case_dir = tmp_path / "series_001" / "case_001"
    report_dir = tmp_path / "report"
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True)

    pleura_metric = SimpleNamespace(
        recall=0.5,
        fn_median=1.0,
        fn_max=2.0,
        fp_median=3.0,
        fp_max=4.0,
        fn_hist={},
        fp_hist={},
        gt=np.zeros((2, 2, 2), dtype=bool),
        pred=np.zeros((2, 2, 2), dtype=bool),
        spacing=(1.0, 1.0, 1.0),
    )
    lesion_metric = SimpleNamespace(
        false_detections=1,
        recall=0.5,
        gt_lesions_evaluated=1,
        tp=1,
        fn=0,
    )
    record = EvaluationRecord(
        gt_path=case_dir / "pleura.nii.gz",
        pred_path=case_dir / "pred.nii.gz",
        lesion_path=case_dir / "lesions.nii.gz",
        vessels_graph_gt_paths=[],
        vessels_graph_pred_paths=[],
        metrics=EvaluationMetrics(
            pleura_metric=pleura_metric,
            lesion_metric=lesion_metric,
        ),
        case_id="case_001",
    )
    return ReportContext(
        evaluations=[record],
        report_dir=report_dir,
        figures_dir=figures_dir,
        markdown_lines=[],
        experiment_name="exp",
        generated_at="2026-05-20T00:00:00Z",
        json_payload={"sections": {}},
        clearml_logger=None,
        include_figures=True,
        process_pleura=True,
        process_lesions=True,
        process_vessels=False,
    )


def test_resolve_clearml_logger_warns_when_get_logger_raises(monkeypatch):
    warnings = []

    class BrokenLogger:
        def get_logger(self):
            raise RuntimeError("resolve failed")

    monkeypatch.setattr(report_builder, "warn", warnings.append)

    assert report_builder._resolve_clearml_logger(BrokenLogger()) is None
    assert warnings == ["Failed to resolve ClearML logger via get_logger(): resolve failed"]


def test_report_plotly_figure_warns_when_reporting_fails(monkeypatch):
    warnings = []

    class BrokenLogger:
        def report_plotly(self, **_kwargs):
            raise RuntimeError("report failed")

    monkeypatch.setattr(report_builder, "warn", warnings.append)

    report_builder._report_plotly_figure(
        BrokenLogger(),
        title="Demo",
        series="series",
        figure=go.Figure(),
    )

    assert warnings == ['Failed to report Plotly figure "Demo" to ClearML: report failed']


def test_report_pleura_metric_warns_when_visualization_generation_fails(monkeypatch, tmp_path: Path):
    warnings = []
    context = _make_context(tmp_path)

    monkeypatch.setattr(report_builder, "warn", warnings.append)
    monkeypatch.setattr(report_builder, "_pleura_histogram", lambda _hist: None)
    monkeypatch.setattr(
        report_builder,
        "_write_segmentation_figure",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("viz failed")),
    )

    report_builder.report_pleura_metric(context)

    assert warnings == ["Failed to create 3D segmentation comparison for case_001: viz failed"]


def test_report_lesion_metric_warns_when_visualization_generation_fails(monkeypatch, tmp_path: Path):
    warnings = []
    context = _make_context(tmp_path)

    monkeypatch.setattr(report_builder, "warn", warnings.append)
    monkeypatch.setattr(
        report_builder,
        "_write_segmentation_figure",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("viz failed")),
    )

    report_builder.report_lesion_metric(context)

    assert warnings == ["Failed to create 3D lesion segmentation comparison for case_001: viz failed"]