from pathlib import Path

import numpy as np
import pytest
import torch

from deprecated import evaluate as evaluate_script
from deprecated.metrics_eytan.metrics import LesionDetectionMetric
from deprecated.metrics_eytan.metrics.lesion_detection_metric import LESION_CLASS_LABEL
from rsip.src.utils import nrrd_io
from rsip.src.utils.pytorch.metrics import (
    REDUCTION_NONE,
    compute_dice,
    compute_foreground_metrics,
    compute_masked_dice,
)


def test_compute_masked_dice_is_one_for_perfect_overlap():
    y_pred = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    y_true = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    mask = torch.ones_like(y_pred)

    result = compute_masked_dice(y_pred, y_true, mask)

    assert torch.isclose(result, torch.tensor(1.0))


def test_compute_masked_dice_is_near_zero_for_no_overlap():
    y_pred = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.float32)
    y_true = torch.tensor([[[0, 1], [0, 0]]], dtype=torch.float32)
    mask = torch.ones_like(y_pred)

    result = compute_masked_dice(y_pred, y_true, mask)

    assert result < 1e-4


def test_compute_masked_dice_ignores_values_outside_mask():
    y_pred = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.float32)
    y_true = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
    mask = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.float32)

    result = compute_masked_dice(y_pred, y_true, mask)

    assert torch.isclose(result, torch.tensor(1.0))


def test_compute_dice_returns_one_for_identical_binary_inputs():
    y_pred = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)
    y_true = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)

    result = compute_dice(y_pred, y_true, num_classes=2)

    assert result == 1.0


def test_compute_dice_reduction_none_returns_tensor():
    y_pred = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)
    y_true = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)

    result = compute_dice(y_pred, y_true, num_classes=2, reduction=REDUCTION_NONE)

    assert isinstance(result, torch.Tensor)
    assert torch.allclose(result, torch.ones_like(result))


def test_compute_dice_rejects_unknown_reduction():
    y_pred = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)
    y_true = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.float32)

    with pytest.raises(ValueError, match="Unknown reduction mode"):
        compute_dice(y_pred, y_true, num_classes=2, reduction="invalid")



def test_compute_foreground_metrics_reports_precision_recall_f2_and_ratio():
    y_pred = torch.tensor([[[[1, 1, 0, 0]]]], dtype=torch.int64)
    y_true = torch.tensor([[[[1, 0, 1, 0]]]], dtype=torch.int64)

    metrics = compute_foreground_metrics(y_pred, y_true)

    assert torch.isclose(metrics['precision'], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(metrics['recall'], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(metrics['dice'], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(metrics['f2'], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(metrics['pred_foreground_ratio'], torch.tensor(0.5), atol=1e-6)


def test_compute_foreground_metrics_empty_empty_returns_finite_perfect_scores():
    y_pred = torch.zeros(1, 1, 2, 2, dtype=torch.int64)
    y_true = torch.zeros_like(y_pred)

    metrics = compute_foreground_metrics(y_pred, y_true)

    assert metrics['precision'].item() == 1.0
    assert metrics['recall'].item() == 1.0
    assert metrics['dice'].item() == 1.0
    assert metrics['f2'].item() == 1.0
    assert metrics['pred_foreground_ratio'].item() == 0.0


def test_lesion_detection_metric_uses_shared_eligibility_filter():
    gt = np.zeros((24, 24, 24), dtype=np.uint8)
    gt[2:6, 2:6, 2:6] = 1
    gt[10:18, 10:11, 10:11] = 1

    pred = np.zeros_like(gt)
    pred[2:6, 2:6, 2:6] = LESION_CLASS_LABEL
    pred[10:18, 10:11, 10:11] = LESION_CLASS_LABEL

    result = LesionDetectionMetric().evaluate(pred, gt, spacing=(1.0, 1.0, 1.0))

    assert result.gt_lesions_total == 2
    assert result.gt_lesions_evaluated == 1
    assert result.pred_lesions_total == 2
    assert result.pred_lesions_evaluated == 1
    assert result.tp == 1
    assert result.fn == 0
    assert result.fp == 0


def test_lesion_detection_metric_excludes_predicted_components_overlapping_ignore_mask():
    gt = np.zeros((24, 24, 24), dtype=np.uint8)
    pred = np.zeros_like(gt)
    pred[4:10, 4:10, 4:10] = LESION_CLASS_LABEL

    ignore_mask = np.zeros_like(gt, dtype=bool)
    ignore_mask[6:8, 6:8, 6:8] = True

    result = LesionDetectionMetric().evaluate(
        pred,
        gt,
        spacing=(1.0, 1.0, 1.0),
        ignore_pred_mask=ignore_mask,
    )

    assert result.pred_lesions_total == 0
    assert result.pred_lesions_evaluated == 0
    assert result.tp == 0
    assert result.fn == 0
    assert result.fp == 0
    assert result.false_detections == 0


def test_evaluate_single_gt_pred_pair_forwards_maybe_overlap_mask(monkeypatch, tmp_path):
    case_dir = tmp_path / 'case_001'
    case_dir.mkdir()
    lesion_gt_path = case_dir / 'lesions_seg.nii.gz'
    pred_path = case_dir / 'pred.nii.gz'
    overlap_path = case_dir / evaluate_script.OVERLAP_SEG_NRRD_NAME
    lesion_gt_path.touch()
    pred_path.touch()
    overlap_path.touch()

    lesion_gt = np.zeros((12, 12, 12), dtype=np.uint8)
    pred = np.zeros_like(lesion_gt)
    maybe_mask = np.zeros_like(lesion_gt, dtype=np.uint8)
    maybe_mask[4:8, 4:8, 4:8] = 1

    def fake_load_nifti_np(path, IAL_orientation=True):
        if Path(path) == lesion_gt_path:
            return lesion_gt, None, None
        if Path(path) == pred_path:
            return pred, None, None
        raise AssertionError(f'unexpected NIfTI load: {path}')

    captured: dict[str, np.ndarray | tuple[float, float, float] | None] = {}

    class DummyMetric:
        def evaluate(self, pred, gt, *, spacing=None, ignore_pred_mask=None):
            captured['spacing'] = spacing
            captured['ignore_pred_mask'] = ignore_pred_mask
            return 'metric-result'

    monkeypatch.setattr(evaluate_script, 'load_nifti_np', fake_load_nifti_np)
    monkeypatch.setattr(
        evaluate_script,
        'load_segmentation_nrrd_mask',
        lambda path, **kwargs: (maybe_mask, np.eye(4, dtype=np.float64)),
    )
    monkeypatch.setattr(evaluate_script, 'LesionDetectionMetric', DummyMetric)

    result = evaluate_script.evaluate_single_gt_pred_pair(
        pleura_gt_path=None,
        lesion_gt_path=lesion_gt_path,
        vessels_graph_gt_paths=[],
        vessels_graph_pred_paths=[],
        vessel_seg_gt_path=None,
        airway_gt_path=None,
        pred_path=pred_path,
        process_pleura=False,
        process_lesions=True,
        process_vessels=False,
    )

    assert result.lesion_metric == 'metric-result'
    assert captured['spacing'] is None
    assert isinstance(captured['ignore_pred_mask'], np.ndarray)
    assert np.array_equal(captured['ignore_pred_mask'], maybe_mask.astype(bool))


def test_evaluate_single_gt_pred_pair_warns_and_continues_when_scan_load_fails(monkeypatch, tmp_path):
    pleura_gt_path = tmp_path / 'pleura.nii.gz'
    pred_path = tmp_path / 'pred.nii.gz'
    scan_path = tmp_path / 'CT.nii.gz'
    pleura_gt_path.touch()
    pred_path.touch()
    scan_path.touch()

    pleura_gt = np.ones((8, 8, 8), dtype=np.uint8)
    pred = np.zeros_like(pleura_gt)
    warnings: list[str] = []
    captured: dict[str, object] = {}

    def fake_load_nifti_np(path, IAL_orientation=True):
        current_path = Path(path)
        if current_path == pleura_gt_path:
            return pleura_gt, None, None
        if current_path == pred_path:
            return pred, None, None
        if current_path == scan_path:
            raise RuntimeError('corrupt CT')
        raise AssertionError(f'unexpected NIfTI load: {path}')

    class DummyMetric:
        def evaluate(self, **kwargs):
            captured.update(kwargs)
            return 'vessel-metric'

    monkeypatch.setattr(evaluate_script, 'load_nifti_np', fake_load_nifti_np)
    monkeypatch.setattr(evaluate_script, 'VesselConnectivityMetric', DummyMetric)
    monkeypatch.setattr(evaluate_script, 'warn', warnings.append)

    result = evaluate_script.evaluate_single_gt_pred_pair(
        pleura_gt_path=pleura_gt_path,
        lesion_gt_path=None,
        vessels_graph_gt_paths=[tmp_path / 'gt.graph'],
        vessels_graph_pred_paths=[tmp_path / 'pred.graph'],
        vessel_seg_gt_path=None,
        airway_gt_path=None,
        pred_path=pred_path,
        scan_path=scan_path,
        process_pleura=False,
        process_lesions=False,
        process_vessels=True,
    )

    assert result.vessel_metric == 'vessel-metric'
    assert captured['scan_volume'] is None
    assert warnings == [
        f'Failed to load CT scan for vessel intensity histogram from {scan_path}: corrupt CT'
    ]


def test_load_segmentation_nrrd_mask_returns_empty_mask_when_included_segments_missing(monkeypatch, tmp_path):
    nrrd_path = tmp_path / 'lesions_overlap.seg.nrrd'
    nrrd_path.touch()
    segmentation = np.ones((5, 6, 7), dtype=np.uint8)

    monkeypatch.setattr(nrrd_io, 'read_nrrd', lambda path: (segmentation, {}))
    monkeypatch.setattr(nrrd_io, 'nrrd_affine_to_ras', lambda header: np.eye(4, dtype=np.float64))

    mask, _ = nrrd_io.load_segmentation_nrrd_mask(
        nrrd_path,
        included_name_fragments=('maybe',),
        target_axcodes=None,
    )

    assert mask.shape == segmentation.shape
    assert not np.any(mask)
