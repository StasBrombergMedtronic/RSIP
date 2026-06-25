import torch

from rsip.src.data.keys import AFFINE, AIRWAY_SIGNED_EDT_DISTANCE_MAP, IMG, TRUE_SEG_INDICES, VESSEL_SIGNED_EDT_DISTANCE_MAP
from rsip.src.data.prepare import (
    _crop_full_scan,
    _select_sampling_segmentation,
    compute_airway_signed_edt_distance_map,
    compute_pleura_edge_distance_map,
    compute_vessel_signed_edt_distance_map,
)


def test_compute_pleura_edge_distance_map_empty_pleura_returns_zero_map():
    true_seg = torch.zeros(1, 4, 4, 4, dtype=torch.int16)

    result = compute_pleura_edge_distance_map(true_seg)

    assert result.shape == true_seg.shape
    assert result.dtype == torch.float32
    assert torch.count_nonzero(result) == 0


def test_compute_pleura_edge_distance_map_tracks_curved_gt_edge_distance():
    true_seg = torch.zeros(1, 7, 7, 7, dtype=torch.int16)
    true_seg[:, 1:6, 1:6, 1:6] = 1
    true_seg[:, 3, 3, 3] = 1

    result = compute_pleura_edge_distance_map(true_seg)

    assert result[0, 0, 0, 0].item() == 0.0
    assert result[0, 1, 3, 3].item() == 0.0
    assert result[0, 2, 3, 3].item() == 1.0
    assert result[0, 3, 3, 3].item() == 2.0



def test_compute_airway_signed_edt_distance_map_uses_positive_airway_negative_capped_background():
    true_seg = torch.zeros(1, 7, 7, 7, dtype=torch.int16)
    true_seg[:, 2:5, 2:5, 2:5] = 2

    result = compute_airway_signed_edt_distance_map(
        true_seg,
        ["vessels_seg.nii.gz", "AirwaysSegmentation.nii.gz"],
        lower_cap=-2.0,
    )

    assert result.shape == true_seg.shape
    assert result.dtype == torch.float32
    assert result[0, 3, 3, 3].item() > 0.0
    assert result[0, 1, 3, 3].item() == -1.0
    assert result[0, 0, 0, 0].item() == -2.0
    assert result.min().item() >= -2.0


def test_compute_signed_edt_distance_map_missing_target_returns_lower_cap():
    true_seg = torch.zeros(1, 5, 5, 5, dtype=torch.int16)

    result = compute_vessel_signed_edt_distance_map(
        true_seg,
        ["AirwaysSegmentation.nii.gz"],
        lower_cap=-3.0,
    )

    assert torch.equal(result, torch.full_like(result, -3.0))


def test_select_sampling_segmentation_respects_configured_source(monkeypatch):
    true_seg = torch.ones(1, 3, 3, 3, dtype=torch.int16)
    skeleton = torch.zeros_like(true_seg)
    skeleton[:, 1, 1, 1] = 1

    def fake_skeletonize(seg):
        assert seg is true_seg
        return skeleton

    monkeypatch.setattr(
        "rsip.src.data.prepare._skeletonize_sampling_segmentation",
        fake_skeletonize,
    )

    assert _select_sampling_segmentation(true_seg, "segmentation") is true_seg
    assert torch.equal(_select_sampling_segmentation(true_seg, "skeleton"), skeleton)


def test_crop_full_scan_pads_signed_edt_maps_with_lower_caps():
    sample = {
        IMG: torch.zeros(1, 3, 3, 3),
        TRUE_SEG_INDICES: torch.ones(1, 3, 3, 3, dtype=torch.int16),
        AIRWAY_SIGNED_EDT_DISTANCE_MAP: torch.ones(1, 3, 3, 3),
        VESSEL_SIGNED_EDT_DISTANCE_MAP: torch.ones(1, 3, 3, 3),
        AFFINE: torch.eye(4),
    }

    result = _crop_full_scan(
        sample,
        center=(0, 0, 0),
        patch_size=(5, 5, 5),
        airway_signed_edt_pad_value=-7.0,
        vessel_signed_edt_pad_value=-9.0,
    )

    assert result[AIRWAY_SIGNED_EDT_DISTANCE_MAP].shape == (1, 5, 5, 5)
    assert result[AIRWAY_SIGNED_EDT_DISTANCE_MAP].min().item() == -7.0
    assert result[VESSEL_SIGNED_EDT_DISTANCE_MAP].min().item() == -9.0
    assert result[TRUE_SEG_INDICES].min().item() == 0
