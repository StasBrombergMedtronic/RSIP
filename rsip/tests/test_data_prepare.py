import pytest
import torch
import monai.transforms.spatial.array as spatial_array

from rsip.src.data.keys import AFFINE, AIRWAY_SIGNED_EDT_DISTANCE_MAP, CONTEXT_IMG, IMG, PLEURA_SIGNED_EDT_DISTANCE_MAP, TRUE_SEG_INDICES, VESSEL_SIGNED_EDT_DISTANCE_MAP
from rsip.src.data.prepare import (
    _crop_full_scan,
    _select_sampling_segmentation,
    compute_airway_signed_edt_distance_map,
    compute_pleura_edge_distance_map,
    compute_pleura_signed_edt_distance_map,
    compute_vessel_signed_edt_distance_map,
    normalize_spacing,
    normalize_spacing_for_inference,
)


@pytest.mark.parametrize('inference', [False, True])
def test_spacing_precision_is_preserved_through_inverse_and_labels_remain_discrete(monkeypatch, inference):
    original = spatial_array.spatial_resample
    dtypes = []
    def resample(*args, **kwargs):
        dtypes.append(args[6] if len(args) > 6 else kwargs['dtype_pt'])
        return original(*args, **kwargs)
    monkeypatch.setattr(spatial_array, 'spatial_resample', resample)
    shape = (1, 6, 8, 10)
    labels = torch.zeros(shape, dtype=torch.uint8)
    labels[:, 2:5, 2:5, 2:5] = 3
    sample = {IMG: torch.arange(480, dtype=torch.float32).reshape(shape),
              TRUE_SEG_INDICES: labels, AFFINE: torch.eye(4)}
    normalize = normalize_spacing_for_inference if inference else normalize_spacing
    resized, inverse = normalize(sample, (.9, 1.1, 1.3))
    restored_image = inverse(resized[IMG])
    restored_labels = inverse(resized[TRUE_SEG_INDICES], key=TRUE_SEG_INDICES)
    assert restored_image.shape == restored_labels.shape == shape
    assert torch.isfinite(restored_image).all()
    assert set(torch.unique(restored_labels).tolist()) == {0., 3.}
    assert len(dtypes) >= 4
    assert set(dtypes) == {torch.float32 if inference else torch.float64}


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


def test_compute_pleura_signed_edt_distance_map_uses_lung_or_pleura_label():
    true_seg = torch.zeros(1, 5, 5, 5, dtype=torch.int16)
    true_seg[:, 2, 2, 2] = 1

    result = compute_pleura_signed_edt_distance_map(
        true_seg,
        ["lung_tissue_seg.nii.gz"],
        lower_cap=-4.0,
    )

    assert result[0, 2, 2, 2].item() > 0.0
    assert result[0, 1, 2, 2].item() == pytest.approx(-1.0)
    assert result.min().item() >= -4.0


def test_compute_signed_edt_distance_map_uses_affine_voxel_spacing():
    true_seg = torch.zeros(1, 5, 5, 5, dtype=torch.int16)
    true_seg[:, 2, 2, 2] = 1
    affine = torch.diag(torch.tensor([2.0, 3.0, 4.0, 1.0]))

    result = compute_airway_signed_edt_distance_map(
        true_seg,
        ["AirwaysSegmentation.nii.gz"],
        lower_cap=-10.0,
        affine=affine,
    )

    assert result[0, 2, 2, 2].item() == pytest.approx(2.0)
    assert result[0, 1, 2, 2].item() == pytest.approx(-2.0)
    assert result[0, 2, 1, 2].item() == pytest.approx(-3.0)
    assert result[0, 2, 2, 1].item() == pytest.approx(-4.0)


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
        PLEURA_SIGNED_EDT_DISTANCE_MAP: torch.ones(1, 3, 3, 3),
        AIRWAY_SIGNED_EDT_DISTANCE_MAP: torch.ones(1, 3, 3, 3),
        VESSEL_SIGNED_EDT_DISTANCE_MAP: torch.ones(1, 3, 3, 3),
        AFFINE: torch.eye(4),
    }

    result = _crop_full_scan(
        sample,
        center=(0, 0, 0),
        patch_size=(5, 5, 5),
        pleura_signed_edt_pad_value=-5.0,
        airway_signed_edt_pad_value=-7.0,
        vessel_signed_edt_pad_value=-9.0,
    )

    assert result[PLEURA_SIGNED_EDT_DISTANCE_MAP].shape == (1, 5, 5, 5)
    assert result[PLEURA_SIGNED_EDT_DISTANCE_MAP].min().item() == -5.0
    assert result[AIRWAY_SIGNED_EDT_DISTANCE_MAP].shape == (1, 5, 5, 5)
    assert result[AIRWAY_SIGNED_EDT_DISTANCE_MAP].min().item() == -7.0
    assert result[VESSEL_SIGNED_EDT_DISTANCE_MAP].min().item() == -9.0
    assert result[TRUE_SEG_INDICES].min().item() == 0


def test_crop_full_scan_adds_downsampled_context_patch_at_same_center():
    img = torch.arange(4 * 4 * 4, dtype=torch.float32).reshape(1, 4, 4, 4)
    sample = {
        IMG: img,
        TRUE_SEG_INDICES: torch.zeros(1, 4, 4, 4, dtype=torch.int16),
        AFFINE: torch.eye(4),
    }

    result = _crop_full_scan(
        sample,
        center=(2, 2, 2),
        patch_size=(2, 2, 2),
        context_patch_scale=(2.0, 2.0, 2.0),
    )

    expected_context = torch.nn.functional.interpolate(
        img.unsqueeze(0),
        size=(2, 2, 2),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)

    assert result[CONTEXT_IMG].shape == (1, 2, 2, 2)
    assert torch.allclose(result[CONTEXT_IMG], expected_context)
    assert result[IMG].shape == (1, 2, 2, 2)


def test_crop_full_scan_context_patch_uses_air_padding_near_scan_edge():
    sample = {
        IMG: torch.zeros(1, 3, 3, 3),
        TRUE_SEG_INDICES: torch.zeros(1, 3, 3, 3, dtype=torch.int16),
        AFFINE: torch.eye(4),
    }

    result = _crop_full_scan(
        sample,
        center=(0, 0, 0),
        patch_size=(2, 2, 2),
        context_patch_scale=(2.0, 2.0, 2.0),
    )

    assert result[CONTEXT_IMG].shape == (1, 2, 2, 2)
    assert result[CONTEXT_IMG].min().item() < -100.0
