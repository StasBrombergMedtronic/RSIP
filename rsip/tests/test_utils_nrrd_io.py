from pathlib import Path

import numpy as np
import pytest

from rsip.src.utils import nrrd_io
from rsip.src.utils.nrrd_io import (
    NrrdSegment,
    _space_affine_to_ras,
    collapse_segmentation_to_mask,
    extract_segment_mask,
    extract_segment_mask_by_value,
    load_segmentation_nrrd_mask,
    merge_segment_masks,
    nrrd_affine_to_ras,
    parse_segment_definitions,
    read_nrrd,
    reorient_array,
)


def test_read_nrrd_normalizes_payload_and_requires_dependency(monkeypatch, tmp_path: Path):
    path = tmp_path / "seg.nrrd"
    data = [[1, 0], [0, 2]]
    header = {"space": "right-anterior-superior"}

    monkeypatch.setattr(nrrd_io.nrrd, "read", lambda filename: (data, header))

    array, normalized_header = read_nrrd(path)

    assert np.array_equal(array, np.asarray(data))
    assert normalized_header == header

    monkeypatch.setattr(nrrd_io, "nrrd", None)
    with pytest.raises(ImportError, match="requires the 'nrrd' package"):
        read_nrrd(path)


def test_parse_segment_definitions_sorts_and_defaults_fields():
    header = {
        "Segment2_Name": "lesion-b",
        "Segment0_Name": "lesion-a",
        "Segment2_LabelValue": "9",
        "Segment2_Layer": "3",
        "not_a_segment": "ignored",
    }

    segments = parse_segment_definitions(header)

    assert segments == [
        NrrdSegment(0, "Segment0", "lesion-a", 1, 0),
        NrrdSegment(2, "Segment2", "lesion-b", 9, 3),
    ]


def test_extract_segment_mask_supports_3d_and_4d_layouts():
    seg3d = np.array([[[0, 2], [3, 0]]])
    segment = NrrdSegment(0, "Segment0", "target", 2, 0)

    assert np.array_equal(extract_segment_mask(seg3d, {}, segment), seg3d == 2)

    seg4d_list_first = np.zeros((2, 2, 2, 2), dtype=np.uint8)
    seg4d_list_first[1, 0, 0, 0] = 7
    assert extract_segment_mask_by_value(
        seg4d_list_first,
        [{"kinds": ["list", "domain", "domain", "domain"]}],
        label_value=[7],
        layer=[1],
    )[0, 0, 0]

    seg4d_list_last = np.zeros((4, 2, 2, 2), dtype=np.uint8)
    seg4d_list_last[0, 0, 0, 1] = 5
    assert extract_segment_mask_by_value(
        seg4d_list_last,
        [{"kinds": ["domain", "domain", "domain", "list"]}],
        label_value=[5],
        layer=[1],
    )[0, 0, 0]
    with pytest.raises(ValueError, match="3D or 4D"):
        extract_segment_mask_by_value(
            np.zeros((2, 2)), [{}], label_value=[1], layer=[0])


def test_merge_and_collapse_segmentation_masks_cover_supported_shapes():
    seg3d = np.array([[[0, 1], [2, 0]]], dtype=np.uint8)
    segments = [
        NrrdSegment(0, "Segment0", "a", 1, 0),
        NrrdSegment(1, "Segment1", "b", 2, 1),
    ]

    # merge_segment_masks returns a boolean mask combining the given segments
    expected_merged_3d = np.array([[[False, True], [True, False]]], dtype=bool)
    assert np.array_equal(merge_segment_masks(
        seg3d, {}, segments), expected_merged_3d)
    assert np.array_equal(collapse_segmentation_to_mask(seg3d, {}), seg3d > 0)

    seg4d = np.zeros((2, 1, 2, 2), dtype=np.uint8)
    seg4d[0, 0, 0, 0] = 1
    seg4d[1, 0, 1, 1] = 2
    # merge_segment_masks for 4D with segments having label values 1 and 2 should combine layers
    expected_merged_4d = np.array([[[True, False], [False, True]]], dtype=bool)

    assert np.array_equal(
        merge_segment_masks(seg4d, {"kinds": ["list"]}, segments),
        expected_merged_4d,
    )
    # collapse_segmentation_to_mask should return boolean mask of any non-zero values
    expected_collapsed_4d = np.array(
        [[[True, False], [False, True]]], dtype=bool)
    assert np.array_equal(collapse_segmentation_to_mask(
        seg4d, {"kinds": ["list"]}), expected_collapsed_4d)

    seg4d_last = np.zeros((3, 2, 2, 2), dtype=np.uint8)
    seg4d_last[0, 0, 0, 0] = 1
    seg4d_last[2, 1, 1, 1] = 1
    expected_last = np.zeros((3, 2, 2), dtype=bool)
    expected_last[0, 0, 0] = True
    expected_last[2, 1, 1] = True
    assert np.array_equal(
        collapse_segmentation_to_mask(
            seg4d_last, {"kinds": ["domain", "domain", "domain", "list"]}),
        expected_last,
    )

    with pytest.raises(ValueError, match="3D or 4D"):
        merge_segment_masks(np.zeros((2, 2)), {}, segments)
    with pytest.raises(ValueError, match="3D or 4D"):
        collapse_segmentation_to_mask(np.zeros((2, 2)), {})


def test_load_segmentation_nrrd_mask_filters_segments_and_reorients(monkeypatch, tmp_path: Path):
    segmentation = np.zeros((2, 2, 2), dtype=np.uint8)
    segmentation[0, 0, 0] = 1
    segmentation[1, 1, 1] = 2
    header = {
        "Segment0_Name": "keep-me",
        "Segment0_LabelValue": 1,
        "Segment1_Name": "exclude-me",
        "Segment1_LabelValue": 2,
    }

    monkeypatch.setattr(nrrd_io, "read_nrrd",
                        lambda path: (segmentation, header))
    monkeypatch.setattr(nrrd_io, "nrrd_affine_to_ras", lambda hdr: np.eye(4))

    calls = {}

    def fake_reorient(array, affine, target_axcodes):
        calls["target_axcodes"] = target_axcodes
        return np.flip(array, axis=0), affine * 2

    monkeypatch.setattr(nrrd_io, "reorient_array", fake_reorient)

    mask, affine = load_segmentation_nrrd_mask(
        tmp_path / "seg.nrrd",
        excluded_name_fragments=("exclude",),
        target_axcodes=("R", "A", "S"),
    )

    assert mask.dtype == np.uint8
    assert mask.sum() == 1
    assert calls["target_axcodes"] == ("R", "A", "S")
    assert np.array_equal(affine, np.eye(4) * 2)


def test_load_segmentation_nrrd_mask_uses_collapse_and_requires_affine(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(nrrd_io, "read_nrrd", lambda path: (
        np.ones((1, 1, 1), dtype=np.uint8), {}))
    monkeypatch.setattr(nrrd_io, "nrrd_affine_to_ras", lambda header: None)

    with pytest.raises(ValueError, match="Could not infer affine"):
        load_segmentation_nrrd_mask(tmp_path / "seg.nrrd", target_axcodes=None)

    monkeypatch.setattr(nrrd_io, "nrrd_affine_to_ras",
                        lambda header: np.eye(4))
    mask, affine = load_segmentation_nrrd_mask(
        tmp_path / "seg.nrrd", target_axcodes=None)

    assert mask.shape == (1, 1, 1)
    assert mask[0, 0, 0] == 1
    assert np.array_equal(affine, np.eye(4))


def test_reorient_array_and_nrrd_affine_to_ras_paths():
    array = np.arange(8).reshape(2, 2, 2)
    affine = np.diag([1.0, 2.0, 3.0, 1.0])

    reoriented, new_affine = reorient_array(array, affine, ("R", "A", "S"))

    assert reoriented.shape == array.shape
    assert new_affine.shape == (4, 4)

    header = {
        "space directions": [
            "none",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 2.0, 0.0]),
            np.array([0.0, 0.0, 3.0]),
        ],
        "space origin": [10.0, 20.0, 30.0],
        "kinds": ["list", "domain", "domain", "domain"],
        "space": "left-posterior-inferior",
    }
    ras_affine = nrrd_affine_to_ras(header)

    assert np.array_equal(np.diag(ras_affine)[:3], [-1.0, -2.0, -3.0])
    assert np.array_equal(ras_affine[:3, 3], [-10.0, -20.0, -30.0])

    fallback = nrrd_affine_to_ras(
        {
            "space directions": np.eye(3),
            "space origin": [1.0, 2.0, 3.0],
            "kinds": ["list", "list", "list"],
            "space": "right-anterior-superior",
        }
    )
    expected = np.eye(4)
    expected[:3, 3] = [1.0, 2.0, 3.0]
    assert np.array_equal(fallback, expected)


def test_nrrd_affine_to_ras_invalid_headers_and_space_transform_defaults():
    assert nrrd_affine_to_ras({}) is None
    assert nrrd_affine_to_ras(
        {"space directions": ["bad"], "space origin": [0, 0, 0]}) is None
    assert nrrd_affine_to_ras({"space directions": np.ones(
        (2, 2)), "space origin": [0, 0, 0]}) is None

    assert np.array_equal(_space_affine_to_ras(None), np.eye(4))
    assert np.array_equal(_space_affine_to_ras("right-anterior"), np.eye(4))
