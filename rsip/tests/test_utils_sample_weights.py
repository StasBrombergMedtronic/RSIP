import json
from pathlib import Path

import pytest

from rsip.src.utils.sample_weights_utils import (
    build_weight_vector,
    default_case_weights,
    is_zero_weight_vector,
    normalize_case_id,
    normalize_header,
    parse_case_weight_csv,
    status_column_for_label,
    status_to_weight,
    write_case_weight_mapping,
)


def test_normalize_header_strips_case_and_trailing_colon():
    assert normalize_header(" Case: ") == "case"


def test_normalize_case_id_strips_and_lowercases():
    assert normalize_case_id("  CASE_001 ") == "case_001"


def test_status_column_for_label_routes_by_label_type():
    assert status_column_for_label("vessel_seg.nii.gz") == "nas - vessels"
    assert status_column_for_label("airway_tree.nii.gz") == "nas - aw"
    assert status_column_for_label("lesion_mask.nii.gz") == "nas - nodules 3"
    assert status_column_for_label("pleura_mask.nii.gz") == "nas - pleura"


def test_status_to_weight_maps_true_and_fallback_values():
    assert status_to_weight("TRUE", min_weight=0.2) == 1.0
    assert status_to_weight("false", min_weight=0.2) == 0.2
    assert status_to_weight("", min_weight=0.2) == 0.2


def test_build_weight_vector_uses_status_columns_and_background_average():
    row = {
        "nas - vessels": "TRUE",
        "nas - aw": "FALSE",
        "nas - nodules 3": "TRUE",
    }
    segmentation_fnames = ["vessel_seg.nii.gz", "airway_seg.nii.gz", "lesion_seg.nii.gz"]

    assert build_weight_vector(row, segmentation_fnames, min_weight=0.1) == pytest.approx([0.7, 1.0, 0.1, 1.0])


def test_build_weight_vector_uses_min_weight_for_missing_columns():
    row = {"nas - vessels": "TRUE"}
    segmentation_fnames = ["vessel_seg.nii.gz", "pleura_seg.nii.gz"]

    assert build_weight_vector(row, segmentation_fnames, min_weight=0.25) == pytest.approx([0.625, 1.0, 0.25])


def test_default_case_weights_handles_empty_and_non_empty_inputs():
    assert default_case_weights(["a", "b"], 0.3) == [0.3, 0.3, 0.3]
    assert default_case_weights([], 0.3) == [0.3]


def test_is_zero_weight_vector_detects_zero_only_vectors():
    assert is_zero_weight_vector([0.0, 0.0, 0.0]) is True
    assert is_zero_weight_vector([0.0, 1e-4]) is False


def test_parse_case_weight_csv_skips_first_row_and_normalizes_case_ids():
    csv_text = "\n".join(
        [
            "merged header row to skip",
            "Case:,NAS - Vessels,NAS - AW,NAS - Nodules 3",
            " CASE_001 ,TRUE,FALSE,TRUE",
            "case_002,FALSE,TRUE,FALSE",
            ",TRUE,TRUE,TRUE",
        ]
    )
    segmentation_fnames = ["vessel_seg.nii.gz", "airway_seg.nii.gz", "lesion_seg.nii.gz"]

    result = parse_case_weight_csv(csv_text, segmentation_fnames, min_weight=0.2)

    assert result["case_001"] == pytest.approx([0.7333333333333334, 1.0, 0.2, 1.0])
    assert result["case_002"] == pytest.approx([0.4666666666666666, 0.2, 1.0, 0.2])


def test_write_case_weight_mapping_persists_json_when_filename_present(tmp_path: Path):
    mapping = {"case_001": [1.0, 0.5]}

    write_case_weight_mapping(tmp_path, "weights.json", mapping)

    assert json.loads((tmp_path / "weights.json").read_text()) == mapping


def test_write_case_weight_mapping_is_noop_for_empty_filename(tmp_path: Path):
    mapping = {"case_001": [1.0, 0.5]}

    write_case_weight_mapping(tmp_path, "", mapping)

    assert list(tmp_path.iterdir()) == []
