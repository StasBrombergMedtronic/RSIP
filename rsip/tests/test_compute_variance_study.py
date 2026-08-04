from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from rsip.scripts.var_study.compute_variance_study import (
    _filter_nodule_mask_by_size,
    _to_voxel_sets,
    average_metrics,
    drop_dont_care_matches,
    evaluate_all_pairs,
    find_matching_cases,
)


def _write_annotation(root: Path, case_id: str, data: np.ndarray) -> None:
    case_dir = root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.eye(4)), case_dir / "annotation.nii.gz")


def test_evaluates_six_directed_pairs_and_handles_empty_case_folder(tmp_path: Path):
    roots = {name: tmp_path / name for name in ("larisa", "bar", "omer")}
    data = np.zeros((6, 6, 6), dtype=np.uint8)
    data[0:3, 0:3, 0:3] = 1
    data[5, 5, 5] = 2
    for root in roots.values():
        root.mkdir()
    _write_annotation(roots["larisa"], "case-a", data)
    _write_annotation(roots["bar"], "case-a", data)
    (roots["omer"] / "case-a").mkdir()

    matches = find_matching_cases(roots)
    rows = evaluate_all_pairs(roots)
    average = average_metrics(rows)

    assert list(matches) == ["case-a"]
    assert len(rows) == 6
    assert {(row["prediction"], row["ground_truth"]) for row in rows} == {
        (left, right) for left in roots for right in roots if left != right
    }
    assert average["case_id"] == "mean_all_cases_and_pairs"
    assert average["num_pred"] == pytest.approx(2 / 3, abs=0.001)
    assert average["num_gt"] == pytest.approx(2 / 3, abs=0.001)


def test_drops_prediction_greedily_matched_to_ground_truth_dont_care_region():
    gt_nodule_mask = np.zeros((4, 4, 4), dtype=bool)
    gt_nodule_mask[0, 0, 0] = True
    gt_dont_care_mask = np.zeros_like(gt_nodule_mask)
    gt_dont_care_mask[3, 3, 3] = True
    pred_mask = gt_nodule_mask | gt_dont_care_mask

    gt_nodules = _to_voxel_sets(gt_nodule_mask)
    gt_dont_care = _to_voxel_sets(gt_dont_care_mask, first_label=2)
    predictions = _to_voxel_sets(pred_mask)

    filtered = drop_dont_care_matches(gt_nodules, gt_dont_care, predictions)

    assert len(filtered) == 1
    assert filtered[0].coords == {(0, 0, 0)}


def test_size_filtration_removes_tiny_component_and_keeps_eligible_component():
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[0, 0, 0] = True
    mask[4:8, 4:8, 4:8] = True

    filtered = _filter_nodule_mask_by_size(mask, np.eye(4))

    assert not filtered[0, 0, 0]
    assert np.all(filtered[4:8, 4:8, 4:8])
