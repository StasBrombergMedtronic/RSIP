import pytest
import torch

from rsip.src.data import AFFINE, IMG
from rsip.src.modules import multi_model_prediction_merge as merge_module
from rsip.src.modules.multi_model_prediction_merge import LungBboxPlanner, ModelOutputMerger


def test_active_merger_supports_filename_style_lesion_labels_and_defers_lesions():
    merger = ModelOutputMerger(['lung_tissue_seg.nii.gz', 'lesion_seg.nii.gz'])
    lesion_indices = torch.tensor([[[[0, 1]]]], dtype=torch.uint8)
    roi = torch.ones_like(lesion_indices, dtype=torch.bool)

    merged = merger.merge(None, lesion_indices, ['lesion_seg.nii.gz'], roi)

    # Lesions are intentionally omitted from the ordinary merge and applied
    # by SegmentationPipeline after every model has completed.
    assert not merged.any()
    assert merger.label_id('lesion') == 2
    assert merger.lesion_mask(lesion_indices, ['lesion_seg.nii.gz']).equal(
        lesion_indices.eq(1))


def test_model_output_merger_returns_existing_outputs_when_model_has_no_update_region():
    merger = ModelOutputMerger()
    combined_indices = torch.ones((1, 2, 2, 2), dtype=torch.uint8)
    combined_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    model_indices = torch.zeros_like(combined_indices)
    model_probs = torch.zeros_like(combined_probs)

    merged_indices, merged_probs, merged_names = merger.merge(
        combined_indices,
        combined_probs,
        ["lung_tissue_seg.nii.gz"],
        model_indices,
        model_probs,
        ["lung_tissue_seg.nii.gz"],
    )

    assert torch.equal(merged_indices, combined_indices)
    assert torch.equal(merged_probs, combined_probs)
    assert merged_names == ["lung_tissue_seg.nii.gz"]


def test_model_output_merger_appends_new_labels_and_updates_background_probability():
    merger = ModelOutputMerger()
    combined_indices = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
    combined_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    combined_probs[0] = 1.0
    model_indices = torch.zeros_like(combined_indices)
    model_indices[0, 1, 1, 1] = 1
    model_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    model_probs[1, 1, 1, 1] = 0.75

    merged_indices, merged_probs, merged_names = merger.merge(
        combined_indices,
        combined_probs,
        ["lung_tissue_seg.nii.gz"],
        model_indices,
        model_probs,
        ["lesions_seg.nii.gz"],
    )

    assert merged_names == ["lung_tissue_seg.nii.gz", "lesions_seg.nii.gz"]
    assert merged_indices[0, 1, 1, 1].item() == 2
    assert merged_probs.shape[0] == 3
    assert merged_probs[2, 1, 1, 1].item() == 0.75
    assert merged_probs[0, 1, 1, 1].item() == 0.25


def test_model_output_merger_can_merge_labels_without_detector_probabilities():
    merger = ModelOutputMerger()
    combined_indices = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
    combined_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    combined_probs[0] = 1.0
    model_indices = torch.zeros_like(combined_indices)
    model_indices[0, 1, 1, 1] = 1
    roi = torch.ones((1, 2, 2, 2), dtype=torch.bool)

    merged_indices, merged_probs, merged_names = merger.merge(
        combined_indices,
        combined_probs,
        ["lung_tissue_seg.nii.gz"],
        model_indices,
        None,
        ["lesions_seg.nii.gz"],
        evaluated_region=roi,
    )

    assert merged_names == ["lung_tissue_seg.nii.gz", "lesions_seg.nii.gz"]
    assert merged_indices[0, 1, 1, 1].item() == 2
    assert merged_probs.shape[0] == 3
    assert merged_probs[2].eq(0).all()


def test_model_output_merger_updates_existing_label_probability():
    merger = ModelOutputMerger()
    combined_indices = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
    combined_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    combined_probs[0] = 1.0
    model_indices = torch.zeros_like(combined_indices)
    model_indices[0, 0, 0, 0] = 1
    model_probs = torch.zeros_like(combined_probs)
    model_probs[1, 0, 0, 0] = 0.6

    merged_indices, merged_probs, merged_names = merger.merge(
        combined_indices,
        combined_probs,
        ["lung_tissue_seg.nii.gz"],
        model_indices,
        model_probs,
        ["lung_tissue_seg.nii.gz"],
    )

    assert merged_names == ["lung_tissue_seg.nii.gz"]
    assert merged_indices[0, 0, 0, 0].item() == 1
    assert merged_probs[1, 0, 0, 0].item() == pytest.approx(0.6)
    assert merged_probs[0, 0, 0, 0].item() == pytest.approx(0.4)


def test_model_output_merger_replaces_existing_label_with_model_background():
    merger = ModelOutputMerger()
    combined_indices = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
    combined_indices[0, 0, 0, 0] = 2
    combined_indices[0, 0, 0, 1] = 2
    combined_probs = torch.zeros((3, 2, 2, 2), dtype=torch.float32)
    combined_probs[0] = 1.0
    combined_probs[2, 0, 0, 0] = 0.8
    combined_probs[2, 0, 0, 1] = 0.9

    model_indices = torch.zeros_like(combined_indices)
    model_indices[0, 0, 0, 0] = 1
    model_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    model_probs[1, 0, 0, 0] = 0.7
    model_probs[1, 0, 0, 1] = 0.2

    merged_indices, merged_probs, merged_names = merger.merge(
        combined_indices,
        combined_probs,
        ["lung_tissue_seg.nii.gz", "lesions_seg.nii.gz"],
        model_indices,
        model_probs,
        ["lesions_seg.nii.gz"],
    )

    assert merged_names == ["lung_tissue_seg.nii.gz", "lesions_seg.nii.gz"]
    assert merged_indices[0, 0, 0, 0].item() == 2
    assert merged_indices[0, 0, 0, 1].item() == 0
    assert merged_probs[2, 0, 0, 0].item() == pytest.approx(0.7)
    assert merged_probs[2, 0, 0, 1].item() == pytest.approx(0.2)
    assert merged_probs[0, 0, 0, 1].item() == pytest.approx(0.8)


def test_model_output_merger_preserves_non_target_labels_when_model_predicts_background():
    merger = ModelOutputMerger()
    combined_indices = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
    combined_indices[0, 0, 0, 0] = 1
    combined_probs = torch.zeros((3, 2, 2, 2), dtype=torch.float32)
    combined_probs[0] = 1.0
    combined_probs[1, 0, 0, 0] = 0.85

    model_indices = torch.zeros_like(combined_indices)
    model_probs = torch.zeros((2, 2, 2, 2), dtype=torch.float32)
    model_probs[1, 0, 0, 0] = 0.15

    merged_indices, merged_probs, merged_names = merger.merge(
        combined_indices,
        combined_probs,
        ["vessels_seg.nii.gz", "lesions_seg.nii.gz"],
        model_indices,
        model_probs,
        ["lesions_seg.nii.gz"],
    )

    assert merged_names == ["vessels_seg.nii.gz", "lesions_seg.nii.gz"]
    assert merged_indices[0, 0, 0, 0].item() == 1
    assert merged_probs[1, 0, 0, 0].item() == pytest.approx(0.85)
    assert merged_probs[2, 0, 0, 0].item() == pytest.approx(0.15)


def test_lung_bbox_planner_disabled_and_missing_lung_mask(monkeypatch):
    sample = {IMG: torch.zeros((1, 3, 3, 3)), AFFINE: torch.eye(4)}
    indices = torch.zeros((1, 3, 3, 3), dtype=torch.uint8)

    disabled = LungBboxPlanner("cpu", enabled=False)
    assert disabled.derive_from_main(indices, ["lung_tissue_seg.nii.gz"], sample, binary_mode=False) == (None, None)

    monkeypatch.setattr(merge_module, "extract_processed_lung_mask", lambda *_args, **_kwargs: None)
    enabled = LungBboxPlanner("cpu", enabled=True)
    assert enabled.derive_from_main(indices, ["lung_tissue_seg.nii.gz"], sample, binary_mode=False) == (None, None)


def test_lung_bbox_planner_extracts_bbox_and_handles_empty_masks(monkeypatch):
    lung_mask = torch.zeros((1, 5, 6, 7), dtype=torch.uint8)
    lung_mask[0, 1:4, 2:5, 3:6] = 1
    sample = {IMG: torch.zeros((1, 5, 6, 7)), AFFINE: torch.eye(4)}
    indices = torch.zeros((1, 5, 6, 7), dtype=torch.uint8)

    monkeypatch.setattr(merge_module, "extract_processed_lung_mask", lambda *_args, **_kwargs: lung_mask)
    bbox, returned_mask = LungBboxPlanner("cpu", enabled=True).derive_from_main(
        indices,
        ["lung_tissue_seg.nii.gz"],
        sample,
        binary_mode=False,
    )

    assert bbox == (slice(1, 4), slice(2, 5), slice(3, 6))
    assert returned_mask is lung_mask
    assert LungBboxPlanner._extract_bbox_slices_from_mask(torch.zeros_like(lung_mask)) is None
