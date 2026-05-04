import pytest
import torch

pytest.importorskip("cupy")

from rsip.src.data import IMG, PRED_SEG_INDICES, PRED_SEG_PROBS
from rsip.src.modules.postprocessing import extract_processed_lung_mask, post_process_segmentation
from rsip.src.modules.typings import PipelineSample


SEGMENTATION_FNAMES = [
    "lung_tissue_seg.nii.gz",
    "lesions_seg.nii.gz",
]


def _make_sample() -> PipelineSample:
    shape = (8, 8, 8)
    pred_indices = torch.zeros((1,) + shape, dtype=torch.uint8)
    pred_probs = torch.zeros((3,) + shape, dtype=torch.float32)
    pred_probs[0, ...] = 1.0

    lung_region = (slice(2, 6), slice(2, 6), slice(2, 6))
    pred_indices[(0,) + lung_region] = 1
    pred_probs[0][lung_region] = 0.0
    pred_probs[1][lung_region] = 1.0

    inside_lesion = (slice(3, 5), slice(3, 5), slice(3, 4))
    pred_indices[(0,) + inside_lesion] = 2
    pred_probs[0][inside_lesion] = 0.0
    pred_probs[1][inside_lesion] = 0.0
    pred_probs[2][inside_lesion] = 1.0

    outside_lesion = (slice(0, 2), slice(0, 2), slice(0, 1))
    pred_indices[(0,) + outside_lesion] = 2
    pred_probs[0][outside_lesion] = 0.0
    pred_probs[2][outside_lesion] = 1.0

    return PipelineSample(
        volumes={
            IMG: torch.zeros((1,) + shape, dtype=torch.float32),
            PRED_SEG_INDICES: pred_indices,
            PRED_SEG_PROBS: pred_probs,
        },
        affine=torch.eye(4),
    )


def test_post_process_segmentation_filters_lesions_outside_lung():
    sample = _make_sample()

    processed = post_process_segmentation(
        sample,
        SEGMENTATION_FNAMES,
        split_lesions_to_ccs=False,
        device=None,
    )

    pred = processed.volumes[PRED_SEG_INDICES]
    probs = processed.volumes[PRED_SEG_PROBS]

    assert pred[0, 3, 3, 3].item() == 2
    assert pred[0, 0, 0, 0].item() == 0
    assert probs[0, 0, 0, 0].item() == pytest.approx(1.0)
    assert probs[2, 0, 0, 0].item() == pytest.approx(0.0)


def test_extract_processed_lung_mask_returns_refined_lung_component():
    sample = _make_sample()

    lung_mask = extract_processed_lung_mask(sample, SEGMENTATION_FNAMES, device=None)

    assert lung_mask is not None
    assert lung_mask.shape == (1, 8, 8, 8)
    assert lung_mask[0, 2, 2, 2].item() == 1
    assert lung_mask[0, 0, 0, 0].item() == 0