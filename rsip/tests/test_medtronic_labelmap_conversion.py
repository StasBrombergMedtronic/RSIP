import numpy as np
import pytest

from rsip.src.data.medtronic_labelmap_conversion import build_medtronic_labelmap, decode_medtronic_labelmap


def test_build_medtronic_labelmap_uses_current_payload_conventions():
    seg = np.zeros((4, 4, 4), dtype=np.uint8)
    filled_lungmask = np.zeros((4, 4, 4), dtype=np.uint8)

    filled_lungmask[1:4, 1:4, 1:4] = 1
    seg[1, 1, 1] = 2
    seg[1, 1, 2] = 3
    seg[2, 2, 2] = 4
    seg[2, 2, 3] = 4
    seg[0, 0, 0] = 4

    result = build_medtronic_labelmap(seg, filled_lungmask)

    assert result.dtype == np.uint8
    assert result[1, 1, 1] == 128 + 1
    assert result[1, 1, 2] == 128 + 2
    assert result[2, 2, 2] == result[2, 2, 3]
    assert result[2, 2, 2] > 128 + 2
    assert result[0, 0, 0] > 2
    assert result[0, 0, 0] < 128


def test_build_medtronic_labelmap_uses_segmentation_fnames_for_sparse_model_labels():
    seg = np.zeros((4, 4, 4), dtype=np.uint8)
    filled_lungmask = np.zeros((4, 4, 4), dtype=np.uint8)
    segmentation_fnames = [
        "lung_tissue_seg.nii.gz",
        "vessels_seg.nii.gz",
        "lesions_seg.nii.gz",
    ]

    filled_lungmask[1:4, 1:4, 1:4] = 1
    seg[1, 1, 1] = 2
    seg[2, 2, 2] = 3

    result = build_medtronic_labelmap(seg, filled_lungmask, segmentation_fnames)

    assert result[1, 1, 1] == 128 + 1
    assert result[2, 2, 2] > 128 + 2
    assert result[2, 2, 2] != 128 + 2


def test_decode_medtronic_labelmap_restores_semantic_classes():
    composite = np.zeros((2, 2, 3), dtype=np.uint8)
    composite[0, 0, 0] = 128
    composite[0, 0, 1] = 129
    composite[0, 0, 2] = 130
    composite[0, 1, 0] = 4
    composite[0, 1, 1] = 140

    seg, filled_lungmask = decode_medtronic_labelmap(composite)

    expected_seg = np.zeros_like(composite)
    expected_seg[0, 0, 1] = 2
    expected_seg[0, 0, 2] = 3
    expected_seg[0, 1, 0] = 4
    expected_seg[0, 1, 1] = 4

    expected_lungmask = np.zeros_like(composite)
    expected_lungmask[0, 0, 0] = 1
    expected_lungmask[0, 0, 1] = 1
    expected_lungmask[0, 0, 2] = 1
    expected_lungmask[0, 1, 1] = 1

    assert np.array_equal(seg, expected_seg)
    assert np.array_equal(filled_lungmask, expected_lungmask)


def test_build_medtronic_labelmap_raises_when_lesion_components_exceed_capacity():
    seg = np.zeros((11, 11, 11), dtype=np.uint8)
    seg[::2, ::2, ::2] = 4

    with pytest.raises(ValueError, match="exceeds the available Medtronic payload space"):
        build_medtronic_labelmap(seg, np.zeros_like(seg))


def test_decode_medtronic_labelmap_rejects_non_3d_input():
    with pytest.raises(ValueError, match="Expected a 3D Medtronic labelmap"):
        decode_medtronic_labelmap(np.zeros((2, 2), dtype=np.uint8))


if __name__ == "__main__":
    test_build_medtronic_labelmap_uses_current_payload_conventions()
