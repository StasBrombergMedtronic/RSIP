import numpy as np
import pytest
from evo.common.ct_volume_data import CTVolumeDataLoader

from rsip.scripts.file_conversions.convert_files import ANNOTATION_FILENAMES, medtronic_outputs_to_annotation_folder
from rsip.src.data.medtronic_labelmap_conversion import build_medtronic_labelmap, decode_medtronic_labelmap
from rsip.src.utils.io import convert_ctvolume_to_volume_and_affine
from rsip.src.utils.io import load_nifti_np, save_nifti_np, write_ctvolume


def test_build_medtronic_labelmap_preserves_original_label_rules():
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
    assert result[1, 1, 1] == 128+2
    assert result[1, 1, 2] == 128+3
    assert result[2, 2, 2] >= 128+4
    assert result[2, 2, 3] >= 128+4
    assert result[0, 0, 0] >= 4 #outside of lung mask. no need to add 128


def test_decode_medtronic_labelmap_restores_semantic_classes():
    composite = np.zeros((2, 2, 3), dtype=np.uint8)
    composite[0, 0, 0] = 128
    composite[0, 0, 1] = 130
    composite[0, 0, 2] = 131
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


if __name__ == "__main__":
    test_build_medtronic_labelmap_preserves_original_label_rules()