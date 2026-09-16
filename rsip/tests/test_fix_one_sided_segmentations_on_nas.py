import numpy as np

from dev_scripts.fix_one_sided_segmentations_on_nas import (
    SEGMENTATION_WEIGHTS,
    _is_safe_lung_mask,
    minor_side_fraction,
    parse_flagged_case_ids,
)


def test_flagged_cases_and_bilateral_fraction_use_the_left_right_axis():
    csv_text = '''Case Number,One side predictions
"case-a
",TRUE
case-b,FALSE
'''
    assert parse_flagged_case_ids(csv_text) == ["case-a"]
    affine = np.diag((-1.0, -1.0, 1.0, 1.0))
    mask = np.zeros((10, 4, 4), dtype=bool)
    mask[:4] = True
    mask[6:] = True
    assert minor_side_fraction(mask, affine) == 0.5
    assert SEGMENTATION_WEIGHTS == (1.0, 0.001, 10.0)


def test_full_field_lung_mask_is_rejected_even_when_bilateral():
    assert not _is_safe_lung_mask(np.ones((10, 4, 4), dtype=bool), np.eye(4))
