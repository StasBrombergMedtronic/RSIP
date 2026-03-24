import pytest
import torch

pytest.importorskip("cupy")

from rsip.src.utils.volumes.label_filtering import filter_vessels_outside_pleura


def test_filter_vessels_outside_pleura_returns_original_when_required_labels_missing():
    seg = torch.zeros((5, 5, 5), dtype=torch.int64)
    seg[2, 2, 2] = 1

    result = filter_vessels_outside_pleura(seg, ["pleura_seg.nii.gz"])

    assert torch.equal(result, seg)


def test_filter_vessels_outside_pleura_keeps_vessels_inside_lung():
    seg = torch.zeros((5, 5, 5), dtype=torch.int64)
    seg[1:4, 1:4, 1:4] = 1
    seg[2, 2, 2] = 2

    expected_result_without_dilation = seg.clone()
    expected_result_without_dilation[2, 2, 2] = 0
    result = filter_vessels_outside_pleura(seg, ["lung_seg.nii.gz", "vessel_seg.nii.gz"], dilation_radius=0)
    assert torch.equal(result, expected_result_without_dilation)

    expected_result_with_dilation = seg.clone()
    result = filter_vessels_outside_pleura(seg, ["lung_seg.nii.gz", "vessel_seg.nii.gz"], dilation_radius=1)
    assert torch.equal(result, expected_result_with_dilation)



def test_filter_vessels_outside_pleura_zeroes_vessels_outside_lung():
    seg = torch.zeros((5, 5, 5), dtype=torch.int64)
    seg[1:4, 1:4, 1:4] = 1
    seg[0, 0, 0] = 2

    result = filter_vessels_outside_pleura(seg, ["lung_seg.nii.gz", "vessel_seg.nii.gz"], dilation_radius=0)

    expected = seg.clone()
    expected[0, 0, 0] = 0
    assert torch.equal(result, expected)


if __name__ == '__main__':
    test_filter_vessels_outside_pleura_keeps_vessels_inside_lung()
    test_filter_vessels_outside_pleura_zeroes_vessels_outside_lung()
