import nibabel as nib
import numpy as np
import pytest
from dev_scripts.score_medtronic_runtime import align


def test_alignment_accepts_rounded_ctvolume_spacing_without_interpolation(tmp_path):
    values = np.arange(3 * 4 * 512, dtype=np.uint16).reshape(3, 4, 512)
    reference_affine = np.diag([.8, .8, .7578125, 1.])
    reference = nib.Nifti1Image(values, reference_affine)
    prediction_affine = reference_affine.copy()
    prediction_affine[2, 2] = -.757812
    prediction_affine[2, 3] = .757812 * 511
    path = tmp_path / 'prediction.nii.gz'
    nib.save(nib.Nifti1Image(values[..., ::-1], prediction_affine), path)
    assert np.array_equal(align(path, reference), values)


def test_alignment_rejects_physical_shift(tmp_path):
    values = np.zeros((3, 4, 5), dtype=np.uint8)
    reference = nib.Nifti1Image(values, np.eye(4))
    shifted = np.eye(4)
    shifted[0, 3] = .01
    path = tmp_path / 'shifted.nii.gz'
    nib.save(nib.Nifti1Image(values, shifted), path)
    with pytest.raises(ValueError, match='Physical geometry mismatch'):
        align(path, reference)
