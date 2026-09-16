from pathlib import Path

import nibabel as nib
import numpy as np

from dev_scripts import fix_nifti_orientation_on_nas as fix
from evo.common.ct_volume_data import CTVolumeDataLoader
from rsip.scripts.file_conversions.convert_files import nifti_to_ctvolume


def _save(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    image = nib.Nifti1Image(data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, path)


def test_process_case_copies_ct_geometry_and_rebuilds_ctvolume(tmp_path):
    case_dir = tmp_path / "Medtronic" / "1.2.3.4"
    case_dir.mkdir(parents=True)
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    ct_affine = np.diag([-1.0, 2.0, 3.0, 1.0])
    flipped_affine = ct_affine.copy()
    flipped_affine[2, 2] *= -1
    flipped_affine[2, 3] = ct_affine[2, 2] * (data.shape[2] - 1)
    shifted_affine = ct_affine.copy()
    shifted_affine[2, 3] += 100

    ct_path = case_dir / "CT.nii.gz"
    flipped_path = case_dir / "lung_tissue_seg.nii.gz"
    shifted_path = case_dir / "vessels_seg.nii.gz"
    correct_path = case_dir / "AirwaysSegmentation.nii.gz"
    ctvolume_path = case_dir / "ctvolume"
    _save(ct_path, data, ct_affine)
    _save(flipped_path, (data > 10).astype(np.uint8), flipped_affine)
    _save(shifted_path, (data > 12).astype(np.uint8), shifted_affine)
    _save(correct_path, (data > 14).astype(np.uint8), ct_affine)

    stale_ct = tmp_path / "stale_CT.nii.gz"
    stale_affine = flipped_affine.copy()
    stale_affine[2, 3] += 100
    _save(stale_ct, data, stale_affine)
    nifti_to_ctvolume(stale_ct, ctvolume_path)
    old_ctvolume = CTVolumeDataLoader.load(ctvolume_path).volume.copy()
    protected_digests = {path: fix._protected_digest(path) for path in (flipped_path, shifted_path)}
    metadata = {
        path: (path.stat().st_uid, path.stat().st_gid, path.stat().st_mode)
        for path in (flipped_path, shifted_path, ctvolume_path)
    }

    dry_run = fix.process_case(case_dir)
    assert dry_run["status"] == "needs_fix"
    assert dry_run["ct_qfac"] == -1.0
    assert set(dry_run["wrong_orientation_files"].split(";")) == {
        flipped_path.name,
        shifted_path.name,
    }
    assert dry_run["ctvolume"] == "mismatch"

    applied = fix.process_case(case_dir, apply=True)
    assert applied["status"] == "fixed"
    assert applied["ctvolume"] == "fixed"
    for path in (flipped_path, shifted_path):
        assert np.allclose(nib.load(path).affine, nib.load(ct_path).affine)
        assert fix._protected_digest(path) == protected_digests[path]
        backup = case_dir / f"{path.name}{fix.BACKUP_SUFFIX}"
        assert backup.is_file()
        assert fix._protected_digest(path) == fix._protected_digest(backup)
    assert not (case_dir / f"{correct_path.name}{fix.BACKUP_SUFFIX}").exists()
    assert (case_dir / f"ctvolume{fix.BACKUP_SUFFIX}").is_file()
    assert not np.array_equal(CTVolumeDataLoader.load(ctvolume_path).volume, old_ctvolume)
    assert metadata == {
        path: (path.stat().st_uid, path.stat().st_gid, path.stat().st_mode)
        for path in metadata
    }
    assert fix.process_case(case_dir)["status"] == "ok"
