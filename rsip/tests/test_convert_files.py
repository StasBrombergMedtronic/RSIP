import numpy as np
import pytest

from rsip.scripts.file_conversions import convert_files
from rsip.src.data.medtronic_labelmap_conversion import decode_medtronic_labelmap


def test_annotation_folder_to_medtronic_outputs_treats_empty_lesion_nrrd_as_empty_mask(monkeypatch, tmp_path):
    annotation_folder = tmp_path / "case"
    annotation_folder.mkdir()

    for key in ("lesions", "lung"):
        (annotation_folder / convert_files.ANNOTATION_FILENAMES[key]).touch()

    lung_volume = np.zeros((3, 4, 5), dtype=np.uint8)
    lung_volume[1:, 1:, 1:] = 1
    lung_affine = np.diag([1.0, 1.0, 1.0, 1.0])

    empty_lesion_volume = np.zeros((1, 1, 1), dtype=np.uint8)
    empty_lesion_affine = np.diag([2.0, 2.0, 2.0, 1.0])

    def fake_load_annotation_volume(path, annotation_key):
        if annotation_key == "lesions":
            return empty_lesion_volume, empty_lesion_affine
        if annotation_key == "lung":
            return lung_volume, lung_affine
        raise AssertionError(f"unexpected annotation load for {path}")

    saved: dict[str, tuple[np.ndarray, np.ndarray, object]] = {}

    monkeypatch.setattr(convert_files, "_load_annotation_volume", fake_load_annotation_volume)
    monkeypatch.setattr(
        convert_files,
        "save_nifti_np",
        lambda volume, affine, _header, path: saved.setdefault(
            "nifti", (np.array(volume, copy=True), np.array(affine, copy=True), path)
        ),
    )
    monkeypatch.setattr(
        convert_files,
        "write_ctvolume",
        lambda path, volume, affine, to_big_endian_u2=False: saved.setdefault(
            "ctvolume", (np.array(volume, copy=True), np.array(affine, copy=True), path)
        ),
    )

    with pytest.warns(UserWarning, match='Annotation "lesions" is empty'):
        nifti_output_path, ctvolume_output_path = convert_files.annotation_folder_to_medtronic_outputs(
            annotation_folder,
            tmp_path / "medtronic_labelmap.nii.gz",
            tmp_path / "medtronic_labelmap_ctvolume",
        )

    assert nifti_output_path == tmp_path / "medtronic_labelmap.nii.gz"
    assert ctvolume_output_path == tmp_path / "medtronic_labelmap_ctvolume"

    nifti_volume, nifti_affine, _ = saved["nifti"]
    seg, filled_lungmask = decode_medtronic_labelmap(nifti_volume)

    assert nifti_volume.shape == lung_volume.shape
    assert np.array_equal(nifti_affine, lung_affine)
    assert not np.any(seg == 4)
    assert np.array_equal(filled_lungmask, lung_volume)


def test_annotation_folder_to_medtronic_outputs_still_rejects_nonempty_lesion_shape_mismatch(monkeypatch, tmp_path):
    annotation_folder = tmp_path / "case"
    annotation_folder.mkdir()

    for key in ("lesions", "lung"):
        (annotation_folder / convert_files.ANNOTATION_FILENAMES[key]).touch()

    lung_volume = np.zeros((3, 4, 5), dtype=np.uint8)
    lung_affine = np.eye(4, dtype=np.float64)

    lesion_volume = np.zeros((1, 1, 1), dtype=np.uint8)
    lesion_volume[0, 0, 0] = 1
    lesion_affine = np.eye(4, dtype=np.float64)

    def fake_load_annotation_volume(path, annotation_key):
        if annotation_key == "lesions":
            return lesion_volume, lesion_affine
        if annotation_key == "lung":
            return lung_volume, lung_affine
        raise AssertionError(f"unexpected annotation load for {path}")

    monkeypatch.setattr(convert_files, "_load_annotation_volume", fake_load_annotation_volume)

    with pytest.raises(ValueError, match='Annotation "lesions" has shape'):
        convert_files.annotation_folder_to_medtronic_outputs(
            annotation_folder,
            tmp_path / "medtronic_labelmap.nii.gz",
            tmp_path / "medtronic_labelmap_ctvolume",
        )