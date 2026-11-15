import json

import nibabel as nib
import numpy as np
import pydicom
import pytest

from rsip.scripts.dataset_preparation import save_case_metadatas as metadata


def _write_ct(path, spacing=(0.6, 0.8, 2.5)):
    image = nib.Nifti1Image(np.zeros((5, 6, 7), dtype=np.int16), np.eye(4))
    image.header.set_zooms(spacing)
    nib.save(image, path)


@pytest.fixture
def case_batch(tmp_path):
    root = tmp_path / "processed"
    root.mkdir()
    all_metadata = tmp_path / "metadata.json"
    mapping = tmp_path / "mapping.json"

    def generate(series_mapping=None, **kwargs):
        all_metadata.write_text(json.dumps({
            case.name: {"state": "MN"} for case in root.iterdir() if case.is_dir()
        }))
        mapping.write_text(json.dumps(series_mapping or {}))
        return metadata.generate_case_metadata(
            dataset_roots=[root],
            raw_dataset_root_dir="",
            all_metadata_path=all_metadata,
            case_series_mapping_path=mapping,
            **kwargs,
        )

    return root, generate


@pytest.mark.parametrize("filename", ["CT.nii.gz", "CT.nii"])
@pytest.mark.parametrize("dicom_status", ["readable", "missing", "unreadable"])
def test_spacing_comes_from_nifti_header(
    case_batch, tmp_path, monkeypatch, filename, dicom_status
):
    root, generate = case_batch
    case = root / "1.2.3"
    case.mkdir()
    _write_ct(case / filename)
    if filename.endswith(".gz"):
        # The compressed CT takes precedence when both files exist.
        _write_ct(case / "CT.nii", spacing=(1.0, 1.0, 1.0))

    series_mapping = {}
    if dicom_status != "missing":
        series = tmp_path / "series"
        series.mkdir()
        ds = pydicom.Dataset()
        ds.Rows = 5
        ds.Columns = 6
        ds.PixelSpacing = [9, 9]
        ds.SpacingBetweenSlices = 99
        ds.SliceThickness = 88
        ds.save_as(series / "slice.dcm", implicit_vr=True, little_endian=True)
        series_mapping[case.name] = str(series)
    if dicom_status == "unreadable":
        monkeypatch.setattr(metadata, "read_dicom_header", lambda *args: None)

    def reject_voxel_loading(*args, **kwargs):
        raise AssertionError("Spacing extraction must not load voxel data")

    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "__array__", reject_voxel_loading)
    report = generate(series_mapping)
    saved = json.loads((case / "case_metadata.json").read_text())
    assert saved["spacing"] == pytest.approx([0.6, 0.8, 2.5])
    assert saved["shape"] == ([1, 5, 6] if dicom_status == "readable" else None)
    assert report["nifti_errors"] == []
    assert report["missing_fields"]["spacing"] == []
    if dicom_status == "unreadable":
        assert report["dicom_read_failed"] == [case.name]


def test_nifti_errors_are_reported_and_batch_continues(case_batch, monkeypatch, capsys):
    root, generate = case_batch
    cases = [root / f"1.2.{index}" for index in range(1, 6)]
    for case in cases:
        case.mkdir()
    missing, corrupt, invalid, two_dimensional, valid = cases
    (corrupt / "CT.nii.gz").write_bytes(b"corrupt NIfTI")
    _write_ct(invalid / "CT.nii", spacing=(0.6, 0.8, float("nan")))
    nib.save(
        nib.Nifti1Image(np.zeros((5, 6), dtype=np.int16), np.eye(4)),
        two_dimensional / "CT.nii",
    )
    _write_ct(valid / "CT.nii.gz")
    monkeypatch.setattr(metadata, "iter_case_folders", lambda roots: cases)

    report = generate()
    assert report["cases_written"] == 5
    assert report["missing_fields"]["spacing"] == [case.name for case in cases[:-1]]
    assert [entry["case_id"] for entry in report["nifti_errors"]] == [
        case.name for case in cases[:-1]
    ]
    output = capsys.readouterr().out
    for case, error in zip(cases[:-1], report["nifti_errors"]):
        expected_name = "CT.nii.gz" if case == corrupt else "CT.nii"
        assert error["file_path"] == str(case / expected_name)
        assert error["error"]
        assert f"ERROR: NIfTI spacing for case {case.name}" in output
        assert json.loads((case / "case_metadata.json").read_text())["spacing"] is None
    assert "nifti_errors=4" in output
    assert json.loads((valid / "case_metadata.json").read_text())["spacing"] == pytest.approx(
        [0.6, 0.8, 2.5]
    )
    assert json.loads((root / "case_metadata_report.json").read_text()) == report


def test_unmapped_cases_are_skipped_before_reading_nifti(case_batch):
    root, generate = case_batch
    (root / "1.2.3").mkdir()
    report = generate(only_write_cases_in_series_mapping=True)
    assert report["skipped_not_in_series_mapping"] == ["1.2.3"]
    assert report["nifti_errors"] == []
    assert report["cases_written"] == 0
