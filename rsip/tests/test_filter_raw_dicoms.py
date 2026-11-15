import json
from pathlib import Path

import pytest
from pydicom import Dataset

from rsip.scripts.dataset_preparation import filter_raw_dicoms as filtering


@pytest.fixture
def kernel_series(tmp_path, monkeypatch):
    headers = {}
    monkeypatch.setattr(
        filtering, "_read_dicom_header", lambda path, tags: headers[path]
    )

    def create(name, kernel=None, rows=512, readable=True):
        series_path = tmp_path / name
        series_path.mkdir()
        dicom_path = series_path / "1.dcm"
        dicom_path.touch()
        dataset = Dataset()
        dataset.PatientID = name
        dataset.Rows = rows
        dataset.Columns = 512
        if kernel is not None:
            dataset.ConvolutionKernel = kernel
        headers[dicom_path] = dataset if readable else None
        return series_path

    return create


@pytest.mark.parametrize("kernel", ["LUNG", " lung ", ["STANDARD", "LuNg"], "STANDARD\\LUNG"])
def test_lung_kernel_prefers_normalized_and_multivalued_matches(kernel_series, kernel):
    lung = kernel_series("lung", kernel)
    others = [kernel_series(name, name) for name in ("STANDARD", "OSSI", "B70")]

    assert filtering.SERIES_CRITERIA["lung_kernel"](others + [lung]) == [lung]


def test_lung_kernel_preserves_candidates_without_matches(kernel_series, tmp_path):
    candidates = [
        kernel_series("standard", "STANDARD"),
        kernel_series("ossi", "OSSI"),
        kernel_series("partial", "LUNGPLUS"),
        kernel_series("missing"),
        kernel_series("empty", " "),
        kernel_series("unreadable", readable=False),
        tmp_path / "nonexistent",
    ]

    assert filtering.SERIES_CRITERIA["lung_kernel"](candidates) == candidates


def test_lung_kernel_retains_all_matches_for_later_criteria(kernel_series):
    first = kernel_series("first", ["LUNG", "B30"])
    second = kernel_series("second", ["LUNG", "B70"])
    standard = kernel_series("standard", "STANDARD")
    candidates = [first, standard, second]

    assert filtering.SERIES_CRITERIA["lung_kernel"](candidates) == [first, second]
    assert filtering.select_best_series_by_criteria(
        {"study": candidates}, criteria=["lung_kernel", "kernel"],
        max_workers=1, show_progress=False,
    ) == {"study": [second]}


def test_lung_kernel_default_priority_and_explicit_opt_out(kernel_series):
    lung = kernel_series("lung", "LUNG")
    numeric = kernel_series("numeric", "B70")
    larger = kernel_series("larger", "STANDARD", rows=1024)

    assert filtering.select_best_series_by_criteria(
        {"tie": [numeric, lung], "larger": [lung, larger]},
        max_workers=1, show_progress=False,
    ) == {"tie": [lung], "larger": [larger]}
    assert filtering.select_best_series_by_criteria(
        {"study": [numeric, lung]}, criteria=["kernel"],
        max_workers=1, show_progress=False,
    ) == {"study": [numeric]}


def test_collect_existing_patient_ids_normalizes_multiple_roots(tmp_path):
    first_root = tmp_path / "data_nii"
    second_root = tmp_path / "down_the_road"
    for root, patient_id in (
        (first_root, " Existing Patient "),
        (second_root, "Second Patient"),
    ):
        metadata_path = root / "batch" / "case" / "dicom_metadata.txt"
        metadata_path.parent.mkdir(parents=True)
        metadata_path.write_text(
            f"(0010, 0020) Patient ID: {patient_id}\n",
            encoding="utf-8",
        )

    assert filtering.collect_existing_patient_ids((first_root, second_root)) == {
        "existing patient",
        "second patient",
    }


def test_map_excludes_patient_ids_found_in_configured_nas_roots(tmp_path, monkeypatch):
    study_uid = "1.2.3"
    series_path = tmp_path / "raw" / "batch" / study_uid / "series"
    series_path.mkdir(parents=True)
    for index in range(3):
        (series_path / f"{index}.dcm").touch()

    existing_root = tmp_path / "data_nii"
    metadata_path = existing_root / "batch" / "case" / "dicom_metadata.txt"
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_text(
        "(0010, 0020) Patient ID: Existing Patient\n",
        encoding="utf-8",
    )

    def fake_read_header(path, _specific_tags):
        dataset = Dataset()
        dataset.PatientID = " existing patient "
        dataset.SeriesDescription = "Chest"
        dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        dataset.ImagePositionPatient = [0, 0, int(Path(path).stem)]
        dataset.PixelSpacing = [0.7, 0.7]
        dataset.Rows = 512
        dataset.Columns = 512
        return dataset

    monkeypatch.setattr(filtering, "_read_dicom_header", fake_read_header)

    unfiltered = filtering.map_studies_to_valid_series(
        tmp_path / "raw",
        min_slices=3,
        max_workers=1,
        show_progress=False,
    )
    failure_report = tmp_path / "failure_report.json"
    filtered = filtering.map_studies_to_valid_series(
        tmp_path / "raw",
        min_slices=3,
        max_workers=1,
        show_progress=False,
        existing_patient_id_roots=(existing_root,),
        failure_report_json_path=failure_report,
    )

    assert unfiltered == {study_uid: [series_path]}
    assert filtered == {study_uid: []}
    report = json.loads(failure_report.read_text(encoding="utf-8"))
    assert report[study_uid]["series"][0]["reason"] == "patient_id_already_on_nas"
