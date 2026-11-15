import json

from openpyxl import load_workbook
from pydicom import Dataset

from dev_scripts import generate_raw_dicom_tier_report as report


def _header(position: float | None = None) -> Dataset:
    dataset = Dataset()
    dataset.SliceThickness = "1.0"
    dataset.PixelSpacing = [0.7, 0.7]
    dataset.ReconstructionDiameter = "400"
    dataset.KVP = "120"
    dataset.SpiralPitchFactor = 0.8
    dataset.PatientPosition = "FFS"
    dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    if position is not None:
        dataset.ImagePositionPatient = [0, 0, position]
    dataset.Rows = 512
    dataset.Columns = 512
    dataset.ConvolutionKernel = "B70"
    dataset.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    dataset.StudyDescription = "CT chest"
    dataset.SeriesDescription = "lung"
    dataset.ManufacturerModelName = "Scanner"
    dataset.Modality = "CT"
    return dataset


def test_geometry_uses_positions_and_marks_nonuniform_series():
    geometry = report.geometry_from_headers(
        [_header(0), _header(2), _header(4)],
        image_count=3,
    )
    assert geometry.slice_interval == 2
    assert geometry.scan_length == 4
    assert geometry.uniform is True
    assert geometry.interval_source == "ImagePositionPatient"

    nonuniform = report.geometry_from_headers(
        [_header(0), _header(2), _header(5)],
        image_count=3,
    )
    assert nonuniform.slice_interval == 2.5
    assert nonuniform.uniform is False


def test_geometry_uses_spacing_tag_only_as_nonuniform_fallback():
    header = _header()
    header.SpacingBetweenSlices = "3"
    geometry = report.geometry_from_headers([header], image_count=100)

    assert geometry.slice_interval == 3
    assert geometry.scan_length == 297
    assert geometry.uniform is False
    assert geometry.interval_source == "SpacingBetweenSlices"


def test_tier_boundaries_match_the_rules():
    assert report.eval_slice_thickness(1).tier == report.TIER_HIGH
    assert report.eval_slice_thickness(3).tier == report.TIER_MEDIUM
    assert report.eval_slice_thickness(3.001).tier == report.TIER_LOW
    assert report.eval_pixel_spacing([1.0, 1.0]).tier == report.TIER_HIGH
    assert report.eval_pixel_spacing([1.5, 1.0]).tier == report.TIER_MEDIUM
    assert report.eval_pixel_spacing([1.501, 1.0]).tier == report.TIER_LOW


def test_mapping_validation_retains_malformed_case_as_explicit_error(tmp_path):
    input_path = tmp_path / "selected.json"
    input_path.write_text(
        json.dumps({"1.2.3": ["/series/a", "/series/b"]}),
        encoding="utf-8",
    )

    selections = report.load_selections(input_path)

    assert selections == [
        report.CaseSelection(
            "1.2.3",
            None,
            "Mapping must contain exactly one selected series path",
        )
    ]


def test_case_row_and_report_outputs_preserve_selected_series(monkeypatch, tmp_path):
    selected_path = tmp_path / "raw" / "instances"
    selection = report.CaseSelection("1.2.3", selected_path)
    series_data = report.SeriesData(
        _header(0),
        report.SeriesGeometry(
            image_count=301,
            slice_interval=1,
            uniform=True,
            scan_length=300,
            interval_source="ImagePositionPatient",
        ),
        readable_header_count=301,
    )
    monkeypatch.setattr(report, "read_series_data", lambda _path: series_data)

    row = report.build_case_row(selection)
    assert row["selected_series_path"] == str(selected_path)
    assert row["final_tier"] == report.TIER_HIGH
    assert row["number_of_images_value"] == "301"

    input_path = tmp_path / "selected.json"
    input_path.write_text(json.dumps({"1.2.3": [str(selected_path)]}), encoding="utf-8")
    nas_root = tmp_path / "nas"
    nas_root.mkdir()
    rows, csv_path, xlsx_path = report.generate_report(
        input_path,
        tmp_path / "output",
        nas_data_roots=(nas_root,),
        max_workers=1,
    )

    assert rows == [row]
    assert csv_path.is_file()
    workbook = load_workbook(xlsx_path, read_only=True)
    assert workbook.sheetnames == ["Cases", "Summary", "Rules"]
    assert workbook["Cases"][2][0].value == "1.2.3"


def test_patient_id_overlap_uses_audit_normalization(monkeypatch, tmp_path):
    header = _header(0)
    header.PatientID = " Existing-Patient "
    series_data = report.SeriesData(
        header,
        report.SeriesGeometry(300, 1, True, 299, "ImagePositionPatient"),
        readable_header_count=300,
    )
    monkeypatch.setattr(report, "read_series_data", lambda _path: series_data)

    row = report.build_case_row(
        report.CaseSelection("1.2.3", tmp_path / "instances"),
        {"existing-patient"},
    )

    assert row["dicom_patient_id"] == "Existing-Patient"
    assert row["patient_id_overlap"] == "true"


def test_collect_nas_patient_ids_combines_all_configured_roots(tmp_path):
    first_root = tmp_path / "data_nii"
    second_root = tmp_path / "down_the_road"
    for root, patient in ((first_root, "Existing Patient"), (second_root, "Second Patient")):
        metadata_path = root / "batch" / "1.2.3" / "dicom_metadata.txt"
        metadata_path.parent.mkdir(parents=True)
        metadata_path.write_text(f"(0010, 0020) Patient ID: {patient}\n", encoding="utf-8")

    assert report.collect_nas_patient_ids((first_root, second_root)) == {
        "existing patient",
        "second patient",
    }
