import csv
from collections import Counter
from threading import Barrier
import json
from copy import deepcopy
from pathlib import Path

import pytest
from pydicom import Dataset, FileMetaDataset, dcmwrite
from pydicom.uid import ExplicitVRLittleEndian

from rsip.scripts.dataset_preparation import raw_dicom_tiers as tiers
from rsip.scripts.dataset_preparation import filter_raw_dicoms as filtering


def read_filter_report(output, stage="tier"):
    path = output.with_name(f"{output.stem}_{stage}_filter_report.csv")
    assert not path.with_suffix(".json").exists()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == sorted(row["case_id"] for row in rows)
    return rows


@pytest.fixture
def make_series(tmp_path):
    def create(name="1.2.3", positions=(0, 1, 2), missing=(), **attributes):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        for index, position in enumerate(positions):
            header = Dataset()
            header.file_meta = FileMetaDataset()
            header.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            header.SliceThickness = 1
            header.PixelSpacing = [0.7, 0.7]
            header.KVP = 120
            header.SpiralPitchFactor = 0.8
            header.PatientPosition = "HFS"
            header.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            if position is not None:
                header.ImagePositionPatient = [0, 0, position]
            header.Rows = 512
            header.Columns = 512
            header.Modality = "CT"
            header.PatientID = "patient"
            for tag, value in attributes.items():
                setattr(header, tag, value)
            for tag in missing:
                delattr(header, tag)
            dcmwrite(folder / f"{index:04}.dcm", header)
        return folder

    return create


@pytest.mark.parametrize("thickness,expected", [
    (1, tiers.HIGH), (1.00005, tiers.HIGH), (1.001, tiers.MEDIUM),
    (3, tiers.MEDIUM), (3.00005, tiers.MEDIUM), (3.001, tiers.LOW),
])
def test_thickness_boundaries(make_series, thickness, expected):
    assert tiers.evaluate_series_tier(make_series(SliceThickness=thickness)) == expected


@pytest.mark.parametrize("spacing,expected", [
    ([1, 1], tiers.HIGH), ([1.00005, 1], tiers.HIGH),
    ([1.001, 0.7], tiers.MEDIUM), ([1.5, 1], tiers.MEDIUM),
    ([1.50005, 1], tiers.MEDIUM), ([1.501, 1], tiers.LOW),
    ([None, 1.6], tiers.LOW), ([None, 0.7], tiers.NOT_EVALUATED),
    ([0, 0.7], tiers.NOT_EVALUATED), ([0.7], tiers.NOT_EVALUATED),
])
def test_pixel_spacing_boundaries(spacing, expected):
    assert tiers._pixel_spacing_tier(spacing).tier == expected


@pytest.mark.parametrize("attributes", [
    {"SliceThickness": 3.1},
    {"PixelSpacing": [1.6, 0.7]},
    {"PixelSpacing": [0.99, 0.99]},  # 506.88 mm FOV
    {"KVP": 99}, {"KVP": 151},
    {"SpiralPitchFactor": 1.501},
    {"PatientPosition": "HFP"},
    {"ImageOrientationPatient": [0, 1, 0, 1, 0, 0]},
    {"Rows": 768}, {"Columns": 256},
    {"ContrastBolusAgent": "Iodine"}, {"ContrastBolusRoute": "IV"},
    {"SeriesDescription": "PET/CT"}, {"StudyDescription": "PET scan"},
    {"ManufacturerModelName": "PETCT"}, {"ImageType": ["DERIVED", "PET"]},
    {"Modality": "MR"},
])
def test_confirmed_exclusions(make_series, attributes):
    assert tiers.evaluate_series_tier(make_series(**attributes)) == tiers.LOW


@pytest.mark.parametrize("missing", [
    "SliceThickness", "PixelSpacing", "KVP", "SpiralPitchFactor",
    "PatientPosition", "ImageOrientationPatient", "Rows", "Columns", "Modality",
])
def test_missing_required_attributes(make_series, missing):
    assert tiers.evaluate_series_tier(make_series(missing=(missing,))) == tiers.NOT_EVALUATED


@pytest.mark.parametrize("attributes", [
    {"SliceThickness": 0}, {"PixelSpacing": [float("nan"), 0.7]},
    {"KVP": ""}, {"SpiralPitchFactor": -1},
    {"PatientPosition": "UNKNOWN"}, {"ImageOrientationPatient": [1, 0]},
    {"Rows": 0}, {"ContrastBolusAgent": "n/a"}, {"ContrastBolusRoute": "unknown"},
])
def test_invalid_or_ambiguous_evidence(make_series, attributes):
    assert tiers.evaluate_series_tier(make_series(**attributes)) == tiers.NOT_EVALUATED


def test_low_overrides_unknown_and_unknown_overrides_medium(make_series):
    excluded = make_series("excluded", missing=("KVP",), SliceThickness=4)
    unknown = make_series("unknown", missing=("KVP",), SliceThickness=2)
    assert tiers.evaluate_series_tier(excluded) == tiers.LOW
    assert tiers.evaluate_series_tier(unknown) == tiers.NOT_EVALUATED


@pytest.mark.parametrize("attributes", [
    {"KVP": 100}, {"KVP": 150}, {"SpiralPitchFactor": 1.5},
    {"PatientPosition": "FFS"}, {"ReconstructionDiameter": 999},
    {"ContrastBolusAgent": ""}, {"ContrastBolusAgent": "None"},
    {"ContrastBolusAgent": "no contrast", "ContrastBolusRoute": "0"},
])
def test_accepted_metadata_and_geometry_fov_precedence(make_series, attributes):
    assert tiers.evaluate_series_tier(make_series(**attributes)) == tiers.HIGH


@pytest.mark.parametrize("row_sign,column_sign", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_all_supported_axial_orientations(make_series, row_sign, column_sign):
    path = make_series(ImageOrientationPatient=[row_sign, 0, 0, 0, column_sign, 0])
    assert tiers.evaluate_series_tier(path) == tiers.HIGH


@pytest.mark.parametrize("positions,thickness,expected", [
    ((2, 1, 0), 1, tiers.HIGH),
    ((0, 0.5, 1), 1, tiers.HIGH),  # Overlap
    ((0, 2, 4), 1, tiers.LOW),  # Gaps
    ((0, 1, 3), 2, tiers.LOW),  # Irregular spacing
    ((0, 0, 1), 1, tiers.LOW),  # Duplicate positions
    ((0, None, 1), 1, tiers.NOT_EVALUATED),
    ((0, None, 2), 1, tiers.NOT_EVALUATED),
    ((0, 1, None, 3), 1, tiers.NOT_EVALUATED),
    ((None, None, None), 1, tiers.NOT_EVALUATED),
    ((0,), 1, tiers.NOT_EVALUATED),
    ((0, 1, 2.1), 2, tiers.MEDIUM),  # Within the filter's spacing tolerance
])
def test_slice_geometry(make_series, positions, thickness, expected):
    path = make_series(positions=positions, SliceThickness=thickness)
    assert tiers.evaluate_series_tier(path) == expected


def test_spacing_tag_cannot_certify_uniformity_but_can_confirm_gaps(make_series):
    unverified = make_series("unverified", positions=(None,) * 3, SpacingBetweenSlices=1)
    gaps = make_series("gaps", positions=(None,) * 3, SpacingBetweenSlices=2)
    assert tiers.evaluate_series_tier(unverified) == tiers.NOT_EVALUATED
    assert tiers.evaluate_series_tier(gaps) == tiers.LOW


@pytest.mark.parametrize("count,expected", [(2, tiers.HIGH), (1200, tiers.HIGH), (1201, tiers.LOW)])
def test_actual_series_image_count(make_series, count, expected):
    assert tiers.evaluate_series_tier(make_series(positions=range(count))) == expected


def test_missing_empty_and_unreadable_series(tmp_path, monkeypatch):
    assert tiers.evaluate_series_tier(tmp_path / "missing") == tiers.NOT_EVALUATED
    assert tiers.evaluate_series_tier(tmp_path) == tiers.NOT_EVALUATED
    (tmp_path / "broken.dcm").write_bytes(b"broken")

    def unreadable(*args, **kwargs):
        raise OSError("Unreadable header")

    monkeypatch.setattr(tiers.pydicom, "dcmread", unreadable)
    assert tiers.evaluate_series_tier(tmp_path) == tiers.NOT_EVALUATED


def test_unreadable_slice_prevents_certification(make_series, monkeypatch):
    path = make_series()
    original_read = tiers.pydicom.dcmread

    def read(file_path, **kwargs):
        if file_path.name == "0001.dcm":
            raise OSError("Unreadable slice")
        return original_read(file_path, **kwargs)

    monkeypatch.setattr(tiers.pydicom, "dcmread", read)
    # An unreadable slice can account for the apparent gap between remaining positions.
    assert tiers.evaluate_series_tier(path) == tiers.NOT_EVALUATED
    excluded = make_series("excluded", SliceThickness=4)
    assert tiers.evaluate_series_tier(excluded) == tiers.LOW


def test_fov_fallbacks(make_series):
    reconstruction = make_series("fov", missing=("PixelSpacing",), ReconstructionFieldOfView=[400, 501])
    diameter = make_series("diameter", missing=("PixelSpacing",), ReconstructionDiameter=501)
    assert tiers.evaluate_series_tier(reconstruction) == tiers.LOW
    assert tiers.evaluate_series_tier(diameter) == tiers.LOW


def test_csv_contains_sorted_rows_for_ties_and_both_layouts(make_series, tmp_path):
    direct = make_series("1.2.3", SliceThickness=2)
    instances = make_series("1.2.4/instances")
    mapping = {"case-b": [direct], "case-a": [instances.parent, direct], "empty": []}
    output = tmp_path / "output" / "tiers.csv"
    tiers.write_series_tier_csv(mapping, output)

    with output.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "case_id", "chosen_series_id", "tier_rank",
            "low_reasons", "medium_reasons", "unverified_reasons",
            "state", "zipcode",
        ]
        rows = list(reader)
        assert all(row["state"] == row["zipcode"] == "" for row in rows)
        assert [[row[key] for key in ("case_id", "chosen_series_id", "tier_rank")]
                for row in rows] == [
            ["case-a", "1.2.3", "Medium"],
            ["case-a", "1.2.4", "High"],
            ["case-b", "1.2.3", "Medium"],
        ]
        assert rows[0]["medium_reasons"] == "Slice Thickness: Value 2 mm is > 1 mm and <= 3 mm"
        assert rows[0]["low_reasons"] == rows[0]["unverified_reasons"] == ""
        assert rows[1]["low_reasons"] == rows[1]["medium_reasons"] == rows[1]["unverified_reasons"] == ""
    assert tiers.evaluate_series_tier(instances) == tiers.HIGH
    tiers.write_series_tier_csv({"case-a": [instances]}, output)
    assert output.read_text().splitlines()[1] == "case-a,1.2.4,High,,,,,"


def test_empty_mapping_writes_header_and_missing_series_retains_row(tmp_path):
    output = tmp_path / "tiers.csv"
    tiers.write_series_tier_csv({}, output)
    assert output.read_text() == (
        "case_id,chosen_series_id,tier_rank,low_reasons,medium_reasons,"
        "unverified_reasons,state,zipcode\n"
    )
    tiers.write_series_tier_csv({"case": [tmp_path / "missing"]}, output)
    with output.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["tier_rank"] == tiers.NOT_EVALUATED
    assert row["unverified_reasons"] == "DICOM metadata: Selected series folder is missing"


@pytest.mark.parametrize(("source_rows", "state", "zipcode"), [
    ([("case", "New York", "00567-1234")], "NY", "005"),
    ([("other-case", "GA", "301")], "", ""),
    ([("case", "", "")], "", ""),
    ([("case", "NY", "005"), ("case", "GA", "005")], "", "005"),
    ([("case", "NY", "005"), ("case", "NY", "301")], "NY", ""),
    ([("case", "NY", "005"), ("case", "NY", "invalid")], "NY", ""),
])
def test_csv_uses_unambiguous_shared_geography(
    make_series, tmp_path, source_rows, state, zipcode,
):
    metadata_folder = tmp_path / "metadata"
    metadata_folder.mkdir()
    with (metadata_folder / "source.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "state", "zipcode"])
        writer.writerows(source_rows)
    first, second = make_series("first"), make_series("second")
    output = tmp_path / "tiers.csv"
    tiers.write_series_tier_csv(
        {"case": [second, first], "excluded": []}, output,
        metadata_folder=metadata_folder, show_progress=False,
    )
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["chosen_series_id"] for row in rows] == ["first", "second"]
    assert all(row["case_id"] == "case" for row in rows)
    assert [(row["state"], row["zipcode"]) for row in rows] == [(state, zipcode)] * 2
    assert (metadata_folder / "all_metadata_by_case.json").exists()


def test_csv_metadata_folder_errors_and_empty_sources(tmp_path):
    metadata_folder = tmp_path / "metadata"
    output = tmp_path / "tiers.csv"
    with pytest.raises(FileNotFoundError, match="Metadata folder not found"):
        tiers.write_series_tier_csv({}, output, metadata_folder=metadata_folder)
    assert not output.exists()
    metadata_folder.mkdir()
    tiers.write_series_tier_csv(
        {}, output, metadata_folder=metadata_folder, show_progress=False,
    )
    with output.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames[-2:] == ["state", "zipcode"]
        assert list(reader) == []


def test_csv_keeps_all_reason_groups_when_low_overrides_unknown(make_series, tmp_path):
    path = make_series(missing=("KVP",), SliceThickness=2, ContrastBolusAgent="Iodine, IV")
    output = tmp_path / "tiers.csv"
    tiers.write_series_tier_csv({"case": [path]}, output)
    with output.open(newline="") as handle:
        row = next(csv.DictReader(handle))

    assert row["tier_rank"] == tiers.LOW
    assert row["low_reasons"] == "Contrast Agent: Contrast recorded: agent=iodine, iv"
    assert "Slice Thickness: Value 2 mm" in row["medium_reasons"]
    assert "kVp: Missing or invalid" in row["unverified_reasons"]


@pytest.mark.parametrize("positions,expected_reason", [
    ((0, 0, 1), "Duplicate slice positions"),
    ((0, 2, 4), "Interval 2 mm exceeds thickness 1 mm"),
    ((0, 1, 3), "Nonuniform slice intervals"),
    ((0, None, 2), "Incomplete slice positions (2/3)"),
    ((None, None, None), "Uniform spacing and absence of gaps unverified"),
])
def test_geometry_reasons_identify_the_problem(make_series, positions, expected_reason):
    details = tiers.evaluate_series_details(make_series(positions=positions))
    assert expected_reason in details["low_reasons"] + details["unverified_reasons"]
    assert "Spacing between Slices / Overlap:" in details["low_reasons"] + details["unverified_reasons"]


def test_multiple_exclusion_reasons_include_observed_values(make_series):
    path = make_series(SliceThickness=4, KVP=80, PatientPosition="HFP", Rows=256)
    details = tiers.evaluate_series_details(path)
    assert details["tier_rank"] == tiers.LOW
    for reason in ("Slice Thickness: Value 4 mm exceeds 3 mm", "kVp: Value 80 is below 100",
                   "Patient Position: Unsupported value 'HFP'", "Image Size (Matrix): Matrix 256"):
        assert reason in details["low_reasons"]


def test_unreadable_and_empty_series_have_reviewable_reasons(tmp_path, monkeypatch):
    assert "no DICOM files" in tiers.evaluate_series_details(tmp_path)["unverified_reasons"]
    (tmp_path / "broken.dcm").touch()

    def unreadable(*args, **kwargs):
        raise OSError("Unreadable header")

    monkeypatch.setattr(tiers.pydicom, "dcmread", unreadable)
    details = tiers.evaluate_series_details(tmp_path)
    assert details["tier_rank"] == tiers.NOT_EVALUATED
    assert "No readable DICOM headers" in details["unverified_reasons"]


def test_parallel_tier_evaluation_is_reused_for_csv(make_series, tmp_path, monkeypatch, capsys):
    barrier = Barrier(2)
    calls = []

    def evaluate(path):
        calls.append(path)
        barrier.wait(timeout=5)  # Both selected series must run concurrently.
        return {"tier_rank": tiers.HIGH, "low_reasons": "",
                "medium_reasons": "", "unverified_reasons": ""}

    monkeypatch.setattr(tiers, "evaluate_series_details", evaluate)
    first, second = make_series("a"), make_series("b")
    mapping = {"case": [first, second, first], "empty": []}
    cache = {}
    selected = filtering.select_best_series_by_criteria(
        mapping, criteria=[], minimal_tier="High", max_workers=2,
        show_progress=True, tier_evaluation_cache=cache,
    )
    assert selected == mapping
    assert Counter(calls) == {first: 1, second: 1}
    output = capsys.readouterr().out
    assert "Tier evaluation: 0/2 series (2 workers)" in output
    assert "Tier evaluation: 2/2 series (2 workers)" in output

    metadata_folder = tmp_path / "metadata"
    metadata_folder.mkdir()
    (metadata_folder / "source.csv").write_text(
        "case_id,state,zipcode\ncase,New York,005\n", encoding="utf-8",
    )
    csv_path = tmp_path / "tiers.csv"
    tiers.write_series_tier_csv(
        selected, csv_path, evaluation_cache=cache, show_progress=False,
        metadata_folder=metadata_folder,
    )
    assert Counter(calls) == {first: 1, second: 1}
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all((row["state"], row["zipcode"]) == ("NY", "005") for row in rows)
    assert capsys.readouterr().out == ""


def test_tier_progress_can_be_disabled_and_results_are_fresh(make_series, monkeypatch, capsys):
    path = make_series()
    original_evaluate = tiers.evaluate_series_details
    calls = []

    def evaluate(series_path):
        calls.append(series_path)
        return original_evaluate(series_path)

    monkeypatch.setattr(tiers, "evaluate_series_details", evaluate)
    for _ in range(2):
        filtering.select_best_series_by_criteria(
            {"case": [path]}, criteria=[], minimal_tier="High", max_workers=1,
            show_progress=False,
        )
    assert calls == [path, path]  # No persistent cache across independent runs.
    assert "Tier evaluation:" not in capsys.readouterr().out


def test_tier_evaluation_error_identifies_series(monkeypatch):
    def evaluate(path):
        raise ValueError("bad metadata")

    monkeypatch.setattr(tiers, "evaluate_series_details", evaluate)
    with pytest.raises(RuntimeError, match="Tier evaluation failed for a: bad metadata"):
        tiers.filter_mapping_by_minimal_tier(
            {"case": ["a"]}, "High", max_workers=1, show_progress=False,
        )


@pytest.mark.parametrize("minimum,accepted", [
    (" High ", {tiers.HIGH}),
    ("mEdIuM", {tiers.HIGH, tiers.MEDIUM}),
    ("low", {tiers.HIGH, tiers.MEDIUM, tiers.LOW}),
    (" NOT EVALUATED ", {tiers.HIGH, tiers.MEDIUM, tiers.LOW, tiers.NOT_EVALUATED}),
])
@pytest.mark.parametrize("actual_tier", [tiers.HIGH, tiers.MEDIUM, tiers.LOW, tiers.NOT_EVALUATED])
def test_minimum_tier_threshold_matrix(make_series, minimum, accepted, actual_tier):
    attributes = {
        tiers.HIGH: {}, tiers.MEDIUM: {"SliceThickness": 2},
        tiers.LOW: {"SliceThickness": 4}, tiers.NOT_EVALUATED: {"missing": ("KVP",)},
    }
    path = make_series(**attributes[actual_tier])
    result = filtering.select_best_series_by_criteria(
        {"case": [path]}, criteria=[], minimal_tier=minimum, show_progress=False,
    )
    assert result == {"case": [path] if actual_tier in accepted else []}


def test_minimum_tier_mixed_ties_report_and_input_immutability(make_series, tmp_path):
    high = make_series("high")
    medium = make_series("medium", SliceThickness=2)
    low = make_series("low", SliceThickness=4)
    separate_low = make_series("separate_low", PatientID="other", SliceThickness=4)
    unknown = make_series("unknown", PatientID="unknown", missing=("KVP",))
    mapping = {"mixed": [str(high), medium, low], "low": [separate_low], "unknown": [unknown], "empty": []}
    original = deepcopy(mapping)
    output = tmp_path / "new" / "best.json"
    result = filtering.select_best_series_by_criteria(
        mapping, criteria=[], minimal_tier=" medium ", output_json_path=output,
        show_progress=False,
    )
    assert result == {"mixed": [high, medium], "low": [], "unknown": [], "empty": []}
    assert mapping == original
    assert all(result[case] is not mapping[case] for case in mapping)
    assert json.loads(output.read_text()) == {
        case: [str(path) for path in paths] for case, paths in result.items()
    }
    rows = read_filter_report(output)
    assert len(rows) == 6  # Five series and a placeholder for the empty case.
    assert all(row["minimal_tier"] == "Medium" for row in rows)
    assert Counter(row["tier_rank"] for row in rows if row["series_path"]) == {
        "High": 1, "Medium": 1, "Low": 2, "Not evaluated": 1,
    }
    assert Counter(row["series_decision"] for row in rows if row["series_path"]) == {
        "kept": 2, "excluded": 3,
    }
    mixed = [row for row in rows if row["case_id"] == "mixed"]
    assert all(row["case_decision"] == "kept" for row in mixed)
    assert all(row["input_series_count"] == "3" and row["output_series_count"] == "2" for row in mixed)
    assert {row["series_decision"] for row in mixed} == {"kept", "excluded"}
    by_case = {row["case_id"]: row for row in rows}
    assert by_case["low"]["case_reason_code"] == "below_minimal_tier"
    assert "Slice Thickness" in by_case["low"]["low_reasons"]
    assert "kVp" in by_case["unknown"]["unverified_reasons"]
    assert by_case["empty"]["case_reason_code"] == "no_selected_series"
    assert by_case["empty"]["series_path"] == by_case["empty"]["series_decision"] == ""


def test_minimum_tier_runs_after_selection_without_replacement(make_series, tmp_path):
    high = make_series("high", ConvolutionKernel="B30")
    low = make_series("low", ConvolutionKernel="B70", SliceThickness=4)
    output = tmp_path / "best.json"
    result = filtering.select_best_series_by_criteria(
        {"case": [high, low]}, criteria=["kernel"], minimal_tier="Medium",
        output_json_path=output, max_workers=1, show_progress=False,
    )
    assert result == {"case": []}
    rows = read_filter_report(output)
    assert len(rows) == 1
    assert rows[0]["input_series_count"] == "1"
    assert rows[0]["series_path"] == str(low)


def test_minimum_tier_applies_to_manual_override(make_series):
    high = make_series("high", ConvolutionKernel="B70")
    low = make_series("low", ConvolutionKernel="B30", SliceThickness=4)
    assert filtering.select_best_series_by_criteria(
        {"case": [high, low]}, criteria=["kernel"], manual_best_series={"case": str(low)},
        minimal_tier="High", max_workers=1, show_progress=False,
    ) == {"case": []}


def test_disabled_minimum_tier_adds_no_evaluation_or_report(make_series, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Disabled minimum tier must not evaluate any series")

    monkeypatch.setattr(tiers, "evaluate_series_details", forbidden)
    output = tmp_path / "best.json"
    series = make_series()
    mapping = {"case": [series]}
    assert filtering.select_best_series_by_criteria(
        mapping, criteria=[], output_json_path=output, minimal_tier=None,
    ) == {"case": [series]}
    report = tmp_path / "best_tier_filter_report.csv"
    assert not report.exists()
    assert tiers.filter_mapping_by_minimal_tier(mapping, None, report_output_path=report) == {
        "case": [series],
    }
    assert not report.exists()


@pytest.mark.parametrize("value", ["invalid", "", "None", 1, False, []])
def test_invalid_minimum_tier_fails_before_processing(value, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid threshold must fail before processing")

    monkeypatch.setattr(filtering, "DatasetZipFilter", forbidden)
    monkeypatch.setattr(filtering, "_resolve_series_criteria", forbidden)
    with pytest.raises(ValueError, match="minimal_tier"):
        filtering.select_best_series_by_criteria(
            {"case": ["series"]}, minimal_tier=value, dataset_split="train", metadata_folder="missing",
        )


def test_empty_mapping_with_enabled_minimum_tier_writes_empty_report(tmp_path):
    output = tmp_path / "best.json"
    assert filtering.select_best_series_by_criteria(
        {}, minimal_tier="High", output_json_path=output,
    ) == {}
    assert json.loads(output.read_text()) == {}
    assert read_filter_report(output) == []


def test_minimum_tier_precedes_geography_prompts_and_final_exports(make_series, tmp_path, monkeypatch):
    high = make_series("high")
    geo_high = make_series("geo_high", PatientID="geo")
    low = make_series("low", PatientID="low", SliceThickness=4)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "cases.csv").write_text(
        "case_id,site,zipcode\ntier_rejected,,777\ngeo_rejected,segmed_99,342\nkept,segmed_10,005\n"
    )
    test_path = tmp_path / "test_set_zips.csv"
    train_path = tmp_path / "train_set_zips.csv"
    test_path.write_text("site,zipcode,state\nsegmed_10,005,\n")
    train_path.write_text("site,zipcode,state\nsegmed_99,342,\n")
    before = (test_path.read_bytes(), train_path.read_bytes())
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Rejected cases must not prompt"))
    output = tmp_path / "best.json"
    result = filtering.select_best_series_by_criteria(
        {"tier_rejected": [low], "geo_rejected": [geo_high], "kept": [high]}, criteria=[],
        minimal_tier="Medium", dataset_split="test", metadata_folder=metadata,
        test_set_zips_path=test_path, train_set_zips_path=train_path,
        prompt_for_new_rules=True, output_json_path=output,
    )
    assert result == {"tier_rejected": [], "geo_rejected": [], "kept": [high]}
    assert json.loads(output.read_text()) == {"tier_rejected": [], "geo_rejected": [], "kept": [str(high)]}
    assert before == (test_path.read_bytes(), train_path.read_bytes())
    tier_rows = read_filter_report(output)
    assert sum(row["case_decision"] == "kept" for row in tier_rows) == 2  # Before geography filtering.
    zip_report = {row["case_id"]: row for row in read_filter_report(output, "zip")}
    assert all(row["reason_code"] != "new_rule_required" for row in zip_report.values())
    assert zip_report["tier_rejected"]["input_series_count"] == "0"
    assert zip_report["tier_rejected"]["decision"] == "skipped"
    assert Counter(row["decision"] for row in zip_report.values()) == {
        "kept": 1, "excluded": 1, "skipped": 1,
    }
    assert zip_report["geo_rejected"]["decision"] == "excluded"
    tier_csv = tmp_path / "best_tiers.csv"
    tiers.write_series_tier_csv(result, tier_csv)
    with tier_csv.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert (rows[0]["case_id"], rows[0]["tier_rank"]) == ("kept", "High")


@pytest.mark.parametrize("lower,higher", [
    (tiers.NOT_EVALUATED, tiers.LOW), (tiers.NOT_EVALUATED, tiers.MEDIUM),
    (tiers.NOT_EVALUATED, tiers.HIGH), (tiers.LOW, tiers.MEDIUM),
    (tiers.LOW, tiers.HIGH), (tiers.MEDIUM, tiers.HIGH),
])
def test_patient_dedup_prefers_higher_selected_tier(make_series, lower, higher):
    attributes = {
        tiers.HIGH: {}, tiers.MEDIUM: {"SliceThickness": 2},
        tiers.LOW: {"SliceThickness": 4}, tiers.NOT_EVALUATED: {"missing": ("KVP",)},
    }
    first = make_series("first", **attributes[lower])
    second = make_series("second", **attributes[higher])

    assert filtering.select_best_series_by_criteria(
        {"1": [first], "2": [second]}, criteria=[], show_progress=False,
    ) == {"1": [], "2": [second]}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_patient_dedup_equal_tiers_use_lexicographic_study_uid(
    make_series, reverse, workers,
):
    first, second = make_series("first"), make_series("second")
    items = [("2", [second]), ("10", [first])]
    mapping = dict(reversed(items) if reverse else items)

    assert filtering.select_best_series_by_criteria(
        mapping, max_workers=workers, show_progress=False,
    ) == {"2": [], "10": [first]}


def test_patient_dedup_normalizes_ids_keeps_tied_series_and_reports(
    make_series, tmp_path, monkeypatch,
):
    high = make_series("raw-a/high/instances", PatientID=" Patient ")
    low = make_series("raw-a/low", PatientID="PATIENT", SliceThickness=4)
    medium = make_series("raw-b/medium", PatientID="patient", SliceThickness=2)
    unique = make_series("unique", PatientID="different")
    mapping = {"a": [medium], "b": [str(high.parent), low], "unique": [unique], "empty": []}
    original = deepcopy(mapping)
    output = tmp_path / "nested" / "best.json"
    original_evaluate = tiers.evaluate_series_details
    calls = []

    def evaluate(path):
        calls.append(path)
        return original_evaluate(path)

    monkeypatch.setattr(tiers, "evaluate_series_details", evaluate)
    result = filtering.select_best_series_by_criteria(
        mapping, criteria=[], output_json_path=output, show_progress=False,
    )

    assert result == {"a": [], "b": [high.parent, low], "unique": [unique], "empty": []}
    assert mapping == original
    assert all(result[uid] is not mapping[uid] for uid in mapping)
    assert Counter(calls) == {high.parent: 1, low: 1, medium: 1}
    assert json.loads(output.read_text()) == {
        uid: [str(path) for path in paths] for uid, paths in result.items()
    }
    report = json.loads(output.with_name("best_patient_dedup_report.json").read_text())
    assert report["summary"] == {
        "input_cases": 4, "kept_cases": 2, "excluded_cases": 1, "empty_cases": 1,
        "duplicate_patient_ids": 1, "duplicate_cases_excluded": 1,
        "missing_patient_id_cases": 0, "conflicting_patient_id_cases": 0,
        "input_series": 4, "kept_series": 3, "excluded_series": 1,
    }
    assert report["studies"]["a"]["reason"] == "duplicate_patient_id"
    assert report["studies"]["a"]["winner_study_uid"] == "b"
    assert report["studies"]["a"]["tier_rank"] == tiers.MEDIUM
    winner = report["studies"]["b"]
    assert winner["patient_id"] == "patient"
    assert winner["reason"] == "highest_tier"
    assert winner["winner_study_uid"] == "b"
    assert winner["tier_rank"] == tiers.HIGH
    assert [series["tier_rank"] for series in winner["series"]] == [tiers.HIGH, tiers.LOW]
    assert report["studies"]["unique"]["reason"] == "unique_patient"
    assert report["studies"]["unique"]["tier_rank"] is None
    assert report["studies"]["empty"]["decision"] == "skipped"


@pytest.mark.parametrize("attributes", [
    {"missing": ("PatientID",)}, {"PatientID": ""},
    {"PatientID": "   "}, {"PatientID": None},
])
def test_patient_dedup_excludes_entire_study_with_missing_selected_id(
    make_series, tmp_path, monkeypatch, attributes,
):
    known = make_series("known")
    missing = make_series("missing", **attributes)

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid identities and singleton patients must not need tier evaluation")

    monkeypatch.setattr(tiers, "evaluate_series_details", forbidden)
    output = tmp_path / "best.json"
    result = filtering.select_best_series_by_criteria(
        {"missing": [known, missing], "known": [known], "empty": []},
        criteria=[], output_json_path=output, show_progress=False,
    )
    assert result == {"missing": [], "known": [known], "empty": []}
    report = json.loads(output.with_name("best_patient_dedup_report.json").read_text())
    assert report["studies"]["missing"]["reason"] == "missing_patient_id"
    assert report["summary"]["missing_patient_id_cases"] == 1
    assert report["summary"]["duplicate_patient_ids"] == 0


def test_patient_dedup_reports_conflicting_and_unreadable_ids(make_series, tmp_path, monkeypatch):
    first = make_series("first", PatientID="first")
    second = make_series("second", PatientID="second")
    broken = make_series("broken")
    original_read = filtering._read_dicom_header

    def read(path, tags):
        return None if path.parent == broken else original_read(path, tags)

    monkeypatch.setattr(filtering, "_read_dicom_header", read)
    output = tmp_path / "best.json"
    assert filtering.select_best_series_by_criteria(
        {"conflict": [first, second], "unreadable": [broken]}, criteria=[],
        output_json_path=output, show_progress=False,
    ) == {"conflict": [], "unreadable": []}
    report = json.loads(output.with_name("best_patient_dedup_report.json").read_text())
    assert report["studies"]["conflict"]["reason"] == "conflicting_patient_ids"
    assert report["studies"]["unreadable"]["reason"] == "missing_patient_id"
    assert report["summary"]["conflicting_patient_id_cases"] == 1
    assert report["summary"]["missing_patient_id_cases"] == 1


@pytest.mark.parametrize("first_patient_id,expected", [(" Patient ", "patient"), (" ", None)])
def test_patient_id_uses_first_readable_header_in_sorted_order(
    tmp_path, monkeypatch, first_patient_id, expected,
):
    for name in ("3.dcm", "1.dcm", "2.dcm"):
        (tmp_path / name).touch()
    calls = []

    def read(path, tags):
        calls.append(path.name)
        assert tags == ("PatientID",)
        if path.name == "1.dcm":
            return None
        header = Dataset()
        header.PatientID = first_patient_id
        return header

    monkeypatch.setattr(filtering, "_read_dicom_header", read)
    assert filtering._read_series_patient_id(tmp_path) == expected
    assert calls == ["1.dcm", "2.dcm"]


@pytest.mark.parametrize("selection", ["default", "custom", "manual"])
def test_patient_dedup_compares_only_series_surviving_selection(
    make_series, monkeypatch, selection,
):
    high = make_series(
        "high", positions=range(2) if selection == "default" else range(3),
        ConvolutionKernel="B30" if selection == "custom" else "B70",
    )
    low = make_series(
        "low", SliceThickness=4,
        ConvolutionKernel="B70" if selection == "custom" else "B30",
    )
    medium = make_series("medium", SliceThickness=2)
    calls = []
    original_evaluate = tiers.evaluate_series_details

    def evaluate(path):
        calls.append(path)
        return original_evaluate(path)

    monkeypatch.setattr(tiers, "evaluate_series_details", evaluate)
    assert filtering.select_best_series_by_criteria(
        {"first": [high, low], "second": [medium]},
        criteria=None if selection == "default" else ["kernel"],
        manual_best_series={"first": str(low)} if selection == "manual" else None,
        show_progress=False,
    ) == {"first": [], "second": [medium]}
    assert Counter(calls) == {low: 1, medium: 1}


@pytest.mark.parametrize("supply_cache", [False, True])
def test_patient_dedup_tiers_are_reused_by_later_filter_and_export(
    make_series, tmp_path, monkeypatch, capsys, supply_cache,
):
    high = make_series("high")
    low = make_series("low", SliceThickness=4)
    unique = make_series("unique", PatientID="other")
    calls = []
    original_evaluate = tiers.evaluate_series_details

    def evaluate(path):
        calls.append(path)
        return original_evaluate(path)

    monkeypatch.setattr(tiers, "evaluate_series_details", evaluate)
    cache = {} if supply_cache else None
    result = filtering.select_best_series_by_criteria(
        {"high": [high], "low": [low], "unique": [unique]}, criteria=[],
        minimal_tier="High", tier_evaluation_cache=cache, show_progress=False,
    )
    assert result == {"high": [high], "low": [], "unique": [unique]}
    assert Counter(calls) == {high: 1, low: 1, unique: 1}
    assert "Patient ID scan" not in capsys.readouterr().out
    if supply_cache:
        tiers.write_series_tier_csv(
            result, tmp_path / "tiers.csv", evaluation_cache=cache, show_progress=False,
        )
        assert Counter(calls) == {high: 1, low: 1, unique: 1}


def test_patient_lookup_is_cached_per_path_and_fresh_each_call(make_series, monkeypatch):
    path = make_series()
    original_read = filtering._read_dicom_header
    calls = []

    def read(file_path, tags):
        if tags == ("PatientID",):
            calls.append(file_path)
        return original_read(file_path, tags)

    monkeypatch.setattr(filtering, "_read_dicom_header", read)
    assert filtering.select_best_series_by_criteria(
        {"a": [path], "b": [path]}, criteria=[], show_progress=False,
    ) == {"a": [path], "b": []}
    assert len(calls) == 1
    assert filtering.select_best_series_by_criteria(
        {"b": [path]}, criteria=[], show_progress=False,
    ) == {"b": [path]}
    assert len(calls) == 2


def test_mapping_retains_duplicate_patients_until_series_selection(make_series, tmp_path):
    first = make_series("raw/batch-a/1.2.1/1.2.1.1")
    second = make_series("raw/batch-b/1.2.2/1.2.2.1")
    mapping = filtering.map_studies_to_valid_series(
        tmp_path / "raw", min_slices=3, show_progress=False,
    )
    assert mapping == {"1.2.1": [first], "1.2.2": [second]}
    assert filtering.select_best_series_by_criteria(
        mapping, show_progress=False,
    ) == {"1.2.1": [first], "1.2.2": []}


def test_patient_dedup_precedes_later_filters_without_replacement(
    make_series, tmp_path, monkeypatch,
):
    winner = make_series("winner")
    loser = make_series("loser", SliceThickness=2)
    low = make_series("low", PatientID="other", SliceThickness=4)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "cases.csv").write_text(
        "case_id,zipcode\nwinner,342\nloser,005\nlow,777\n"
    )
    test_path, train_path = tmp_path / "test.csv", tmp_path / "train.csv"
    test_path.write_text("site,zipcode,state\n,005,\n")
    train_path.write_text("site,zipcode,state\n,342,\n")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Excluded studies must not prompt"))
    output = tmp_path / "best.json"
    assert filtering.select_best_series_by_criteria(
        {"winner": [winner], "loser": [loser], "low": [low]}, criteria=[],
        minimal_tier="Medium", dataset_split="test", metadata_folder=metadata,
        test_set_zips_path=test_path, train_set_zips_path=train_path,
        prompt_for_new_rules=True, output_json_path=output, show_progress=False,
    ) == {"winner": [], "loser": [], "low": []}
    patient_report = json.loads(output.with_name("best_patient_dedup_report.json").read_text())
    assert patient_report["studies"]["winner"]["decision"] == "kept"
    assert patient_report["studies"]["loser"]["reason"] == "duplicate_patient_id"
    assert patient_report["summary"]["kept_cases"] == 2
    tier_report = {row["case_id"]: row for row in read_filter_report(output)}
    assert tier_report["loser"]["case_reason_code"] == "no_selected_series"
    assert tier_report["low"]["case_reason_code"] == "below_minimal_tier"
    zip_report = {row["case_id"]: row for row in read_filter_report(output, "zip")}
    assert zip_report["winner"]["decision"] == "excluded"
    assert zip_report["loser"]["decision"] == "skipped"
    assert json.loads(output.read_text()) == {"winner": [], "loser": [], "low": []}


def test_empty_selection_writes_patient_dedup_report(tmp_path):
    output = tmp_path / "best.json"
    assert filtering.select_best_series_by_criteria(
        {}, output_json_path=output, show_progress=False,
    ) == {}
    report = json.loads(output.with_name("best_patient_dedup_report.json").read_text())
    assert report["studies"] == {}
    assert all(count == 0 for count in report["summary"].values())
    assert json.loads(output.read_text()) == {}
