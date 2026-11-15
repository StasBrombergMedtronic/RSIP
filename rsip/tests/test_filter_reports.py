"""Filter report readability, evidence preservation, and historical conversion."""

import csv
import json
from copy import deepcopy

import pytest

from rsip.scripts.dataset_preparation.filter_reports import (
    ISSUE_COLUMNS,
    TIER_COLUMNS,
    ZIP_COLUMNS,
    convert_reports,
    main,
    write_tier_filter_report,
    write_zip_filter_report,
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


@pytest.mark.parametrize("reason,values,expected", [
    ("conflicting_site_metadata", {"sites": ["Hôpital, North", 'Site "B"']}, ['Hôpital, North', 'Site "B"']),
    ("conflicting_zipcode_metadata", {"zipcodes": ["005", "110"]}, ["005", "110"]),
    ("conflicting_state_metadata", {"states": ["NC", "NY"]}, ["NC", "NY"]),
    ("invalid_zipcode", {"invalid_zipcodes": ["bad, ZIP"]}, ["bad, ZIP"]),
    ("conflicting_identity", {"identity_conflicts": [{"file": "source.csv", "row": 7}]}, ["source.csv", "row 7"]),
])
def test_zip_conflict_explanations_contain_evidence(tmp_path, reason, values, expected):
    output = tmp_path / "best_zip_filter_report.csv"
    write_zip_filter_report({"studies": {"case": {
        "decision": "unresolved", "reason": reason, "metadata": values,
    }}}, output)
    columns, rows = read_csv(output)
    assert tuple(columns) == ZIP_COLUMNS
    assert rows[0]["reason_code"] == reason
    for text in expected:
        assert text in rows[0]["explanation"]
        assert text in rows[0]["conflict_details"]


def test_zip_rule_conflicts_and_source_provenance(tmp_path):
    source = {"file": "métadata.csv", "sheet": "North, Wing", "row": 8,
              "matched_by": "row_id", "states": ["NY"]}
    report = {"dataset_split": "test", "studies": {"case": {
        "decision": "unresolved", "reason": "conflicting_rules", "matched_level": "zipcode",
        "metadata": {"zipcodes": ["005"], "sources": [source]},
        "matching_rules": {
            "train": [{"file": "train.csv", "row": 2, "field": "zipcode", "value": "005"}],
            "test": [{"file": "test.csv", "row": 9, "field": "zipcode", "value": "005"}],
        },
    }}}
    original = deepcopy(report)
    output = tmp_path / "best_zip_filter_report.csv"
    write_zip_filter_report(report, output)
    _, rows = read_csv(output)
    row = rows[0]
    assert row["zipcode"] == "005"
    assert row["assigned_split"] == ""
    assert "zipcode=005 at train.csv (row 2)" in row["explanation"]
    assert "zipcode=005 at test.csv (row 9)" in row["explanation"]
    assert "métadata.csv (sheet North, Wing, row 8, matched by row_id, states NY)" == row["source_locations"]
    assert report == original


def test_conversion_handles_old_optional_fields_and_unresolved_rows(tmp_path, monkeypatch, capsys):
    report = {"studies": {"z": {}, "a": {"decision": "skipped"}}, "metadata_resolution": {
        "unresolved_rows": [{
            "reason": "conflicting_identity", "candidate_case_ids": ["a", "z"],
            "identifiers": {"study_ids": ["a"], "row_id": ['row,"1"'], "accession_number": ["α"]},
            "zipcodes": ["005"], "invalid_zipcodes": ["bad"],
            "file": "source.xlsx", "sheet": "Sheet 2", "row": 4,
        }],
    }}
    tier = {"minimal_tier": "High", "studies": {"case": {"series": [{
        "series_path": "/study/series/uid/instances", "tier_rank": "Low",
        "low_reasons": 'Size: "large", 513×512\nNeeds review',
    }]}}}
    originals = {}
    for name, content in (("best_zip_filter_report.json", report), ("best_tier_filter_report.json", tier),
                          ("best_patient_dedup_report.json", {"untouched": True})):
        path = tmp_path / name
        path.write_text(json.dumps(content), encoding="utf-8")
        originals[path] = path.read_bytes()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "ignored_zip_filter_report.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["filter_reports", str(tmp_path)])
    main()
    assert "Converted 2 filter reports" in capsys.readouterr().out
    assert not (tmp_path / "best_patient_dedup_report.csv").exists()
    assert not (nested / "ignored_zip_filter_report.csv").exists()
    _, rows = read_csv(tmp_path / "best_zip_filter_report.csv")
    assert [row["case_id"] for row in rows] == ["a", "z"]
    assert rows[0]["decision"] == "skipped"
    assert rows[1]["input_series_count"] == rows[1]["site"] == rows[1]["explanation"] == ""
    columns, issues = read_csv(tmp_path / "best_zip_metadata_issues.csv")
    assert tuple(columns) == ISSUE_COLUMNS
    assert issues[0]["candidate_case_ids"] == "a; z"
    assert issues[0]["row_ids"] == 'row,"1"'
    assert issues[0]["accession_numbers"] == "α"
    assert issues[0]["zipcode"] == "005"
    assert issues[0]["source_sheet"] == "Sheet 2"
    assert issues[0]["source_row"] == "4"
    _, tier_rows = read_csv(tmp_path / "best_tier_filter_report.csv")
    assert tier_rows[0]["series_id"] == "uid"
    assert tier_rows[0]["low_reasons"] == tier["studies"]["case"]["series"][0]["low_reasons"]
    outputs = {path: path.read_bytes() for path in tmp_path.glob("*.csv")}
    assert len(convert_reports(tmp_path)) == 2
    assert all(path.read_bytes() == content for path, content in outputs.items())
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("exporter,columns,filename", [
    (write_zip_filter_report, ZIP_COLUMNS, "best_zip_filter_report.csv"),
    (write_tier_filter_report, TIER_COLUMNS, "best_tier_filter_report.csv"),
])
def test_empty_reports_have_headers(tmp_path, exporter, columns, filename):
    output = tmp_path / "new" / filename
    exporter({}, output)
    fields, rows = read_csv(output)
    assert tuple(fields) == columns
    assert rows == []


def test_conversion_requires_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        convert_reports(tmp_path / "missing")
