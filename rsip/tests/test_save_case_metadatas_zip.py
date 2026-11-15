import json

import pandas as pd
import pytest

from rsip.scripts.dataset_preparation import common
from rsip.scripts.dataset_preparation.common import (
    aggregate_excel_metadata_into_json,
    collate_metadata,
    load_metadata_from_spreadsheets,
)
from rsip.scripts.dataset_preparation.dataset_zip_filter import DatasetZipFilter
from rsip.scripts.dataset_preparation.save_case_metadatas import generate_case_metadata


REQUIRED_COLUMNS = {
    "study_instance_uid": ["1.2.3", "1.2.4"],
    "state": ["MN", "CA"],
    "imputed_ethnicity": [None, None],
    "imputed_race": [None, None],
    "patient_sex": [None, None],
    "parsed_patient_age": [None, None],
    "manufacturer": [None, None],
    "slices": [None, None],
    "series_description": [None, None],
}


def test_optional_zip_column_flows_from_spreadsheets_to_case_metadata(tmp_path):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()

    # This file has the normal required columns but no ZIP column.
    pd.DataFrame(REQUIRED_COLUMNS).to_csv(metadata_dir / "a_metadata.csv", index=False)

    # A second table adds a ZIP value for the first case. Leading zeroes must
    # survive CSV reading so the case metadata contains the correct ZIP3.
    zip_table = {key: values[:1] for key, values in REQUIRED_COLUMNS.items()}
    zip_table["deid_zip_code"] = ["02185"]
    pd.DataFrame(zip_table).to_csv(metadata_dir / "b_geography.csv", index=False)

    all_metadata_path = metadata_dir / "all_metadata.json"
    aggregated = aggregate_excel_metadata_into_json(metadata_dir, all_metadata_path)
    assert aggregated["1.2.3"]["deid_zip_code"] == "02185"
    assert aggregated["1.2.3"]["first_3_digits_zip_code"] == "021"
    assert aggregated["1.2.4"]["deid_zip_code"] is None
    assert json.loads((metadata_dir / "all_metadata_by_case.json").read_text()) == aggregated
    assert json.loads(all_metadata_path.read_text()) == aggregated

    dataset_root = tmp_path / "processed"
    (dataset_root / "1.2.3").mkdir(parents=True)
    (dataset_root / "1.2.4").mkdir(parents=True)
    series_mapping_path = tmp_path / "series_mapping.json"
    series_mapping_path.write_text("{}", encoding="utf-8")

    generate_case_metadata(
        dataset_roots=[dataset_root],
        raw_dataset_root_dir=tmp_path / "raw",
        all_metadata_path=all_metadata_path,
        case_series_mapping_path=series_mapping_path,
    )

    case_with_zip = json.loads(
        (dataset_root / "1.2.3" / "case_metadata.json").read_text(encoding="utf-8")
    )
    case_without_zip = json.loads(
        (dataset_root / "1.2.4" / "case_metadata.json").read_text(encoding="utf-8")
    )
    assert case_with_zip["first_3_digits_zip_code"] == "021"
    assert case_without_zip["first_3_digits_zip_code"] is None


@pytest.mark.parametrize("id_column", ["study_uid", "study_instance_uid"])
def test_partial_zip_sources_merge_and_disputed_values_stay_null(tmp_path, id_column):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    base = pd.DataFrame(REQUIRED_COLUMNS)
    base["deid_zip_code"] = ["923", None]
    base.to_csv(metadata_dir / "metadata.csv", index=False)

    manifest = metadata_dir / "manifest.csv"
    pd.DataFrame({
        id_column: ["1.2.3", "1.2.4", "1.2.5"],
        "deid_zip_code": ["272", None, "100"],
    }).to_csv(manifest, index=False)
    supplement = metadata_dir / "geographic.csv"
    pd.DataFrame({
        id_column: ["1.2.4", " 1.2.4 ", "1.2.4"],
        "deid_zip_code": [" ", " 02185 ", "999"],
    }).to_csv(supplement, index=False)

    aggregated = aggregate_excel_metadata_into_json(metadata_dir)
    assert set(aggregated) == {"1.2.3", "1.2.4", "1.2.5"}
    assert aggregated["1.2.3"]["deid_zip_code"] is None
    assert aggregated["1.2.3"]["zipcodes"] == ["272", "923"]
    assert aggregated["1.2.4"]["deid_zip_code"] is None
    assert aggregated["1.2.4"]["zipcodes"] == ["021", "999"]
    assert aggregated["1.2.5"]["deid_zip_code"] == "100"

    dataset_root = tmp_path / "processed"
    (dataset_root / "1.2.4").mkdir(parents=True)
    mapping = tmp_path / "mapping.json"
    mapping.write_text("{}", encoding="utf-8")
    generate_case_metadata(
        dataset_roots=[dataset_root],
        raw_dataset_root_dir=tmp_path / "raw",
        all_metadata_path=metadata_dir / "all_metadata_by_case.json",
        case_series_mapping_path=mapping,
    )
    case = json.loads((dataset_root / "1.2.4" / "case_metadata.json").read_text())
    assert case["first_3_digits_zip_code"] is None
    assert case["state"] == "CA"


def test_unidentified_tables_are_reported_without_joining_patient_ids(tmp_path):
    pd.DataFrame(REQUIRED_COLUMNS).to_csv(tmp_path / "metadata.csv", index=False)
    geographic = tmp_path / "geographic.csv"
    pd.DataFrame({"patient_id": ["1.2.3"], "deid_zip_code": ["021"]}).to_csv(
        geographic, index=False
    )
    metadata, diagnostics = collate_metadata(tmp_path)
    assert metadata["1.2.3"]["first_3_digits_zip_code"] is None
    skipped = next(table for table in diagnostics["tables"] if table["file"] == str(geographic))
    assert skipped["skipped_reason"] == "no_study_identifier"


def test_demographics_merge_through_identity_joins_in_stable_source_order(tmp_path):
    pd.DataFrame([
        {"Study UID": "1.2.3", "row_id": '="123.456"', "accession_number": "scan"},
    ]).to_csv(tmp_path / "a_identities.csv", index=False)
    with pd.ExcelWriter(tmp_path / "b_demographics.xlsx") as writer:
        pd.DataFrame([
            {"row_id": "123.456", "imputed_race": "first", "parsed_patient_age": "60"},
            {"row_id": "123.456", "imputed_race": "later", "imputed_ethnicity": "NA"},
        ]).to_excel(writer, sheet_name="z_first", index=False)
        pd.DataFrame([
            {"accession_number": "scan", "imputed_race": "last", "imputed_ethnicity": "ethnicity",
             "patient_sex": "F", "manufacturer": "vendor", "slices": 150,
             "series_description": "Axial CT", "State Name": "North Carolina", "Zip": "00567"},
        ]).to_excel(writer, sheet_name="a_second", index=False)

    metadata, diagnostics = collate_metadata(tmp_path)
    entry = metadata["1.2.3"]
    assert entry["imputed_race"] == "first"
    assert entry["imputed_ethnicity"] == "ethnicity"
    assert entry["parsed_patient_age"] == 60
    assert entry["slices"] == 150
    assert entry["patient_sex"] == "F"
    assert entry["manufacturer"] == "vendor"
    assert entry["series_description"] == "Axial CT"
    assert entry["state"] == "NC"
    assert entry["first_3_digits_zip_code"] == "005"
    assert diagnostics["resolved_rows_by_method"] == {
        "study_id": 1, "row_id": 2, "accession_number": 1,
    }
    assert json.loads((tmp_path / "all_metadata_by_case.json").read_text()) == metadata


@pytest.mark.parametrize("problem", ["zip", "state", "invalid_zip", "identity"])
def test_conflicts_keep_candidates_but_cannot_restore_scalar_geography(tmp_path, problem):
    rows = [{"case_id": "1.2.3", "First_3_digits_ZipCode": "021", "state": "MA"}]
    if problem == "zip":
        rows.append({"case_id": "1.2.3", "deid_zip_code": "99999", "zip_code_3": "999"})
    elif problem == "state":
        rows.append({"case_id": "1.2.3", "state_code": "NC"})
    elif problem == "invalid_zip":
        rows.append({"case_id": "1.2.3", "deid_zip_code": "unknown"})
    else:
        rows.append({"case_id": "1.2.3", "study_uid": "1.2.4", "deid_zip_code": "021"})
    pd.DataFrame(rows).to_csv(tmp_path / "sources.csv", index=False)
    metadata, diagnostics = collate_metadata(tmp_path)
    entry = metadata["1.2.3"]
    assert "1.2.3" in diagnostics["conflicts"]
    assert entry["zipcodes"] == (["021", "999"] if problem == "zip" else ["021"])
    assert common.load_json_mapping(tmp_path / "all_metadata_by_case.json") == metadata

    processed = tmp_path / "processed"
    (processed / "1.2.3").mkdir(parents=True)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"1.2.3": "selected_series"}))
    generate_case_metadata(
        [processed], tmp_path, tmp_path / "all_metadata_by_case.json", mapping,
    )
    case = json.loads((processed / "1.2.3" / "case_metadata.json").read_text())
    assert case["first_3_digits_zip_code"] == ("021" if problem == "state" else None)
    assert case["state"] == (None if problem in {"state", "identity"} else "MA")


def test_collation_refreshes_edits_deletions_and_empty_sources_without_reading_outputs(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame([
        {"case_id": "1.2.3", "zipcode": "005", "state": "MA", "imputed_race": "old"},
        {"case_id": "1.2.4", "zipcode": "021"},
    ]).to_csv(source, index=False)
    artifact = tmp_path / "all_metadata_by_case.json"
    artifact.write_text("not valid JSON")
    (tmp_path / "old_zip_metadata.csv").write_text("not a source table")
    (tmp_path / "~$locked.xlsx").write_text("not a workbook")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "source.csv").write_text("case_id,zipcode\n1.2.5,999\n")
    metadata, _ = collate_metadata(tmp_path)
    assert set(metadata) == {"1.2.3", "1.2.4"}
    pd.DataFrame([{"case_id": "1.2.3", "zipcode": "100"}]).to_csv(source, index=False)
    metadata, _ = collate_metadata(tmp_path)
    assert set(metadata) == {"1.2.3"}
    assert metadata["1.2.3"]["zipcodes"] == ["100"]
    assert metadata["1.2.3"]["state"] is None
    assert metadata["1.2.3"]["imputed_race"] is None
    source.unlink()
    metadata, diagnostics = collate_metadata(tmp_path)
    assert metadata == json.loads(artifact.read_text()) == {}
    assert diagnostics["tables"] == []


def test_read_failure_preserves_previous_artifact(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("case_id,zipcode\n1.2.3,005\n")
    collate_metadata(tmp_path)
    artifact = tmp_path / "all_metadata_by_case.json"
    before = artifact.read_bytes()
    source.write_text('case_id,zipcode\n1.2.3,"unfinished\n')
    with pytest.raises(ValueError, match="Cannot read metadata file"):
        collate_metadata(tmp_path)
    assert artifact.read_bytes() == before


@pytest.mark.parametrize("failure_stage", ["serialization", "replacement"])
def test_atomic_write_failure_preserves_previous_artifact_and_cleans_temporary_file(
    tmp_path, monkeypatch, failure_stage,
):
    source = tmp_path / "source.csv"
    source.write_text("case_id,zipcode\n1.2.3,005\n")
    collate_metadata(tmp_path)
    artifact = tmp_path / "all_metadata_by_case.json"
    before = artifact.read_bytes()
    source.write_text("case_id,zipcode\n1.2.3,100\n")
    if failure_stage == "serialization":
        def fail_dump(metadata, handle, **kwargs):
            handle.write("{")
            raise OSError("injected failure")
        monkeypatch.setattr(common.json, "dump", fail_dump)
    else:
        def fail_replace(*args):
            raise OSError("injected failure")
        monkeypatch.setattr(common.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected failure"):
        collate_metadata(tmp_path)
    assert artifact.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_filtering_writes_complete_artifact_consumed_by_case_generation(tmp_path):
    folder = tmp_path / "metadata"
    folder.mkdir()
    pd.DataFrame([{
        "case_id": "1.2.3", "zipcode": "005", "state": "Massachusetts",
        "imputed_race": "race", "imputed_ethnicity": "ethnicity",
    }]).to_csv(folder / "source.csv", index=False)
    test_rules = tmp_path / "test.csv"
    train_rules = tmp_path / "train.csv"
    test_rules.write_text("site,zipcode,state\n,005,\n")
    train_rules.write_text("site,zipcode,state\n,999,\n")
    prepared = DatasetZipFilter(folder, test_rules, train_rules)
    artifact = folder / "all_metadata_by_case.json"
    assert json.loads(artifact.read_text()) == prepared.metadata
    assert prepared.apply({"1.2.3": ["selected_series"]}, "test") == {
        "1.2.3": ["selected_series"],
    }
    processed = tmp_path / "processed"
    (processed / "1.2.3").mkdir(parents=True)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"1.2.3": "selected_series"}))
    generate_case_metadata([processed], tmp_path, artifact, mapping)
    case = json.loads((processed / "1.2.3" / "case_metadata.json").read_text())
    assert case["first_3_digits_zip_code"] == "005"
    assert case["state"] == "MA"
    assert case["imputed_race"] == "race"
    assert case["imputed_ethnicity"] == "ethnicity"


def test_strict_spreadsheet_loader_still_requires_its_columns(tmp_path):
    source = tmp_path / "partial.csv"
    source.write_text("study_instance_uid,deid_zip_code\n1.2.3,005\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_metadata_from_spreadsheets([source])
