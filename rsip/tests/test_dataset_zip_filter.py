import csv
import io
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
from pydicom import Dataset, FileMetaDataset, dcmwrite
from pydicom.uid import ExplicitVRLittleEndian

from rsip.scripts.dataset_preparation import filter_raw_dicoms as filtering
from rsip.scripts.dataset_preparation.dataset_zip_filter import (
    DatasetZipFilter,
    collate_zip_metadata,
)


def read_report(output):
    path = output.with_name(f"{output.stem}_zip_filter_report.csv")
    assert not path.with_suffix(".json").exists()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["case_id"] for row in rows] == sorted(row["case_id"] for row in rows)
    return {row["case_id"]: row for row in rows}


@pytest.fixture
def metadata_inputs(tmp_path):
    folder = tmp_path / "metadata"
    folder.mkdir()
    reserved = tmp_path / "test_set_zips.csv"
    reserved.write_text("site,zipcode,state\nsegmed_10,110,\n,005,\n,301,\n", encoding="utf-8")
    reserved.with_name("train_set_zips.csv").write_text(
        "site,zipcode,state\nsegmed_99,342,\n,110,\n,,NC\n", encoding="utf-8"
    )
    return folder, reserved


@pytest.fixture
def patient_series(tmp_path):
    def create(patient_id, name="series"):
        folder = tmp_path / "dicoms" / patient_id / name
        folder.mkdir(parents=True)
        header = Dataset()
        header.file_meta = FileMetaDataset()
        header.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        header.PatientID = patient_id
        dcmwrite(folder / "1.dcm", header)
        return folder

    return create


def write_csv(folder, name, rows):
    path = folder / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("id_column", ["case_id", "study_uid", "study_instance_uid", "study_id"])
def test_direct_id_aliases_preserve_prefixes_and_sources(metadata_inputs, id_column):
    folder, _ = metadata_inputs
    path = write_csv(folder, "direct.csv", [{id_column: " '1.2.3' ", "deid_zip_code": "005"}])
    metadata, diagnostics = collate_zip_metadata(folder)
    assert metadata["1.2.3"]["zipcodes"] == ["005"]
    assert metadata["1.2.3"]["sources"] == [
        {"file": str(path), "sheet": None, "row": 2, "matched_by": "study_id"}
    ]
    assert diagnostics["unresolved_rows"] == []


def test_row_id_and_unique_accession_joins_normalize_excel_wrappers(metadata_inputs):
    folder, _ = metadata_inputs
    write_csv(folder, "identities.csv", [
        {"study_instance_uid": "1.2.1", "row_id": '="123.456"', "accession_number": "a"},
        {"study_instance_uid": "1.2.2", "row_id": "'456.789'", "accession_number": "b"},
    ])
    write_csv(folder, "geography.csv", [
        {"row_id": "123.456", "accession_number": "", "site": "other", "Zip": "00567-1234"},
        {"row_id": "", "accession_number": "'b'", "site": "SEGMED_10", "Zip": "110.0"},
    ])
    metadata, diagnostics = collate_zip_metadata(folder)
    assert metadata["1.2.1"]["zipcodes"] == ["005"]
    assert metadata["1.2.2"]["sites"] == ["segmed_10"]
    assert metadata["1.2.2"]["zipcodes"] == ["110"]
    assert diagnostics["resolved_rows_by_method"] == {
        "row_id": 1, "accession_number": 1, "study_id": 2,
    }


def test_all_excel_sheets_site_zip_aliases_and_skipped_files(metadata_inputs):
    folder, _ = metadata_inputs
    with pd.ExcelWriter(folder / "metadata.xlsx") as writer:
        pd.DataFrame([{"Study ID": "a", "Site ID": "segmed_10"}]).to_excel(
            writer, sheet_name="identities", index=False
        )
        pd.DataFrame([{"case_id": "b", "First_3_digits_ZipCode": "005"}]).to_excel(
            writer, sheet_name="geography", index=False
        )
    for filename in [
        "~$locked.xlsx", "unrelated.json", "old_zip_metadata.csv",
        "old_zip_filter_report.csv", "old_tier_filter_report.csv", "old_zip_metadata_issues.csv",
    ]:
        (folder / filename).write_text("not a table")
    metadata, diagnostics = collate_zip_metadata(folder)
    assert metadata["a"]["sites"] == ["segmed_10"]
    assert metadata["b"]["zipcodes"] == ["005"]
    assert {table["sheet"] for table in diagnostics["tables"]} == {"identities", "geography"}


def test_windows_1252_exports_are_decoded_without_losing_metadata(metadata_inputs):
    folder, _ = metadata_inputs
    (folder / "legacy.csv").write_bytes(
        'study_id,site,zipcode,report\na,segmed_10,110,"Patient’s report"\n'.encode("cp1252")
    )
    metadata, diagnostics = collate_zip_metadata(folder)
    assert metadata["a"]["sites"] == ["segmed_10"]
    assert metadata["a"]["zipcodes"] == ["110"]
    assert diagnostics["tables"][0]["encoding"] == "cp1252"


def test_merge_fills_missing_values_and_records_conflicts(metadata_inputs):
    folder, _ = metadata_inputs
    write_csv(folder, "first.csv", [
        {"case_id": "agree", "zipcode": "005", "site": ""},
        {"case_id": "conflict", "zipcode": "110", "site": ""},
    ])
    write_csv(folder, "second.csv", [
        {"study_uid": "agree", "zip_prefix": "005", "site": "hospital"},
        {"study_uid": "conflict", "zip_prefix": "999", "site": ""},
    ])
    metadata, diagnostics = collate_zip_metadata(folder)
    assert metadata["agree"]["sites"] == ["hospital"]
    assert metadata["agree"]["zipcodes"] == ["005"]
    assert set(diagnostics["conflicts"]) == {"conflict"}
    assert metadata["conflict"]["zipcodes"] == ["110", "999"]


def test_state_normalization_and_source_provenance(metadata_inputs):
    folder, _ = metadata_inputs
    path = write_csv(folder, "states.csv", [
        {"case_id": "a", "state": " North   Carolina ", "zipcode": "999"},
        {"case_id": "a", "state": "nc", "zipcode": "999"},
        {"case_id": "b", "state": "New York / Texas", "zipcode": "342"},
    ])
    metadata, diagnostics = collate_zip_metadata(folder)
    assert metadata["a"]["states"] == ["NC"]
    assert metadata["b"]["states"] == ["NY", "TX"]
    assert metadata["a"]["sources"][0] == {
        "file": str(path), "sheet": None, "row": 2, "matched_by": "study_id", "states": ["NC"],
    }
    assert "a" not in diagnostics["conflicts"]
    assert diagnostics["conflicts"]["b"]["states"] == ["NY", "TX"]


def test_ambiguous_accessions_and_patient_ids_do_not_infer_study(metadata_inputs):
    folder, reserved = metadata_inputs
    write_csv(folder, "identities.csv", [
        {"case_id": "a", "accession_number": "shared", "patient_id": "p"},
        {"case_id": "b", "accession_number": "shared", "patient_id": "p"},
    ])
    write_csv(folder, "geography.csv", [
        {"row_id": "missing", "accession_number": "shared", "patient_id": "", "zipcode": "110"},
        {"row_id": "no_mapping", "accession_number": "", "patient_id": "p", "zipcode": "110"},
    ])
    prepared = DatasetZipFilter(folder, reserved, reserved.with_name("train_set_zips.csv"))
    assert [row["reason"] for row in prepared.diagnostics["unresolved_rows"]] == [
        "conflicting_identity", "missing_identity_mapping",
    ]
    assert prepared.apply({"a": ["series"], "b": ["series"]}, "test") == {"a": [], "b": []}
    assert not prepared.metadata["a"]["identity_conflicts"]


@pytest.mark.parametrize("conflict_kind", ["row_id", "accession_number", "study_alias"])
def test_conflicting_identity_excludes_implicated_studies(metadata_inputs, conflict_kind):
    folder, reserved = metadata_inputs
    rows = [
        {"case_id": "a", "row_id": "r", "accession_number": "x", "zipcode": "110"},
        {"case_id": "b", "row_id": "s", "accession_number": "y", "zipcode": "110"},
    ]
    if conflict_kind == "row_id":
        rows[1]["row_id"] = "r"
    elif conflict_kind == "accession_number":
        rows.append({"row_id": "r", "accession_number": "y", "zipcode": "110"})
    else:
        rows[0]["study_uid"] = "b"
    write_csv(folder, "identities.csv", rows)
    prepared = DatasetZipFilter(folder, reserved, reserved.with_name("train_set_zips.csv"))
    assert prepared.apply({"a": ["s"], "b": ["s"]}, "test") == {"a": [], "b": []}
    assert all(prepared.metadata[case]["identity_conflicts"] for case in ["a", "b"])


@pytest.mark.parametrize("dataset_split", ["train", "test"])
def test_split_rules_and_segmed_priority(metadata_inputs, dataset_split):
    folder, reserved = metadata_inputs
    rows = [
        {"case_id": "reserved_site", "site": "segmed_10", "zipcode": "999"},
        {"case_id": "unlisted_site", "site": "segmed_99", "zipcode": "110"},
        {"case_id": "site_without_zip", "site": "segmed_10", "zipcode": ""},
        {"case_id": "train_site_without_zip", "site": "segmed_99", "zipcode": ""},
        {"case_id": "site_zip_conflict", "site": "segmed_10", "zipcode": "110"},
        {"case_id": "site_zip_conflict", "site": "segmed_10", "zipcode": "999"},
        {"case_id": "site_invalid_zip", "site": "segmed_99", "zipcode": "invalid"},
        {"case_id": "test_zip", "site": "gradient_hospital", "zipcode": "005"},
        {"case_id": "train_zip", "site": "gradient_hospital", "zipcode": "342"},
        {"case_id": "no_zip", "site": "gradient_hospital", "zipcode": ""},
        {"case_id": "zip_conflict", "site": "", "zipcode": "110"},
        {"case_id": "zip_conflict", "site": "", "zipcode": "999"},
        {"case_id": "site_conflict", "site": "segmed_10", "zipcode": "110"},
        {"case_id": "site_conflict", "site": "segmed_99", "zipcode": "110"},
        {"case_id": "invalid_zip", "site": "", "zipcode": "unknown"},
        {"case_id": "empty_selection", "site": "", "zipcode": "110"},
    ]
    write_csv(folder, "geography.csv", rows)
    cases = {row["case_id"] for row in rows} | {"missing_metadata"}
    mapping = {case: [Path("series")] for case in cases}
    mapping["empty_selection"] = []
    original = deepcopy(mapping)
    prepared = DatasetZipFilter(folder, reserved, reserved.with_name("train_set_zips.csv"))
    result = prepared.apply(mapping, dataset_split)
    expected = {
        "test": {"reserved_site", "site_zip_conflict", "test_zip"},
        "train": {"unlisted_site", "train_zip"},
    }
    assert {case for case, series in result.items() if series} == expected[dataset_split]
    assert set(result) == set(mapping)
    assert mapping == original
    assert all(result[case] is not mapping[case] for case in mapping)


@pytest.mark.parametrize("dataset_split", ["train", "test"])
def test_hierarchy_fallback_shared_rules_and_missing_zip(metadata_inputs, tmp_path, dataset_split):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    write_csv(folder, "metadata.csv", [
        {"case_id": "site_test", "site": "segmed_10", "zipcode": "342", "state": "NC"},
        {"case_id": "site_train", "site": "segmed_99", "zipcode": "005", "state": ""},
        {"case_id": "zip_test", "site": "unknown_site", "zipcode": "301", "state": "NC"},
        {"case_id": "zip_train", "site": "segmed_100", "zipcode": "342", "state": ""},
        {"case_id": "state_train", "site": "unknown_site", "zipcode": "999", "state": "North Carolina"},
        {"case_id": "no_zip", "site": "segmed_10", "zipcode": "", "state": "NC"},
        {"case_id": "invalid_zip", "site": "segmed_10", "zipcode": "bad", "state": "NC"},
        {"case_id": "shared_zip", "site": "unknown_site", "zipcode": "110", "state": "NC"},
        {"case_id": "new_rule", "site": "segmed_100", "zipcode": "888", "state": "NY"},
        {"case_id": "state_conflict", "site": "", "zipcode": "999", "state": "NC"},
        {"case_id": "state_conflict", "site": "", "zipcode": "999", "state": "NY"},
    ])
    mapping = {case: ["series"] for case in [
        "site_test", "site_train", "zip_test", "zip_train", "state_train", "no_zip",
        "invalid_zip", "shared_zip", "new_rule", "state_conflict",
    ]}
    output = tmp_path / "best.json"
    result = DatasetZipFilter(folder, test_path, train_path).apply(mapping, dataset_split, output)
    expected = {"test": {"site_test", "zip_test"}, "train": {"site_train", "zip_train", "state_train"}}
    assert {case for case, paths in result.items() if paths} == expected[dataset_split]
    report = read_report(output)
    studies = report
    assert studies["site_test"]["matched_level"] == "site"
    assert studies["zip_test"]["matched_level"] == "zipcode"
    assert studies["state_train"]["matched_level"] == "state"
    assert studies["no_zip"]["reason_code"] == "missing_zipcode"
    assert studies["invalid_zip"]["reason_code"] == "invalid_zipcode"
    assert studies["state_conflict"]["reason_code"] == "conflicting_state_metadata"
    assert studies["shared_zip"]["reason_code"] == "conflicting_rules"
    assert studies["shared_zip"]["matched_level"] == "zipcode"
    assert "zipcode=110" in studies["shared_zip"]["train_rules"]
    assert "zipcode=110" in studies["shared_zip"]["test_rules"]
    assert "train and test" in studies["shared_zip"]["explanation"]
    assert studies["new_rule"]["site"] == "segmed_100"
    assert studies["new_rule"]["zipcode"] == "888"
    assert studies["new_rule"]["state"] == "NY"
    assert studies["new_rule"]["train_set_zips_path"] == str(train_path)
    with output.with_name("best_zip_metadata.csv").open() as handle:
        rows = {row["case_id"]: row for row in csv.DictReader(handle)}
    assert rows["state_train"]["state"] == "NC"


def test_matching_site_in_both_lists_excludes_even_with_deciding_zip(metadata_inputs, tmp_path):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    with train_path.open("a") as handle:
        handle.write("segmed_10,,\n")
    write_csv(folder, "metadata.csv", [{"case_id": "a", "site": "segmed_10", "zipcode": "005"}])
    output = tmp_path / "best.json"
    prepared = DatasetZipFilter(folder, test_path, train_path)
    for split in ["train", "test"]:
        assert prepared.apply({"a": ["series"]}, split, output) == {"a": []}
    report = read_report(output)
    assert report["a"]["reason_code"] == "conflicting_rules"
    assert report["a"]["matched_level"] == "site"


@pytest.mark.parametrize("field,value", [("zipcode", "777"), ("site", "new_site"), ("state", "New York")])
@pytest.mark.parametrize("split", ["train", "test"])
def test_add_rule_persists_normalized_value_once_and_preserves_existing_rows(
    metadata_inputs, field, value, split,
):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    prepared = DatasetZipFilter(folder, test_path, train_path)
    path = train_path if split == "train" else test_path
    previous = list(csv.DictReader(io.StringIO(path.read_text())))
    assert prepared.add_rule(split, field, value)
    assert not prepared.add_rule(split, field, value)
    with path.open() as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["site", "zipcode", "state"]
        rows = list(reader)
    assert rows[:-1] == previous
    assert rows[-1][field] == ("NY" if field == "state" else value)


@pytest.mark.parametrize("split", ["train", "test"])
def test_interactive_grouped_assignment_saves_and_reevaluates(
    metadata_inputs, monkeypatch, capsys, split,
):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    write_csv(folder, "new.csv", [
        {"case_id": case, "zipcode": "777", "site": "new_site", "state": "GA"}
        for case in ["a", "b"]
    ])
    prepared = DatasetZipFilter(folder, test_path, train_path)
    prompts = []

    def confirm(prompt):
        prompts.append(prompt)
        return "yes"

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", confirm)
    assert prepared.apply({"a": ["s"], "b": ["s"]}, split, prompt_for_new_rules=True) == {
        "a": ["s"], "b": ["s"],
    }
    destination = train_path if split == "train" else test_path
    with destination.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-1] == {"site": "new_site", "zipcode": "777", "state": "GA"}
    assert len(prompts) == 1
    assert str(destination) in prompts[0]
    output = capsys.readouterr().out
    assert "(2 case(s))" in output
    assert "Each row will contain all available" in output
    assert "Choose a rule number" not in output
    assert "which CSV" not in output
    assert str(destination) in output


def test_interactive_saves_all_initial_groups_even_when_first_rule_covers_later_groups(
    metadata_inputs, patient_series, monkeypatch,
):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    write_csv(folder, "new.csv", [
        {"case_id": "a", "zipcode": "777", "site": "new_site"},
        {"case_id": "b", "zipcode": "888", "site": "new_site"},
        {"case_id": "empty", "zipcode": "999", "site": "ignored_site"},
    ])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    prompts = []

    def confirm(prompt):
        prompts.append(prompt)
        return ""

    monkeypatch.setattr("builtins.input", confirm)
    mapping = {"a": [patient_series("a")], "b": [patient_series("b")], "empty": []}
    result = filtering.select_best_series_by_criteria(
        mapping, criteria=[], dataset_split="train",
        metadata_folder=folder, test_set_zips_path=test_path, train_set_zips_path=train_path,
        prompt_for_new_rules=True,
    )
    assert result == mapping
    with train_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-2:] == [
        {"site": "new_site", "zipcode": "777", "state": ""},
        {"site": "new_site", "zipcode": "888", "state": ""},
    ]
    assert len(prompts) == 1


@pytest.mark.parametrize("site,state", [("", ""), ("new_site", ""), ("", "TX")])
def test_interactive_entry_preserves_missing_fields(metadata_inputs, monkeypatch, site, state):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    write_csv(folder, "new.csv", [{"case_id": "a", "zipcode": "784", "site": site, "state": state}])
    prepared = DatasetZipFilter(folder, test_path, train_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert prepared.apply({"a": ["s"]}, "train", prompt_for_new_rules=True) == {"a": ["s"]}
    with train_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-1] == {"site": site, "zipcode": "784", "state": state}


def test_add_entry_keeps_full_rows_and_deduplicates_normalized_entries(metadata_inputs):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    prepared = DatasetZipFilter(folder, test_path, train_path)
    previous = list(csv.DictReader(io.StringIO(train_path.read_text())))
    assert prepared.add_entry("train", site="NEW_SITE", zipcode="1", state="New York")
    assert not prepared.add_entry("train", site="new_site", zipcode="001", state="NY")
    assert prepared.add_entry("train", site="new_site", zipcode="002", state="NY")
    with train_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[:-2] == previous
    assert rows[-2:] == [
        {"site": "new_site", "zipcode": "001", "state": "NY"},
        {"site": "new_site", "zipcode": "002", "state": "NY"},
    ]


def test_shared_state_rule_excludes_both_splits(metadata_inputs):
    folder, test_path = metadata_inputs
    with test_path.open("a") as handle:
        handle.write(",,North Carolina\n")
    write_csv(folder, "state.csv", [{"case_id": "a", "zipcode": "999", "state": "nc"}])
    prepared = DatasetZipFilter(folder, test_path, test_path.with_name("train_set_zips.csv"))
    classification = prepared.classify(prepared.metadata["a"])
    assert classification["reason"] == "conflicting_rules"
    assert classification["matched_level"] == "state"
    assert set(classification["matching_rules"]) == {"test", "train"}
    for split in ["train", "test"]:
        assert prepared.apply({"a": ["s"]}, split) == {"a": []}


def test_additions_validate_values_and_opposite_rules(metadata_inputs):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    prepared = DatasetZipFilter(folder, test_path, train_path)
    before = (test_path.read_bytes(), train_path.read_bytes())
    for split, field, value in [
        ("wrong", "zipcode", "777"), ("train", "zipcode", "invalid"),
        ("train", "site", ""), ("train", "unknown", "777"),
        ("train", "zipcode", "301"),
    ]:
        with pytest.raises(ValueError):
            prepared.add_rule(split, field, value)
    assert (test_path.read_bytes(), train_path.read_bytes()) == before
    with pytest.raises(ValueError, match="different files"):
        DatasetZipFilter(folder, test_path, test_path)


@pytest.mark.parametrize("prompt_enabled,tty", [(False, True), (True, False)])
def test_noninteractive_unmatched_cases_never_prompt_or_edit_csvs(
    metadata_inputs, patient_series, monkeypatch, tmp_path, prompt_enabled, tty,
):
    folder, test_path = metadata_inputs
    train_path = test_path.with_name("train_set_zips.csv")
    write_csv(folder, "new.csv", [{"case_id": "a", "zipcode": "777"}])
    before = (test_path.read_bytes(), train_path.read_bytes())
    monkeypatch.setattr("sys.stdin.isatty", lambda: tty)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Must not prompt"))
    result = filtering.select_best_series_by_criteria(
        {"a": [patient_series("a")]}, criteria=[], dataset_split="test", metadata_folder=folder,
        test_set_zips_path=test_path, train_set_zips_path=train_path,
        prompt_for_new_rules=prompt_enabled, output_json_path=tmp_path / "best.json",
    )
    assert result == {"a": []}
    assert (test_path.read_bytes(), train_path.read_bytes()) == before
    report = read_report(tmp_path / "best.json")
    assert report["a"]["reason_code"] == "new_rule_required"


def test_interactive_decline_leaves_unmatched_cases_excluded(metadata_inputs, monkeypatch):
    folder, test_path = metadata_inputs
    write_csv(folder, "new.csv", [{"case_id": "a", "zipcode": "777"}])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    prepared = DatasetZipFilter(folder, test_path, test_path.with_name("train_set_zips.csv"))
    assert prepared.apply({"a": ["s"]}, "train", prompt_for_new_rules=True) == {"a": []}


@pytest.mark.parametrize("criteria", [[], ["kernel"]])
def test_selection_exports_filtered_mapping_metadata_report_and_tiers(
    metadata_inputs, patient_series, tmp_path, criteria,
):
    folder, reserved = metadata_inputs
    write_csv(folder, "metadata.csv", [
        {"case_id": "test", "zipcode": "005", "state": "New York"},
        {"case_id": "train", "zipcode": "342", "state": "FL"},
    ])
    mapping = {
        case: [patient_series(case, "series-one"), patient_series(case, "series-two")]
        for case in ["test", "train", "unknown"]
    }
    original = deepcopy(mapping)
    output = tmp_path / "debug" / "best.json"
    result = filtering.select_best_series_by_criteria(
        mapping, criteria=criteria, manual_best_series={"train": "series-two"},
        output_json_path=output, show_progress=False, max_workers=1,
        dataset_split="test", metadata_folder=folder, test_set_zips_path=reserved, train_set_zips_path=reserved.with_name("train_set_zips.csv"),
    )
    assert result["test"] == mapping["test"]
    assert result["train"] == result["unknown"] == []
    assert mapping == original
    assert json.loads(output.read_text()) == {
        case: [str(path) for path in series] for case, series in result.items()
    }
    report = read_report(output)
    assert Counter(row["decision"] for row in report.values()) == {
        "kept": 1, "excluded": 1, "unresolved": 1,
    }
    assert report["unknown"]["reason_code"] == "missing_metadata"
    with output.with_name("best_zip_metadata.csv").open() as handle:
        lookup = list(csv.DictReader(handle))
    assert {row["case_id"]: row["zipcode"] for row in lookup} == {"test": "005", "train": "342"}
    tier_path = output.with_name("best_tiers.csv")
    assert not tier_path.exists()
    filtering.write_series_tier_csv(result, tier_path, metadata_folder=folder)
    with tier_path.open() as handle:
        tiers = list(csv.DictReader(handle))
    assert [row["case_id"] for row in tiers] == ["test", "test"]
    assert [(row["state"], row["zipcode"]) for row in tiers] == [("NY", "005")] * 2


def test_manual_override_still_subject_to_zip_filter(metadata_inputs, patient_series):
    folder, reserved = metadata_inputs
    write_csv(folder, "metadata.csv", [{"case_id": "a", "zipcode": "342"}])
    arguments = dict(
        criteria=["kernel"], manual_best_series={"a": "second"},
        show_progress=False, max_workers=1, metadata_folder=folder,
        test_set_zips_path=reserved, train_set_zips_path=reserved.with_name("train_set_zips.csv"),
    )
    first, second = patient_series("a", "first"), patient_series("a", "second")
    mapping = {"a": [first, second]}
    assert filtering.select_best_series_by_criteria(
        mapping, dataset_split="train", **arguments
    ) == {"a": [second]}
    assert filtering.select_best_series_by_criteria(
        mapping, dataset_split="test", **arguments
    ) == {"a": []}


def test_disabled_filter_never_reads_geography(patient_series, monkeypatch):
    def forbidden(*args):
        pytest.fail("Disabled filtering must not read metadata")

    monkeypatch.setattr(filtering, "DatasetZipFilter", forbidden)
    series = patient_series("a")
    assert filtering.select_best_series_by_criteria(
        {"a": [series]}, criteria=[], metadata_folder="missing", test_set_zips_path="missing",
    ) == {"a": [series]}
    assert filtering.select_best_series_by_criteria({}) == {}


def test_empty_mapping_enabled_writes_empty_output_and_audit(metadata_inputs, tmp_path):
    folder, reserved = metadata_inputs
    output = tmp_path / "best.json"
    assert filtering.select_best_series_by_criteria(
        {}, dataset_split="train", metadata_folder=folder,
        test_set_zips_path=reserved, train_set_zips_path=reserved.with_name("train_set_zips.csv"), output_json_path=output,
    ) == {}
    assert json.loads(output.read_text()) == {}
    report = read_report(output)
    assert report == {}


def test_summary_separates_earlier_exclusions_and_geography_exclusion_reasons(
    metadata_inputs, tmp_path, capsys,
):
    folder, test_path = metadata_inputs
    write_csv(folder, "cases.csv", [
        {"case_id": "kept", "zipcode": "005"},
        {"case_id": "forbidden", "zipcode": "342"},
        {"case_id": "missing_zip", "zipcode": ""},
        {"case_id": "conflict", "zipcode": "110"},
        {"case_id": "new", "zipcode": "777"},
    ])
    mapping = {case: ["series"] for case in [
        "kept", "forbidden", "missing_zip", "conflict", "new", "missing_metadata",
    ]}
    mapping.update({f"earlier_{number}": [] for number in range(186)})
    prepared = DatasetZipFilter(folder, test_path, test_path.with_name("train_set_zips.csv"))
    output = tmp_path / "best.json"
    result = prepared.apply(mapping, "test", output)
    assert {case for case, paths in result.items() if paths} == {"kept"}
    report = read_report(output)
    assert len(report) == 192
    assert Counter(row["decision"] for row in report.values()) == {
        "kept": 1, "excluded": 1, "unresolved": 4, "skipped": 186,
    }
    assert Counter(row["exclusion_reason"] for row in report.values() if row["exclusion_reason"]) == {
        "forbidden_by_opposite_list": 1, "missing_zipcode": 1, "conflicting_rules": 1,
        "new_rule_required": 1, "missing_metadata": 1,
    }
    skipped = report["earlier_0"]
    assert skipped["decision"] == "skipped"
    assert skipped["reason_code"] == "no_selected_series"
    assert skipped["exclusion_reason"] == ""
    assert {case for case, row in report.items() if row["reason_code"] == "conflicting_rules"} == {"conflict"}
    assert report["new"]["reason_code"] == "new_rule_required"
    console = capsys.readouterr().out
    assert (
        "6 evaluated, 1 kept, 5 excluded by ZIP filter (1 forbidden, 4 unresolved); "
        "186 already excluded before ZIP filter."
    ) in console
    assert "train ZIP rule: 1" in console
    assert "missing ZIP: 1" in console
    assert "missing study metadata mapping: 1" in console
    assert "Metadata collation (all source files)" in console


def test_already_empty_cases_are_not_reported_as_unresolved_or_rule_conflicts(
    metadata_inputs, tmp_path, capsys,
):
    folder, test_path = metadata_inputs
    write_csv(folder, "cases.csv", [{"case_id": "conflict", "zipcode": "110"}])
    mapping = {f"missing_{number}": [] for number in range(186)}
    mapping["conflict"] = []
    output = tmp_path / "best.json"
    prepared = DatasetZipFilter(folder, test_path, test_path.with_name("train_set_zips.csv"))
    assert prepared.apply(mapping, "test", output) == mapping
    report = read_report(output)
    assert len(report) == 187
    assert all(row["decision"] == "skipped" for row in report.values())
    assert all(row["reason_code"] == "no_selected_series" for row in report.values())
    assert all(row["exclusion_reason"] == row["train_rules"] == row["test_rules"] == "" for row in report.values())
    console = capsys.readouterr().out
    assert "0 evaluated, 0 kept, 0 excluded by ZIP filter" in console
    assert "187 already excluded before ZIP filter" in console
    assert "Conflicting train/test rules:" not in console


def test_invalid_configuration_fails_before_selection(metadata_inputs):
    folder, reserved = metadata_inputs
    with pytest.raises(ValueError, match="dataset_split"):
        filtering.select_best_series_by_criteria({}, dataset_split="validation")
    with pytest.raises(ValueError, match="metadata_folder"):
        filtering.select_best_series_by_criteria({}, dataset_split="train")
    with pytest.raises(FileNotFoundError):
        DatasetZipFilter(folder / "missing", reserved, reserved.with_name("train_set_zips.csv"))
    with pytest.raises(FileNotFoundError):
        DatasetZipFilter(folder, folder / "missing.csv")
    reserved.write_text("wrong,columns\na,b\n")
    with pytest.raises(ValueError, match="site and zipcode"):
        DatasetZipFilter(folder, reserved, reserved.with_name("train_set_zips.csv"))
    reserved.write_text("site,zipcode\nsegmed_10,invalid\n")
    with pytest.raises(ValueError, match="Invalid rule ZIP"):
        DatasetZipFilter(folder, reserved, reserved.with_name("train_set_zips.csv"))


def test_unresolved_source_rows_preserved_in_saved_report(metadata_inputs, tmp_path):
    folder, reserved = metadata_inputs
    source = write_csv(folder, "unjoined.csv", [{"row_id": "missing", "zipcode": "110"}])
    output = tmp_path / "best.json"
    DatasetZipFilter(folder, reserved, reserved.with_name("train_set_zips.csv")).apply({"a": ["series"]}, "test", output)
    with output.with_name("best_zip_metadata_issues.csv").open(encoding="utf-8", newline="") as handle:
        unresolved = list(csv.DictReader(handle))
    assert len(unresolved) == 1
    assert unresolved[0]["source_file"] == str(source)
    assert unresolved[0]["source_row"] == "2"
    assert unresolved[0]["row_ids"] == "missing"
    assert unresolved[0]["zipcode"] == "110"
    assert unresolved[0]["reason_code"] == "missing_identity_mapping"
