import json

import pandas as pd
import pytest

from rsip.scripts.dataset_preparation.common import collate_metadata
from rsip.scripts.dataset_preparation.save_case_metadatas import generate_case_metadata


def write_csv(folder, name, rows):
    path = folder / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_reported_demographics_override_imputed_values_with_provenance(tmp_path):
    write_csv(tmp_path, "a_imputed.csv", [
        {"study_id": "1.2.3", "imputed_race": "inferred race", "imputed_ethnicity": "inferred ethnicity"},
        {"study_id": "1.2.4", "imputed_race": "original inferred race", "imputed_ethnicity": "original inferred ethnicity"},
    ])
    reported = write_csv(tmp_path, "z_reported.csv", [{
        "study_id": "1.2.3", "race": "White", "ethnicity": "Not reported",
    }])
    metadata, _ = collate_metadata(tmp_path)
    entry = metadata["1.2.3"]
    assert entry["imputed_race"] == "White"
    assert entry["imputed_ethnicity"] == "Not reported"
    assert entry["demographic_sources"]["imputed_race"] == {
        "file": str(reported), "sheet": None, "row": 2, "column": "race",
        "kind": "provider_reported", "matched_by": "study_id",
    }
    assert metadata["1.2.4"]["imputed_race"] == "original inferred race"
    assert metadata["1.2.4"]["demographic_sources"]["imputed_race"]["kind"] == "imputed"


def test_patient_update_only_updates_ethnicity_of_resolved_studies(tmp_path):
    update = write_csv(tmp_path, "a_updates.csv", [
        {"patient_id": "p", "ethnicity_updated_Oct8": "Not Hispanic or Latino",
         "zipcode": "999", "state": "FL", "race": "must not propagate"},
        {"patient_id": "unmapped", "ethnicity_updated_Oct8": "Hispanic, Latino"},
    ])
    write_csv(tmp_path, "z_studies.csv", [
        {"study_id": "1.2.3", "patient_id": "p", "race": "White", "ethnicity": "Not reported", "state": "WI", "zipcode": "549"},
        {"study_id": "1.2.4", "patient_id": "p", "race": "White", "ethnicity": "Not reported", "state": "NC", "zipcode": "274"},
        {"study_id": "1.2.5", "patient_id": "q", "ethnicity": "Hispanic or Latino"},
    ])
    metadata, diagnostics = collate_metadata(tmp_path)
    assert set(metadata) == {"1.2.3", "1.2.4", "1.2.5"}
    for uid in ["1.2.3", "1.2.4"]:
        assert metadata[uid]["imputed_ethnicity"] == "Not Hispanic or Latino"
        assert metadata[uid]["imputed_race"] == "White"
        assert metadata[uid]["demographic_sources"]["imputed_ethnicity"] == {
            "file": str(update), "sheet": None, "row": 2,
            "column": "ethnicity_updated_oct8", "kind": "provider_reported_update",
            "matched_by": "patient_id_ethnicity_update",
        }
    assert metadata["1.2.3"]["state"] == "WI"
    assert metadata["1.2.3"]["first_3_digits_zip_code"] == "549"
    assert metadata["1.2.4"]["state"] == "NC"
    assert metadata["1.2.5"]["imputed_ethnicity"] == "Hispanic or Latino"
    assert diagnostics["unresolved_rows"] == []
    assert diagnostics["demographic_updates"] == {"applied_cases": 2, "conflicting_cases": {}}


@pytest.mark.parametrize("updates,expected,conflicts", [
    (["", "NA", "null"], "Not reported", {}),
    (["Not Hispanic or Latino", "Not Hispanic or Latino"], "Not Hispanic or Latino", {}),
    (["Hispanic or Latino", "Not Hispanic or Latino"], "Not reported",
     {"1.2.3": ["Hispanic or Latino", "Not Hispanic or Latino"]}),
])
def test_empty_and_conflicting_updates_do_not_arbitrarily_replace_ethnicity(
    tmp_path, updates, expected, conflicts,
):
    write_csv(tmp_path, "studies.csv", [{
        "study_id": "1.2.3", "patient_id": "p", "ethnicity": "Not reported",
    }])
    write_csv(tmp_path, "updates.csv", [
        {"patient_id": "p", "ethnicity_updated_Oct8": value} for value in updates
    ])
    metadata, diagnostics = collate_metadata(tmp_path)
    assert metadata["1.2.3"]["imputed_ethnicity"] == expected
    assert diagnostics["demographic_updates"]["conflicting_cases"] == conflicts


def test_conflicting_study_identity_does_not_receive_patient_update(tmp_path):
    write_csv(tmp_path, "studies.csv", [
        {"study_id": "1.2.3", "patient_id": "p", "ethnicity": "Not reported"},
        {"study_id": "1.2.3", "study_uid": "1.2.4", "patient_id": "p"},
    ])
    write_csv(tmp_path, "updates.csv", [{
        "patient_id": "p", "ethnicity_updated_Oct8": "Not Hispanic or Latino",
    }])
    metadata, diagnostics = collate_metadata(tmp_path)
    assert metadata["1.2.3"]["imputed_ethnicity"] == "Not reported"
    assert metadata["1.2.3"]["identity_conflicts"]
    assert diagnostics["demographic_updates"]["applied_cases"] == 0


def test_updated_reported_demographics_reach_generated_case_json(tmp_path):
    folder = tmp_path / "metadata"
    folder.mkdir()
    write_csv(folder, "studies.csv", [{
        "study_id": "1.2.3", "patient_id": "p", "race": "White", "ethnicity": "Not reported",
    }])
    updates = write_csv(folder, "updates.csv", [{
        "patient_id": "p", "ethnicity_updated_Oct8": "Not Hispanic or Latino",
    }])
    metadata, _ = collate_metadata(folder)
    processed = tmp_path / "processed"
    (processed / "1.2.3").mkdir(parents=True)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"1.2.3": "1.2.30"}))
    generate_case_metadata([processed], "", folder / "all_metadata_by_case.json", mapping)
    case = json.loads((processed / "1.2.3" / "case_metadata.json").read_text())
    assert case["imputed_race"] == "White"
    assert case["imputed_ethnicity"] == "Not Hispanic or Latino"
    assert case["demographic_sources"] == metadata["1.2.3"]["demographic_sources"]
    assert case["demographic_sources"]["imputed_ethnicity"]["file"] == str(updates)
