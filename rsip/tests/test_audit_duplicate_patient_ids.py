import csv
import sys
from pathlib import Path

from dev_scripts.patient_duplicates import audit_duplicate_patient_ids as audit


def _case(
    root: Path, batch: str, case_id: str, patient_id: str | None = None, *, has_ct: bool = False
) -> Path:
    folder = root / batch / case_id
    folder.mkdir(parents=True)
    if patient_id is not None:
        (folder / "dicom_metadata.txt").write_text(
            f"(0010,0020) Patient ID: {patient_id}\n", encoding="utf-8"
        )
    if has_ct:
        (folder / "CT.nii.gz").touch()
    return folder


def test_audit_groups_normalized_duplicate_ids_and_reports_missing_data(tmp_path: Path):
    root = tmp_path / "data_nii"
    _case(root, "batch_b", "case_b", " Patient-1 ")
    _case(root, "batch_a", "case_a", "patient-1")
    _case(root, "batch_a", "missing_metadata", has_ct=True)
    missing_patient = _case(root, "batch_c", "missing_patient")
    (missing_patient / "dicom_metadata.txt").write_text(
        "(0010,0010) Patient Name: Example\n", encoding="utf-8"
    )

    rows, summary = audit.audit(root)

    assert rows == [
        {
            "status": "duplicate_patient_id",
            "patient_id": "patient-1",
            "number_of_duplicates": "2",
            "source_roots": "data_nii;data_nii",
            "case_paths": "batch_a/case_a;batch_b/case_b",
        },
        {
            "status": "missing_dicom_metadata",
            "patient_id": "",
            "number_of_duplicates": "",
            "source_roots": "data_nii",
            "case_paths": "batch_a/missing_metadata",
        },
        {
            "status": "missing_patient_id",
            "patient_id": "",
            "number_of_duplicates": "",
            "source_roots": "data_nii",
            "case_paths": "batch_c/missing_patient",
        },
    ]
    assert summary == {
        "cases": 4,
        "duplicate_patient_ids": 1,
        "missing_dicom_metadata": 1,
        "missing_patient_ids": 1,
    }


def test_audit_ignores_nested_and_backup_folders_and_reports_a_clean_dataset(tmp_path: Path):
    root = tmp_path / "data_nii"
    case = _case(root, "batch", "case", "patient-1")
    _case(case, "prediction_output", "nested_case", "patient-1")
    backup = _case(root, "batch", "_orientation_backups")
    (backup / "orientfix_20260726_v1").touch()

    rows, summary = audit.audit(root)

    assert rows == []
    assert summary == {
        "cases": 1,
        "duplicate_patient_ids": 0,
        "missing_dicom_metadata": 0,
        "missing_patient_ids": 0,
    }


def test_audit_combines_duplicate_patient_ids_across_roots(tmp_path: Path):
    data_root = tmp_path / "data_nii"
    test_root = tmp_path / "medtronic_test_cases"
    _case(data_root, "batch_a", "case_a", "patient-1")
    _case(test_root, "batch_b", "case_b", "PATIENT-1")

    rows, summary = audit.audit((data_root, test_root))

    assert rows == [{
        "status": "duplicate_patient_id",
        "patient_id": "patient-1",
        "number_of_duplicates": "2",
        "source_roots": "data_nii;medtronic_test_cases",
        "case_paths": "batch_a/case_a;batch_b/case_b",
    }]
    assert summary["cases"] == 2
    assert summary["duplicate_patient_ids"] == 1


def test_main_writes_csv_and_returns_success_when_findings_exist(
    tmp_path: Path, monkeypatch, capsys
):
    root = tmp_path / "data_nii"
    _case(root, "batch", "case_a", "patient-1")
    _case(root, "batch", "case_b", "PATIENT-1")
    output = tmp_path / "report.csv"
    monkeypatch.setattr(sys, "argv", ["audit", "--data-root", str(root), "--output", str(output)])

    audit.main()

    with output.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == [{
            "status": "duplicate_patient_id",
            "patient_id": "patient-1",
            "number_of_duplicates": "2",
            "source_roots": "data_nii;data_nii",
            "case_paths": "batch/case_a;batch/case_b",
        }]
    assert "1 duplicate Patient ID(s)" in capsys.readouterr().err
