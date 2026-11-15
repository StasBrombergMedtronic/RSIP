from pathlib import Path

from dev_scripts.patient_duplicates import audit_test_train_patient_overlap as audit


def _case(root: Path, batch: str, case_id: str, patient_id: str) -> None:
    folder = root / batch / case_id
    folder.mkdir(parents=True)
    (folder / "dicom_metadata.txt").write_text(
        f"(0010,0020) Patient ID: {patient_id}\n", encoding="utf-8"
    )


def test_find_overlaps_reports_all_cases_for_shared_patient(tmp_path: Path):
    test_root = tmp_path / "test"
    train_root = tmp_path / "train"
    _case(test_root, "batch", "test_a", "Patient-1")
    _case(test_root, "batch", "test_b", "patient-1")
    _case(train_root, "batch", "train_a", "PATIENT-1")
    _case(train_root, "batch", "train_b", "patient-2")

    all_patients = audit.patients_by_case(test_root) | audit.patients_by_case(train_root)
    rows, missing = audit.find_overlaps({"test_a", "test_b"}, all_patients, all_patients)

    assert missing == []
    assert rows == [{
        "patient_id": "patient-1",
        "test_cases": "batch/test_a;batch/test_b",
        "train_cases": "batch/train_a",
    }]
