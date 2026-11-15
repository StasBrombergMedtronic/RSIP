"""Add zip metadata to existing case_metadata.json files.

This script patches already-generated case metadata files with the same
``first_3_digits_zip_code`` key written by ``save_case_metadatas.py``.
"""
from __future__ import annotations

from pathlib import Path
import json
import re

from rsip.scripts.dataset_preparation.case_metadata_statistics import (
    _load_study_uid_to_zip_code,
)
from rsip.scripts.dataset_preparation.common import iter_case_folders


ZIP_METADATA_KEY = "first_3_digits_zip_code"
LEGACY_ZIP_KEYS = ("First_3_digits_ZipCode", "zip_code_3", "deid_zip_code")


zipcode_map_csv_path = (
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\metadatas\metadatas_gradient"
    r"\manifest_w_deid_zips_naga_3_27_2026.csv"
)

dataset_roots = [
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic8 With Peregrine-03JAN2026",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic1-04AUG2025",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic2-08AUG2025",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic3-18AUG2025",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic4-21AUG2025",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic5-26AUG2025",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic6-12SEP2025",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic7",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\medtronic8-Replacement-20jan2026",
    r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic9-30DEC2025",
]


def _normalize_zip3(value: object) -> str | None:
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    numeric_match = re.fullmatch(r"\d+(?:\.0+)?", text)
    if numeric_match:
        digits = str(int(float(text)))
        return digits.zfill(3) if len(digits) <= 3 else digits[:3]

    leading_digits = re.match(r"^(\d{1,3})", text)
    if leading_digits:
        return leading_digits.group(1).zfill(3)

    return text


def add_zip_codes_to_case_metadata(
    dataset_roots: list[str | Path],
    zipcode_map_csv_path: str | Path,
    overwrite: bool = True,
    remove_legacy_zip_keys: bool = True,
) -> dict[str, int]:
    """Patch existing case_metadata.json files with 3-digit zip codes."""
    dataset_root_paths = [Path(root) for root in dataset_roots]
    missing_roots = [root for root in dataset_root_paths if not root.exists()]
    if missing_roots:
        missing_text = ", ".join(str(root) for root in missing_roots)
        raise FileNotFoundError(f"Dataset root not found: {missing_text}")

    study_uid_to_zip_code = _load_study_uid_to_zip_code(zipcode_map_csv_path)
    case_folders = iter_case_folders(dataset_root_paths)

    report = {
        "case_folders": len(case_folders),
        "missing_case_metadata": 0,
        "missing_zip_code": 0,
        "already_present": 0,
        "updated": 0,
        "unchanged": 0,
        "invalid_json": 0,
    }

    for case_folder in case_folders:
        case_id = case_folder.name
        case_metadata_path = case_folder / "case_metadata.json"
        if not case_metadata_path.exists():
            report["missing_case_metadata"] += 1
            continue

        zip_code = _normalize_zip3(study_uid_to_zip_code.get(case_id))
        if zip_code is None:
            report["missing_zip_code"] += 1
            continue

        try:
            with case_metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except json.JSONDecodeError:
            report["invalid_json"] += 1
            continue

        if not isinstance(metadata, dict):
            report["invalid_json"] += 1
            continue

        current_zip = _normalize_zip3(metadata.get(ZIP_METADATA_KEY))
        if current_zip == zip_code and not any(key in metadata for key in LEGACY_ZIP_KEYS):
            report["already_present"] += 1
            continue
        if current_zip is not None and current_zip != zip_code and not overwrite:
            report["unchanged"] += 1
            continue

        metadata[ZIP_METADATA_KEY] = zip_code
        if remove_legacy_zip_keys:
            for key in LEGACY_ZIP_KEYS:
                metadata.pop(key, None)

        with case_metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
            handle.write("\n")
        report["updated"] += 1

    print(
        "Add zip metadata summary: "
        f"case_folders={report['case_folders']}, "
        f"updated={report['updated']}, "
        f"already_present={report['already_present']}, "
        f"missing_case_metadata={report['missing_case_metadata']}, "
        f"missing_zip_code={report['missing_zip_code']}, "
        f"unchanged={report['unchanged']}, "
        f"invalid_json={report['invalid_json']}"
    )
    return report


if __name__ == "__main__":
    add_zip_codes_to_case_metadata(
        dataset_roots=dataset_roots,
        zipcode_map_csv_path=zipcode_map_csv_path,
    )
