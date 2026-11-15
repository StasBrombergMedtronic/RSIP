"""Case Metadata Generation and Persistence Module.

This module generates and saves per-case metadata files for processed CT datasets.
It combines information from external metadata spreadsheets with DICOM header
information and NIfTI voxel spacing to create comprehensive case records.

Generated metadata includes:
    - Patient demographics (age, sex, state, zip code, ethnicity, race)
    - Scan parameters (manufacturer, series description)
    - Volume geometry (shape, spacing)
    - Series identification (sequence_name, study_instance_uid)

Output files per case:
    - case_metadata.json: Structured metadata for downstream processing
    - dicom_metadata.txt: Full DICOM header dump for debugging/reference

Workflow:
    1. Collate metadata from Excel/CSV files using `collate_metadata()`
    2. Iterate over processed dataset directories
    3. Match with series mapping to locate source DICOM files
    4. Extract DICOM header information
    5. Write per-case metadata files
    6. Generate summary report with missing field statistics

Example:
    >>> from save_case_metadatas import generate_case_metadata
    >>> report = generate_case_metadata(
    ...     dataset_roots=["/processed/train", "/processed/test"],
    ...     raw_dataset_root_dir="/raw/dicoms",
    ...     all_metadata_path="/metadata/all_cases.json",
    ...     case_series_mapping_path="/metadata/series_mapping.json",
    ... )
"""
from pathlib import Path
import json
import math
import re
import nibabel as nib
import pandas as pd
import pydicom

from rsip.scripts.dataset_preparation.common import (
    METADATA_COLUMNS,
    load_metadata_from_spreadsheets,
    load_json_mapping,
    is_dicom_file,
    resolve_series_folder,
    sanitize_dicom_text,
    read_dicom_header,
    collate_metadata,
    looks_like_uid,
    iter_case_folders,
)

def load_metadata(file_paths: list[Path]) -> dict[str, dict[str, object | None]]:
    """Load and merge metadata from Excel or CSV files.

    Reads metadata from multiple files, validates required columns, and
    consolidates entries by study_instance_uid, taking the first non-null
    value for each field.

    Args:
        file_paths: Paths to .xlsx, .xls, or .csv metadata files.

    Returns:
        Dictionary mapping study_instance_uid to metadata entries.

    Raises:
        ValueError: If file type is unsupported or required columns are missing.
    """
    return load_metadata_from_spreadsheets(file_paths, METADATA_COLUMNS)


def _normalize_metadata_value(value: object) -> object | None:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def _normalize_zip3(value: object) -> str | None:
    value = _normalize_metadata_value(value)
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    numeric_match = re.fullmatch(r"\d+(?:\.0+)?", text)
    if numeric_match:
        digits = text.split(".", maxsplit=1)[0]
        return digits.zfill(3) if len(digits) <= 3 else digits[:3]

    leading_digits = re.match(r"^(\d{1,3})", text)
    if leading_digits:
        return leading_digits.group(1).zfill(3)

    return text


def _metadata_zip_code(metadata_entry: dict[str, object | None]) -> str | None:
    zip_fields = (
        "first_3_digits_zip_code",
        "First_3_digits_ZipCode",
        "zip_code_3",
        "deid_zip_code",
    )
    for field in zip_fields:
        zip_code = _normalize_zip3(metadata_entry.get(field))
        if zip_code is not None:
            return zip_code
    return None


def _sorted_dicom_files(series_folder: Path) -> list[Path]:
    dicom_files = [
        p for p in series_folder.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    return sorted(dicom_files, key=lambda p: p.name)


def _write_dicom_metadata_txt(
    ds: pydicom.Dataset | None,
    dicom_file: Path | None,
    output_path: Path,
) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        if ds is None:
            handle.write("No readable DICOM header.\n")
            return
        if dicom_file is not None:
            handle.write(f"--- File: {dicom_file.name} ---\n")
        for elem in ds:
            handle.write(f"{elem.tag} {elem.name}: {elem.value}\n")
        handle.write("\n")


def _safe_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_patient_age(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    text = str(value).strip()
    if not text:
        return None
    match = re.match(r"^(\d+)\s*([YMWD]?)", text, re.IGNORECASE)
    if not match:
        return None
    number = int(match.group(1))
    unit = match.group(2).upper() if match.group(2) else "Y"
    if unit == "Y":
        return number
    if unit == "M":
        return int(round(number / 12))
    if unit == "W":
        return int(round(number / 52))
    if unit == "D":
        return int(round(number / 365))
    return number


def _series_shape(dicom_files: list[Path], ds0: pydicom.Dataset | None) -> list[int] | None:
    if ds0 is None or not dicom_files:
        return None
    rows = _safe_int(getattr(ds0, "Rows", None))
    cols = _safe_int(getattr(ds0, "Columns", None))
    if rows is None or cols is None:
        return None
    return [len(dicom_files), rows, cols]


def _nifti_spacing(nifti_path: Path) -> list[float]:
    """Read spatial voxel spacing in NIfTI axis order without loading voxel data."""
    spacing = [float(value) for value in nib.load(nifti_path).header.get_zooms()[:3]]
    if len(spacing) != 3 or any(not math.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError(f"Expected three finite, positive spatial spacings, got {spacing}")
    return spacing


def _find_dataset_name(raw_root: Path, case_id: str) -> str | None:
    for dataset_dir in raw_root.iterdir():
        if not dataset_dir.is_dir():
            continue
        candidate = dataset_dir / "dicomweb" / "studies" / case_id
        if candidate.exists():
            return dataset_dir.name
        candidate = dataset_dir / case_id
        if candidate.exists():
            return dataset_dir.name
    return None


def _resolve_series_path(
    series_value: object,
    raw_root: Path | None,
    dataset_name: str | None,
    case_id: str,
    dataset_name_cache: dict[str, str | None],
) -> Path | None:
    if series_value is None:
        return None
    series_path = Path(str(series_value))
    if series_path.exists():
        return series_path

    if raw_root is None:
        return series_path

    if not series_path.is_absolute():
        candidate = raw_root / series_path
        if candidate.exists():
            return candidate

    if case_id in dataset_name_cache:
        discovered_dataset_name = dataset_name_cache[case_id]
    else:
        discovered_dataset_name = _find_dataset_name(raw_root, case_id)
        dataset_name_cache[case_id] = discovered_dataset_name

    dataset_roots = []
    if dataset_name is not None:
        dataset_roots.append(raw_root / dataset_name)
    if (
        discovered_dataset_name is not None
        and discovered_dataset_name != dataset_name
    ):
        dataset_roots.append(raw_root / discovered_dataset_name)
    dataset_roots.append(raw_root)

    candidates = []
    seen_roots = set()
    for dataset_root in dataset_roots:
        key = dataset_root.resolve()
        if key in seen_roots:
            continue
        seen_roots.add(key)
        candidates.extend(
            [
                (
                    dataset_root
                    / "dicomweb"
                    / "studies"
                    / case_id
                    / "series"
                    / series_path.name
                ),
                dataset_root / case_id / series_path.name,
            ]
        )

    for candidate in candidates:
        resolved_folder = resolve_series_folder(candidate)
        if resolved_folder is not None and resolved_folder.exists():
            return resolved_folder

    return series_path


def _series_id_from_value(series_value: object) -> str | None:
    if series_value is None:
        return None
    text = str(series_value).strip()
    if not text:
        return None
    series_path = Path(text)
    if series_path.name.lower() == "instances":
        return series_path.parent.name
    return series_path.name


def generate_case_metadata(
    dataset_roots: list[str | Path],
    raw_dataset_root_dir: str | Path,
    all_metadata_path: str | Path,
    case_series_mapping_path: str | Path,
    report_path: str | Path | None = None,
    only_write_cases_in_series_mapping: bool = False,
) -> dict[str, object]:
    """Generate per-case metadata files for processed CT datasets.

    Iterates over case folders in dataset_roots, combines metadata from
    external files with DICOM header information, and writes:
    - case_metadata.json: Structured metadata for each case
    - dicom_metadata.txt: Full DICOM header dump

    Args:
        dataset_roots: List of directories containing processed case folders.
        raw_dataset_root_dir: Root of raw DICOM data for path resolution.
        all_metadata_path: Path to aggregated metadata JSON file.
        case_series_mapping_path: Path to case-to-series mapping JSON.
        report_path: Optional path for generation report (default: in first root).
        only_write_cases_in_series_mapping: When True, only write metadata for
            case IDs that appear as keys in case_series_mapping_path.

    Returns:
        Report dictionary with statistics on processed cases and missing fields.

    Raises:
        ValueError: If dataset_roots is empty.
        FileNotFoundError: If any dataset root doesn't exist.
    """
    if not dataset_roots:
        raise ValueError("dataset_roots cannot be empty.")
    dataset_root_paths = [Path(root) for root in dataset_roots]
    missing_roots = [root for root in dataset_root_paths if not root.exists()]
    if missing_roots:
        missing_text = ", ".join(str(root) for root in missing_roots)
        raise FileNotFoundError(f"Dataset root not found: {missing_text}")

    raw_root = Path(raw_dataset_root_dir) if raw_dataset_root_dir else None
    if raw_root is not None and not raw_root.exists():
        print(f"Raw dataset root not found: {raw_root}")
        raw_root = None

    all_metadata = load_json_mapping(Path(all_metadata_path))
    series_mapping = load_json_mapping(Path(case_series_mapping_path))
    mapped_case_ids = {str(case_id).strip() for case_id in series_mapping if str(case_id).strip()}

    case_folders = iter_case_folders(dataset_root_paths)
    report = {
        "cases_total": len(case_folders),
        "cases_written": 0,
        "missing_series_mapping": [],
        "missing_series_data": [],
        "missing_metadata": [],
        "dicom_read_failed": [],
        "nifti_errors": [],
        "skipped_not_in_series_mapping": [],
        "missing_fields": {
            "imputed_ethnicity": [],
            "imputed_race": [],
            "manufacturer": [],
            "patient_age": [],
            "patient_sex": [],
            "sequence_name": [],
            "series_description": [],
            "shape": [],
            "spacing": [],
            "state": [],
            "first_3_digits_zip_code": [],
        },
    }

    dataset_name_cache: dict[str, str | None] = {}

    for case_folder in case_folders:
        case_id = case_folder.name
        if only_write_cases_in_series_mapping and case_id not in mapped_case_ids:
            report["skipped_not_in_series_mapping"].append(case_id)
            continue

        # If parent folder doesn't look like a UID, it's a dataset name subdirectory
        dataset_name = None if looks_like_uid(case_folder.parent.name) else case_folder.parent.name

        metadata_entry = all_metadata.get(case_id)
        if not isinstance(metadata_entry, dict):
            metadata_entry = {}
            report["missing_metadata"].append(case_id)

        series_value = series_mapping.get(case_id)
        if not series_value:
            report["missing_series_mapping"].append(case_id)
            series_value = None
        if isinstance(series_value, (list, tuple, set)):
            series_value = next(
                (item for item in series_value if item is not None and str(item).strip()),
                None,
            )
        sequence_name = _series_id_from_value(series_value)

        series_folder = None
        dicom_files: list[Path] = []
        if series_value is not None:
            resolved = _resolve_series_path(
                series_value,
                raw_root,
                dataset_name,
                case_id,
                dataset_name_cache,
            )
            if resolved is not None:
                resolved_folder = resolve_series_folder(Path(resolved))
                if resolved_folder is not None and resolved_folder.exists():
                    dicom_files = _sorted_dicom_files(resolved_folder)
                    if dicom_files:
                        series_folder = resolved_folder

        if series_folder is None:
            report["missing_series_data"].append(case_id)

        ds0 = None
        ds0_file = None
        if dicom_files:
            for dicom_file in dicom_files:
                ds0 = read_dicom_header(dicom_file)
                if ds0 is not None:
                    ds0_file = dicom_file
                    break
            if ds0 is None:
                report["dicom_read_failed"].append(case_id)

        if ds0 is not None:
            dicom_metadata_path = case_folder / "dicom_metadata.txt"
            _write_dicom_metadata_txt(ds0, ds0_file, dicom_metadata_path)

        manufacturer = sanitize_dicom_text(getattr(ds0, "Manufacturer", None)) if ds0 else None
        series_description = sanitize_dicom_text(
            getattr(ds0, "SeriesDescription", None)
        ) if ds0 else None
        patient_sex = sanitize_dicom_text(getattr(ds0, "PatientSex", None)) if ds0 else None
        patient_age = _parse_patient_age(getattr(ds0, "PatientAge", None)) if ds0 else None
        shape = _series_shape(dicom_files, ds0)
        nifti_path = case_folder / "CT.nii.gz"
        if not nifti_path.exists():
            nifti_path = case_folder / "CT.nii"
        try:
            spacing = _nifti_spacing(nifti_path)
        except Exception as exc:
            spacing = None
            report["nifti_errors"].append({
                "case_id": case_id,
                "file_path": str(nifti_path),
                "error": str(exc),
            })
            print(f"ERROR: NIfTI spacing for case {case_id} ({nifti_path}): {exc}")

        short_metadata = {
            "study_instance_uid": case_id,
            "state": _normalize_metadata_value(metadata_entry.get("state")),
            "first_3_digits_zip_code": _metadata_zip_code(metadata_entry),
            "imputed_ethnicity": _normalize_metadata_value(
                metadata_entry.get("imputed_ethnicity")
            ),
            "imputed_race": _normalize_metadata_value(metadata_entry.get("imputed_race")),
            "patient_age": patient_age,
            "patient_sex": patient_sex,
            "manufacturer": manufacturer,
            "sequence_name": sequence_name,
            "series_description": series_description,
            "shape": shape,
            "spacing": spacing,
        }
        # The legacy imputed_* keys may contain provider-reported Segmed values.
        # Retain their provenance so consumers can distinguish the two kinds.
        if metadata_entry.get("demographic_sources"):
            short_metadata["demographic_sources"] = metadata_entry["demographic_sources"]

        for key, value in short_metadata.items():
            if key == "study_instance_uid":
                continue
            if value is None:
                report["missing_fields"][key].append(case_id)

        has_metadata = any(
            value is not None
            for key, value in short_metadata.items()
            if key != "study_instance_uid"
        )
        if has_metadata:
            short_metadata_path = case_folder / "case_metadata.json"
            with short_metadata_path.open("w", encoding="utf-8") as handle:
                json.dump(short_metadata, handle, indent=2)
            report["cases_written"] += 1

    if report_path is None:
        report_path = dataset_root_paths[0] / "case_metadata_report.json"
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(
        "Case metadata summary: "
        f"total={report['cases_total']}, "
        f"written={report['cases_written']}, "
        f"skipped_not_in_mapping={len(report['skipped_not_in_series_mapping'])}, "
        f"missing_series={len(report['missing_series_mapping'])}, "
        f"missing_series_data={len(report['missing_series_data'])}, "
        f"missing_metadata={len(report['missing_metadata'])}, "
        f"dicom_failed={len(report['dicom_read_failed'])}, "
        f"nifti_errors={len(report['nifti_errors'])}"
    )
    return report


if __name__ == "__main__":

    # 1. Refresh the shared artifact from all source tables in one folder.
    metadata_folder = Path(
        "/NAS/Medical/Lungs/Medtronic/lung_seg/metadatas/metadatas_segmed"
    )
    collate_metadata(metadata_folder)

    # 2. generate per-case metadata files in the processed dataset
    report = generate_case_metadata(
        dataset_roots=[
            r"/NAS/Medical/Lungs/Medtronic/lung_seg/medtronic_500_final_test"
        ],
        raw_dataset_root_dir=r"/NAS/Medical/Lungs/Medtronic/lung_seg/raw_data",
        all_metadata_path=metadata_folder / "all_metadata_by_case.json",
        case_series_mapping_path="/workspace/debug/best_series_mapping_segmed_test_1_test_high.json",
        only_write_cases_in_series_mapping=True,
    )
