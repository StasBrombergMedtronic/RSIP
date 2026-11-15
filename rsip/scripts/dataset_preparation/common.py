"""Common Utilities for Dataset Preparation Scripts.

This module provides shared utilities, constants, and helper functions
used across the dataset preparation pipeline.

Contents:
    - HU (Hounsfield Unit) threshold constants
    - Metadata column definitions
    - File I/O utilities for JSON and spreadsheet data
    - DICOM file detection and path resolution helpers
    - Text sanitization utilities
"""
from __future__ import annotations

import io
import json
import os
import re
import stat
import tempfile
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import Any

import pandas as pd
import pydicom

# =============================================================================
# Hounsfield Unit (HU) Constants
# =============================================================================

# Valid HU range for CT data (outside is likely padding/artifact)
HU_MIN_VALID = -1500
HU_MAX_VALID = 3000

# Standard air value for padding replacement
HU_AIR = -1000

# Minimum HU value to clip to (prevents extreme negative values)
HU_MIN_CLIP = -1023

# HU range for percentile calculation (exclude outliers)
HU_IGNORE_MIN = -1500
HU_IGNORE_MAX = 1500

# Reference percentile values for intensity normalization
REF_P5_HU = -1023  # Air/lung tissue
REF_P95_HU = 135   # Soft tissue

# =============================================================================
# Thread Pool Constants
# =============================================================================

# Default max workers based on CPU count (leave 2 cores free for system)
DEFAULT_MAX_WORKERS = max(1, (os.cpu_count() or 4) - 2)

# =============================================================================
# Metadata Column Definitions
# =============================================================================

METADATA_COLUMNS = (
    "study_instance_uid",
    "state",
    "imputed_ethnicity",
    "imputed_race",
    "patient_sex",
    "parsed_patient_age",
    "manufacturer",
    "slices",
    "series_description",
)


STUDY_COLUMNS = {"case_id", "study_uid", "study_instance_uid", "study_id"}
ZIP_COLUMNS = {
    "zipcode", "zip", "zip_code", "zip_prefix", "deid_zip_code",
    "first_3_of_zip", "first_3_digits_zipcode", "first_3_digits_zip_code",
    "zip_code_3",
}
SITE_COLUMNS = {"site", "site_id"}
STATE_COLUMNS = {"state", "state_code", "state_name"}
DEMOGRAPHIC_COLUMNS = {
    "imputed_race": ("imputed_race", 1, "imputed"),
    "imputed_ethnicity": ("imputed_ethnicity", 1, "imputed"),
    "race": ("imputed_race", 2, "provider_reported"),
    "ethnicity": ("imputed_ethnicity", 2, "provider_reported"),
    "ethnicity_updated_oct8": ("imputed_ethnicity", 3, "provider_reported_update"),
}
RELEVANT_COLUMNS = STUDY_COLUMNS | ZIP_COLUMNS | SITE_COLUMNS | STATE_COLUMNS | {
    "row_id", "accession_number", "patient_id",
} | set(METADATA_COLUMNS) | set(DEMOGRAPHIC_COLUMNS)
MISSING_VALUES = {"", "nan", "none", "null", "n/a", "na"}
STATE_ABBREVIATIONS = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
    "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "DISTRICT OF COLUMBIA": "DC", "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI",
    "IDAHO": "ID", "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS",
    "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
    "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN", "MISSISSIPPI": "MS",
    "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV",
    "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK",
    "OREGON": "OR", "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX",
    "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA",
    "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
}


# =============================================================================
# Helper Functions
# =============================================================================


def get_max_workers(requested: int | None = None, task_count: int | None = None) -> int:
    """Determine the number of worker threads to use.

    Args:
        requested: User-requested number of workers (None = use default).
        task_count: Number of tasks to process (caps workers to task count).

    Returns:
        Number of workers to use, guaranteed >= 1.

    Raises:
        ValueError: If requested workers is explicitly 0 or negative.
    """
    if requested is not None and requested < 1:
        raise ValueError("max_workers must be >= 1")

    workers = requested if requested is not None else DEFAULT_MAX_WORKERS

    if task_count is not None and task_count > 0:
        workers = min(workers, task_count)

    return max(1, workers)


def first_non_null(values: list[Any]) -> Any | None:
    """Return the first non-null value from a list.

    Args:
        values: List of values to search through.

    Returns:
        The first value that is not null/NaN, or None if all are null.
    """
    for value in values:
        if pd.notna(value):
            return value
    return None


def load_json_mapping(path: str | Path) -> dict[str, Any]:
    """Load a JSON mapping file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON as a dictionary. Empty dict if file doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json_mapping(
    mapping: dict[str, Any],
    output_path: str | Path,
    indent: int = 2,
    sort_keys: bool = True,
) -> None:
    """Save a mapping to a JSON file.

    Creates parent directories if needed. Converts Path objects to strings.

    Args:
        mapping: Dictionary to serialize.
        output_path: Target path for the JSON file.
        indent: JSON indentation level.
        sort_keys: Whether to sort dictionary keys.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert Path objects to strings
    json_mapping = {}
    for key, value in mapping.items():
        if isinstance(value, (list, tuple)):
            json_mapping[key] = [str(v) if isinstance(v, Path) else v for v in value]
        elif isinstance(value, Path):
            json_mapping[key] = str(value)
        else:
            json_mapping[key] = value

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(json_mapping, handle, indent=indent, sort_keys=sort_keys)


def load_metadata_from_spreadsheets(
    file_paths: list[Path],
    columns: tuple[str, ...] = METADATA_COLUMNS,
) -> dict[str, dict[str, Any | None]]:
    """Load and merge metadata from Excel or CSV files.

    Reads metadata from multiple files, validates required columns, and
    consolidates entries by study_instance_uid, taking the first non-null
    value for each field.

    Args:
        file_paths: Paths to .xlsx, .xls, or .csv metadata files.
        columns: Required column names (first column is the ID column).

    Returns:
        Dictionary mapping study_instance_uid to metadata entries.

    Raises:
        ValueError: If file type is unsupported or required columns are missing.
    """
    if not file_paths:
        return {}

    frames: list[pd.DataFrame] = []
    for path in file_paths:
        suffix = path.suffix.lower()
        if suffix in {".xls", ".xlsx"}:
            # Read ZIP values as text so leading zeroes survive spreadsheet
            # parsing and can be normalized correctly downstream.
            df = pd.read_excel(path, dtype={"deid_zip_code": str})
        elif suffix == ".csv":
            df = pd.read_csv(path, dtype={"deid_zip_code": str})
        else:
            raise ValueError(f"Unsupported metadata file type: {path}")

        df.columns = [str(col).strip() for col in df.columns]
        missing = [col for col in columns if col not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        # deid_zip_code is optional because most metadata tables do not carry
        # ZIP data. Include it when available, without making it a required
        # column for the other spreadsheets.
        selected_columns = list(columns)
        if "deid_zip_code" in df.columns and "deid_zip_code" not in selected_columns:
            selected_columns.append("deid_zip_code")
        frames.append(df[selected_columns])

    combined = pd.concat(frames, ignore_index=True)
    id_column = columns[0]
    combined = combined[combined[id_column].notna()]

    metadata: dict[str, dict[str, Any | None]] = {}
    for case_id, group in combined.groupby(id_column, sort=False):
        entry = {}
        metadata_columns = [col for col in combined.columns if col != id_column]
        for col in metadata_columns:
            entry[col] = first_non_null(group[col].tolist())
        metadata[str(case_id)] = entry

    return metadata


def is_dicom_file(file_name: str) -> bool:
    """Heuristically detect DICOM files based on filename.

    Treats .dcm files and extensionless files as DICOM, matching common
    series layouts where DICOM files often have no extension.

    Args:
        file_name: The filename to check.

    Returns:
        True if the file appears to be a DICOM file.
    """
    return file_name.endswith(".dcm") or "." not in file_name[-4:]


def resolve_series_folder(series_path: str | Path) -> Path | None:
    """Resolve a series path to the folder containing DICOM files.

    Handles various path formats:
    - Direct path to instances folder
    - Path to series folder containing instances subfolder
    - Path to series folder containing DICOM files directly
    - Path to a file within the series

    Args:
        series_path: Path to resolve.

    Returns:
        Path to the DICOM folder, or None if not found.
    """
    series_path = Path(series_path)

    if series_path.is_file():
        return series_path.parent

    if not series_path.is_dir():
        return None

    if series_path.name.lower() != "instances":
        instances_path = series_path / "instances"
        if instances_path.is_dir():
            return instances_path

    return series_path


def sanitize_dicom_text(value: Any) -> str | None:
    """Sanitize a DICOM text value.

    Handles bytes, strings, and other types, returning a cleaned string
    or None for empty/missing values.

    Args:
        value: Value to sanitize.

    Returns:
        Cleaned string or None if empty.
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    text = str(value).strip()
    return text if text else None


def read_dicom_header(
    file_path: Path,
    specific_tags: tuple[str, ...] | None = None,
) -> pydicom.Dataset | None:
    """Read DICOM header without pixel data.

    Args:
        file_path: Path to the DICOM file.
        specific_tags: Optional tuple of tag names to read (faster).

    Returns:
        pydicom Dataset or None if reading fails.
    """
    try:
        return pydicom.dcmread(
            file_path,
            stop_before_pixels=True,
            force=True,
            specific_tags=specific_tags,
        )
    except Exception:
        return None


def collect_metadata_files(base_dir: Path) -> list[Path]:
    """Collect all metadata spreadsheet files from a directory.

    Args:
        base_dir: Directory to search.

    Returns:
        Sorted list of .xlsx and .csv file paths.
    """
    return sorted(chain(base_dir.glob("*.xlsx"), base_dir.glob("*.csv")))


def _text(value: str) -> str:
    value = str(value).strip()
    if value.startswith('="') and value.endswith('"'):
        value = value[2:-1]
    value = value.strip("\"'").strip()
    return "" if value.casefold() in MISSING_VALUES else value


def _column(value: str) -> str:
    return re.sub(r"\s+", "_", str(value).strip().casefold())


def _zip3(value: str) -> str | None:
    value = _text(value)
    value = re.sub(r"\.0+$", "", value)
    if re.fullmatch(r"\d{1,3}", value):
        return value.zfill(3)
    if re.fullmatch(r"\d{5}(?:-\d{4})?|\d{9}", value):
        return value[:3]
    return None


def _state(value: str) -> str:
    value = " ".join(_text(value).upper().split())
    return STATE_ABBREVIATIONS.get(value, value)


def _read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    # Some Segmed exports use Windows-1252 for report text. Read the bytes
    # once, decode strictly, and record the encoding without replacing data.
    data = path.read_bytes()
    encoding = "utf-8-sig"
    try:
        decoded = data.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1252"
        decoded = data.decode(encoding)
    return pd.read_csv(io.StringIO(decoded), dtype=str, keep_default_na=False), encoding


def _read_tables(folder: Path):
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith("~$"):
            continue
        if path.name.casefold().endswith((
            "_zip_metadata.csv", "_zip_filter_report.csv",
            "_tier_filter_report.csv", "_zip_metadata_issues.csv",
        )):
            # Never feed a previous run's consolidated output back into itself.
            continue
        try:
            if path.suffix.casefold() == ".csv":
                frame, encoding = _read_csv(path)
                yield path, None, frame, encoding
            elif path.suffix.casefold() == ".xlsx":
                with pd.ExcelFile(path) as workbook:
                    for sheet in workbook.sheet_names:
                        yield path, sheet, pd.read_excel(
                            workbook, sheet_name=sheet, dtype=str, keep_default_na=False
                        ), None
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read metadata file {path}: {exc}") from exc


def _metadata_records(folder: Path):
    records = []
    tables = []
    for path, sheet, frame, encoding in _read_tables(folder):
        columns = [_column(col) for col in frame.columns]
        table = {"file": str(path), "sheet": sheet, "rows": len(frame)}
        if encoding is not None:
            table["encoding"] = encoding
        tables.append(table)
        has_study_identifier = bool(set(columns).intersection(
            STUDY_COLUMNS | {"row_id", "accession_number"}
        ))
        # This specific patient-level export supplies ethnicity only. It must
        # never make patient IDs a general study/geography join mechanism.
        patient_ethnicity_update = (
            not has_study_identifier
            and {"patient_id", "ethnicity_updated_oct8"}.issubset(columns)
        )
        if not has_study_identifier and not patient_ethnicity_update:
            table["skipped_reason"] = "no_study_identifier"
            continue
        for row_number, values in enumerate(frame.itertuples(index=False, name=None), 2):
            fields = defaultdict(set)
            metadata = {}
            demographic_columns = {}
            for column, value in zip(columns, values):
                if column not in RELEVANT_COLUMNS:
                    continue
                if patient_ethnicity_update and column not in {"patient_id", "ethnicity_updated_oct8"}:
                    continue
                value = _text(value)
                if not value:
                    continue
                if column in STUDY_COLUMNS:
                    fields["study_ids"].add(value)
                elif column == "patient_id":
                    fields["patient_ids"].add(value)
                elif column in {"row_id", "accession_number"}:
                    fields[column].add(value)
                elif column in SITE_COLUMNS:
                    fields["sites"].add(value.casefold())
                elif column in STATE_COLUMNS:
                    fields["states"].update(
                        _state(part) for part in re.split(r"[/;|]", value) if _text(part)
                    )
                elif column in ZIP_COLUMNS:
                    zipcode = _zip3(value)
                    fields["zipcodes" if zipcode else "invalid_zipcodes"].add(
                        zipcode or value
                    )
                    if column == "deid_zip_code" and zipcode:
                        metadata.setdefault(column, value)
                elif column in DEMOGRAPHIC_COLUMNS:
                    key, priority, _ = DEMOGRAPHIC_COLUMNS[column]
                    previous = demographic_columns.get(key)
                    if previous is None or priority > DEMOGRAPHIC_COLUMNS[previous][1]:
                        metadata[key] = value
                        demographic_columns[key] = column
                elif column in METADATA_COLUMNS:
                    # Tables are read as text to preserve identifiers and ZIPs.
                    # Retain numeric ages/counts as numbers for existing consumers.
                    if column in {"parsed_patient_age", "slices"}:
                        numeric = pd.to_numeric(value, errors="coerce")
                        if pd.notna(numeric):
                            value = numeric.item() if hasattr(numeric, "item") else numeric
                    metadata.setdefault(column, value)
            if not fields:
                continue
            records.append({
                "fields": fields,
                "metadata": metadata,
                "demographic_columns": demographic_columns,
                "patient_ethnicity_update": patient_ethnicity_update,
                "source": {"file": str(path), "sheet": sheet, "row": row_number},
            })
    return records, tables


def _merge_demographics(entry: dict, record: dict, method: str) -> None:
    """Keep legacy keys, while recording whether values were actually imputed."""
    for key, column in record["demographic_columns"].items():
        _, priority, kind = DEMOGRAPHIC_COLUMNS[column]
        previous = entry["demographic_sources"].get(key)
        if previous is None or priority > DEMOGRAPHIC_COLUMNS[previous["column"]][1]:
            entry[key] = record["metadata"][key]
            entry["demographic_sources"][key] = {
                **record["source"], "column": column, "kind": kind, "matched_by": method,
            }


def collate_metadata(metadata_folder: str | Path) -> tuple[dict, dict]:
    """Rebuild and atomically save all_metadata_by_case.json from source tables.

    CSVs and every XLSX sheet directly in metadata_folder are read in sorted
    file order and workbook sheet/row order. Missing columns are allowed; scalar
    metadata uses the first nonempty value. Provider race/ethnicity takes
    precedence over imputed fields, and the nonempty October ethnicity update
    takes precedence over older ethnicity. Legacy imputed_* keys remain, with
    demographic_sources identifying the source column and reported/imputed kind.
    Geography candidates and provenance are retained, with scalar ZIP/state
    exposed only when unambiguous.

    Resolve records using study IDs, row IDs, then accessions.
    Accessions are used only when their study mapping is unambiguous. Patient
    identifiers are not used for study/geography resolution. They link only the
    patient-level ethnicity update to already-resolved studies; conflicting
    update values are reported and left unapplied.
    Return (metadata_by_study_uid, diagnostics). An empty source folder writes {}.
    Reading or serialization failures leave the previous artifact intact.
    """
    folder = Path(metadata_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Metadata folder not found: {folder}")
    records, tables = _metadata_records(folder)
    indexes = {key: defaultdict(set) for key in ("row_id", "accession_number")}
    for record in records:
        fields = record["fields"]
        for key, index in indexes.items():
            for identifier in fields[key]:
                index[identifier].update(fields["study_ids"])

    entries = {}
    case_patients = defaultdict(set)
    ethnicity_updates = defaultdict(list)
    unresolved = []
    resolutions = Counter()
    for record in records:
        fields, source = record["fields"], record["source"]
        if record["patient_ethnicity_update"]:
            if record["metadata"].get("imputed_ethnicity"):
                for patient_id in fields["patient_ids"]:
                    ethnicity_updates[patient_id].append(record)
            continue
        direct = fields["study_ids"]
        row_matches = set().union(*(indexes["row_id"][key] for key in fields["row_id"]))
        accession_matches = set().union(*(
            indexes["accession_number"][key] for key in fields["accession_number"]
        ))
        candidates = direct | row_matches
        method = "study_id" if direct else "row_id"
        if candidates:
            # An ambiguous accession does not override a precise study/row ID.
            # A unique but contradictory accession is evidence of a bad join.
            if len(accession_matches) == 1:
                candidates |= accession_matches
        else:
            candidates = accession_matches
            method = "accession_number"

        if len(candidates) != 1:
            reason = "conflicting_identity" if candidates else "missing_identity_mapping"
            unresolved.append({
                **source, "reason": reason, "candidate_case_ids": sorted(candidates),
                "identifiers": {
                    key: sorted(fields[key])
                    for key in ("study_ids", "row_id", "accession_number")
                },
                "sites": sorted(fields["sites"]),
                "zipcodes": sorted(fields["zipcodes"]),
                "states": sorted(fields["states"]),
                "invalid_zipcodes": sorted(fields["invalid_zipcodes"]),
            })
            # Contradictory study/row mappings also invalidate the implicated
            # studies. An accession-only ambiguous row is simply left unjoined.
            affected = candidates if direct or row_matches else set()
            for case_id in sorted(affected):
                entry = entries.setdefault(case_id, _empty_entry())
                entry["identity_conflicts"].append(source)
            continue

        resolutions[method] += 1
        case_id = next(iter(candidates))
        entry = entries.setdefault(case_id, _empty_entry())
        case_patients[case_id].update(fields["patient_ids"])
        for key in ("sites", "zipcodes", "states", "invalid_zipcodes"):
            entry[key].update(fields[key])
        for key, value in record["metadata"].items():
            if key not in record["demographic_columns"] and entry[key] is None:
                entry[key] = value
        _merge_demographics(entry, record, method)
        provenance = {**source, "matched_by": method}
        if fields["states"]:
            provenance["states"] = sorted(fields["states"])
        entry["sources"].append(provenance)

    update_conflicts = {}
    updates_applied = 0
    for case_id, patient_ids in sorted(case_patients.items()):
        matching = [record for patient_id in sorted(patient_ids)
                    for record in ethnicity_updates.get(patient_id, [])]
        if not matching or entries[case_id]["identity_conflicts"]:
            continue
        values = {record["metadata"]["imputed_ethnicity"] for record in matching}
        if len(values) != 1:
            update_conflicts[case_id] = sorted(values)
            continue
        record = matching[0]
        _merge_demographics(entries[case_id], record, "patient_id_ethnicity_update")
        entries[case_id]["sources"].append({
            **record["source"], "matched_by": "patient_id_ethnicity_update",
        })
        updates_applied += 1

    serialized = {}
    for case_id, entry in sorted(entries.items()):
        # Never let an alternate scalar ZIP field bypass a geography conflict.
        zip_is_resolved = (
            len(entry["zipcodes"]) == 1
            and not entry["invalid_zipcodes"]
            and not entry["identity_conflicts"]
        )
        entry["first_3_digits_zip_code"] = (
            next(iter(entry["zipcodes"])) if zip_is_resolved else None
        )
        entry["deid_zip_code"] = (
            entry["deid_zip_code"] or entry["first_3_digits_zip_code"]
        ) if zip_is_resolved else None
        entry["state"] = (
            next(iter(entry["states"]))
            if len(entry["states"]) == 1 and not entry["identity_conflicts"] else None
        )
        serialized[case_id] = {
            key: sorted(value) if isinstance(value, set) else value
            for key, value in entry.items()
        }
    diagnostics = {
        "tables": tables,
        "source_rows": len(records),
        "resolved_rows_by_method": dict(resolutions),
        "unresolved_rows": unresolved,
        "demographic_updates": {
            "applied_cases": updates_applied, "conflicting_cases": update_conflicts,
        },
        "conflicts": {
            case_id: {
                "sites": entry["sites"], "zipcodes": entry["zipcodes"],
                "states": entry["states"],
                "invalid_zipcodes": entry["invalid_zipcodes"],
                "identity_conflicts": entry["identity_conflicts"],
            }
            for case_id, entry in serialized.items()
            if len(entry["sites"]) > 1 or len(entry["zipcodes"]) > 1
            or len(entry["states"]) > 1
            or entry["invalid_zipcodes"] or entry["identity_conflicts"]
        },
    }
    _write_metadata_json(serialized, folder / "all_metadata_by_case.json")
    return serialized, diagnostics


def _empty_entry() -> dict:
    return {
        **dict.fromkeys(METADATA_COLUMNS[1:]),
        "deid_zip_code": None,
        "demographic_sources": {},
        "sites": set(), "zipcodes": set(), "states": set(), "invalid_zipcodes": set(),
        "sources": [], "identity_conflicts": [],
    }


def _write_metadata_json(metadata: dict, output_path: Path) -> None:
    """Replace a metadata artifact only after the entire JSON is written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(output_path.stat().st_mode) if output_path.exists() else 0o644
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(metadata, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        temporary_path.chmod(mode)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def aggregate_excel_metadata_into_json(
    base_dir: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Refresh the shared metadata JSON and optionally export a second copy.

    All CSV/XLSX source tables belong in base_dir, including partial geography
    tables. The canonical all_metadata_by_case.json is refreshed on every call;
    output_path, when supplied, receives the same mapping as an additional export.
    """
    metadata, _ = collate_metadata(base_dir)
    canonical_path = Path(base_dir) / "all_metadata_by_case.json"
    if output_path is not None and Path(output_path).resolve() != canonical_path.resolve():
        _write_metadata_json(metadata, Path(output_path))
    return metadata


def looks_like_uid(text: str) -> bool:
    """Check if text looks like a DICOM UID (series of digits separated by dots).
    
    Args:
        text: Text to check.
        
    Returns:
        True if text appears to be a DICOM UID.
    """
    parts = text.split(".")
    if len(parts) < 2:
        return False
    return all(part.isdigit() for part in parts if part)


def iter_case_folders(dataset_roots: list[Path]) -> list[Path]:
    """Iterate over case folders in dataset roots.
    
    Searches for folders that look like DICOM UIDs, either directly under
    the dataset root or one level deep.
    
    Args:
        dataset_roots: List of directories containing processed case folders.
        
    Returns:
        List of case folder paths.
    """
    case_folders: list[Path] = []
    seen: set[Path] = set()
    for dataset_root in dataset_roots:
        for entry in dataset_root.iterdir():
            if not entry.is_dir():
                continue
            if looks_like_uid(entry.name):
                if entry not in seen:
                    case_folders.append(entry)
                    seen.add(entry)
                continue
            for case_dir in entry.iterdir():
                if case_dir.is_dir() and looks_like_uid(case_dir.name):
                    if case_dir not in seen:
                        case_folders.append(case_dir)
                        seen.add(case_dir)
    return case_folders
