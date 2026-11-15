"""Dataset Statistics Analysis Module.

This module provides utilities for analyzing and visualizing CT scan dataset
metadata. It includes functionality for:

- Enriching metadata with DICOM header information (manufacturer, series description)
- Filtering datasets based on demographic or categorical criteria
- Generating histogram visualizations of metadata distributions
- Resolving series paths within raw DICOM directory structures

Typical workflow:
    1. Add DICOM-derived fields using `add_metadata_from_series()`
    2. Filter based on criteria using `filter_mapping_by_stats()`
    3. Visualize distributions using `plot_metadata_histograms()`

Example:
    >>> from dataset_statistics import plot_metadata_histograms
    >>> plot_metadata_histograms(
    ...     metadata_json_path="metadata.json",
    ...     best_series_json_path="series_mapping.json",
    ...     exclude_categories={"patient_sex": "M"},
    ... )
"""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd
import pydicom

from rsip.scripts.dataset_preparation.common import (
    aggregate_excel_metadata_into_json,
    load_json_mapping,
    save_json_mapping,
    is_dicom_file,
    resolve_series_folder,
    sanitize_dicom_text,
)

def _normalize_series_list(series_list: object) -> list[object]:
    if series_list is None:
        return []
    if isinstance(series_list, (list, tuple, set)):
        return list(series_list)
    return [series_list]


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


def _parse_float_value(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    text = str(value).strip()
    if not text:
        return None
    match = re.match(r"^([-+]?\d+(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


def _normalize_patient_height_meters(value: object) -> float | None:
    height = _parse_float_value(value)
    if height is None or height <= 0:
        return None
    if height > 3 and height <= 300:
        return height / 100.0
    if height > 3:
        return None
    return height


def _compute_bmi(patient_weight: object, patient_height_m: object) -> float | None:
    weight = _parse_float_value(patient_weight)
    height_m = _normalize_patient_height_meters(patient_height_m)
    if weight is None or height_m is None or height_m <= 0:
        return None
    bmi = weight / (height_m * height_m)
    if bmi <= 0 or bmi > 120:
        return None
    return round(bmi, 2)


def _find_case_dataset_root(
    raw_root: Path,
    case_id: str,
    dataset_root_cache: dict[str, Path | None],
) -> Path | None:
    if case_id in dataset_root_cache:
        return dataset_root_cache[case_id]

    candidate = raw_root / "dicomweb" / "studies" / case_id
    if candidate.exists():
        dataset_root_cache[case_id] = raw_root
        return raw_root

    candidate = raw_root / case_id
    if candidate.exists():
        dataset_root_cache[case_id] = raw_root
        return raw_root

    dataset_root = None
    for dataset_dir in raw_root.iterdir():
        if not dataset_dir.is_dir():
            continue
        if (dataset_dir / "dicomweb" / "studies" / case_id).exists():
            dataset_root = dataset_dir
            break
        if (dataset_dir / case_id).exists():
            dataset_root = dataset_dir
            break

    dataset_root_cache[case_id] = dataset_root
    return dataset_root


def find_series_in_raw_dicom(
    series_list: object,
    raw_dicom_path: str | Path | None,
    case_id: str,
    dataset_root_cache: dict[str, Path | None] | None = None,
) -> list[str]:
    """Resolve series identifiers to full paths within a raw DICOM directory.

    Attempts to locate series folders by checking:
    1. If the path already exists as given
    2. Relative to raw_dicom_path
    3. Within the dicomweb/studies/case_id/series/ structure
    4. Within the direct case_id/series_uid structure

    Args:
        series_list: Series UID(s) or path(s) to resolve.
        raw_dicom_path: Root directory of raw DICOM data.
        case_id: Study instance UID for the case.
        dataset_root_cache: Optional cache for dataset root lookups.

    Returns:
        List of resolved series paths as strings.
    """
    normalized = _normalize_series_list(series_list)
    if not normalized:
        return []

    if raw_dicom_path is None:
        return [str(item) for item in normalized if item is not None]

    raw_root = Path(raw_dicom_path)
    if not raw_root.exists():
        return [str(item) for item in normalized if item is not None]

    if dataset_root_cache is None:
        dataset_root_cache = {}

    dataset_root = _find_case_dataset_root(raw_root, case_id, dataset_root_cache)
    resolved: list[str] = []
    for series_value in normalized:
        if series_value is None:
            continue
        series_text = str(series_value).strip()
        if not series_text:
            continue

        series_path = Path(series_text)
        if series_path.exists():
            resolved.append(str(series_path))
            continue

        if not series_path.is_absolute():
            candidate = raw_root / series_path
            if candidate.exists():
                resolved.append(str(candidate))
                continue

        if len(series_path.parts) == 1 and dataset_root is not None:
            candidates = [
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
            for candidate in candidates:
                resolved_folder = resolve_series_folder(candidate)
                if resolved_folder is not None and resolved_folder.exists():
                    resolved.append(str(resolved_folder))
                    break
            else:
                resolved.append(series_text)
            continue

        resolved.append(series_text)

    return resolved


def _read_series_metadata(
    series_path: Path,
) -> tuple[
    str | None,
    str | None,
    int | None,
    int | None,
    str | None,
    float | None,
    float | None,
]:
    series_folder = resolve_series_folder(series_path)
    if series_folder is None or not series_folder.exists():
        return None, None, None, None, None, None, None
    dicom_files = [
        p for p in series_folder.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return None, None, None, None, None, None, None

    slices = len(dicom_files)
    manufacturer = None
    series_description = None
    patient_age = None
    patient_sex = None
    patient_weight = None
    patient_height = None
    for dicom_file in dicom_files:
        try:
            ds = pydicom.dcmread(
                dicom_file,
                stop_before_pixels=True,
                force=True,
                specific_tags=(
                    "Manufacturer",
                    "SeriesDescription",
                    "PatientAge",
                    "PatientSex",
                    "PatientWeight",
                    "PatientSize",
                ),
            )
        except Exception:
            continue
        if manufacturer is None:
            manufacturer = sanitize_dicom_text(getattr(ds, "Manufacturer", None))
        if series_description is None:
            series_description = sanitize_dicom_text(getattr(ds, "SeriesDescription", None))
        if patient_age is None:
            patient_age = _parse_patient_age(getattr(ds, "PatientAge", None))
        if patient_sex is None:
            patient_sex = sanitize_dicom_text(getattr(ds, "PatientSex", None))
        if patient_weight is None:
            patient_weight = _parse_float_value(getattr(ds, "PatientWeight", None))
        if patient_height is None:
            patient_height = _parse_float_value(getattr(ds, "PatientSize", None))
        if (
            manufacturer is not None
            and series_description is not None
            and patient_age is not None
            and patient_sex is not None
            and patient_weight is not None
            and patient_height is not None
        ):
            break

    return (
        manufacturer,
        series_description,
        slices,
        patient_age,
        patient_sex,
        patient_weight,
        patient_height,
    )


def _collapse_repeated_terms(value: object) -> object:
    try:
        if pd.isna(value):
            return value
    except Exception:
        pass
    if not isinstance(value, str):
        return value
    if "," not in value:
        return value
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        return value
    normalized = [" ".join(part.split()).lower() for part in parts]
    if all(item == normalized[0] for item in normalized):
        return parts[0]
    return value


def _normalize_exclusions(
    exclude_categories: dict[str, object | list[object] | set[object]],
) -> dict[str, list[object]]:
    normalized_exclusions: dict[str, list[object]] = {}
    for col, excluded in exclude_categories.items():
        if isinstance(excluded, (list, set, tuple)):
            normalized_exclusions[col] = list(excluded)
        else:
            normalized_exclusions[col] = [excluded]
    return normalized_exclusions


def _normalize_text_values(
    values: object | list[object] | set[object] | tuple[object, ...] | None,
) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, (list, set, tuple)):
        raw_values = values
    else:
        raw_values = [values]

    normalized_values: set[str] = set()
    for value in raw_values:
        if value is None:
            continue
        value_text = str(value).strip()
        if value_text:
            normalized_values.add(value_text)
    return normalized_values


def _is_nan(value: object) -> bool:
    try:
        result = pd.isna(value)
    except Exception:
        return False
    return result if isinstance(result, bool) else False


def _should_exclude_entry(
    entry: dict[str, object | None],
    normalized_exclusions: dict[str, list[object]],
    exclude_mode: str,
) -> bool:
    matches: list[bool] = []
    for col, excluded_values in normalized_exclusions.items():
        if col not in entry:
            matches.append(False)
            continue
        value = entry[col]
        if _is_nan(value):
            matches.append(any(_is_nan(excluded) for excluded in excluded_values))
            continue
        match = False
        for excluded in excluded_values:
            try:
                if value == excluded:
                    match = True
                    break
            except Exception:
                continue
        matches.append(match)
    if not matches:
        return False
    if exclude_mode == "and":
        return all(matches)
    return any(matches)


def _filter_metadata_by_exclusions(
    metadata: dict[str, dict[str, object | None]],
    exclude_categories: dict[str, object | list[object] | set[object]] | None,
    exclude_mode: str = "or",
) -> tuple[dict[str, dict[str, object | None]], set[str]]:
    if not exclude_categories:
        return metadata, set()
    exclude_mode = exclude_mode.strip().lower()
    if exclude_mode not in {"and", "or"}:
        raise ValueError("exclude_mode must be 'and' or 'or'.")
    normalized_exclusions = _normalize_exclusions(exclude_categories)

    kept: dict[str, dict[str, object | None]] = {}
    excluded_case_ids: set[str] = set()
    for case_id, entry in metadata.items():
        if not isinstance(entry, dict):
            kept[case_id] = entry
            continue
        if _should_exclude_entry(entry, normalized_exclusions, exclude_mode):
            excluded_case_ids.add(case_id)
            continue
        kept[case_id] = entry
    return kept, excluded_case_ids


def _has_valid_numeric(value: object) -> bool:
    parsed = _parse_float_value(value)
    if parsed is None:
        return False
    if pd.isna(parsed):
        return False
    return True


def _load_study_uid_to_zip_code(zipcode_map_csv_path: str | Path) -> dict[str, str | None]:
    zipcode_map_path = Path(zipcode_map_csv_path)
    if not zipcode_map_path.exists():
        raise FileNotFoundError(f"Zipcode map CSV not found: {zipcode_map_path}")

    zipcode_df = pd.read_csv(zipcode_map_path, dtype={"study_uid": str, "deid_zip_code": str})
    required_columns = {"study_uid", "deid_zip_code"}
    missing_columns = required_columns - set(zipcode_df.columns)
    if missing_columns:
        missing_columns_text = ", ".join(sorted(missing_columns))
        raise ValueError(
            "zipcode_map_csv_path is missing required columns: "
            f"{missing_columns_text}"
        )

    study_uid_to_zip_code: dict[str, str | None] = {}
    for _, row in zipcode_df.iterrows():
        study_uid = row.get("study_uid")
        if pd.isna(study_uid):
            continue
        study_uid_text = str(study_uid).strip()
        if not study_uid_text:
            continue

        zip_code = row.get("deid_zip_code")
        if pd.isna(zip_code):
            normalized_zip_code = None
        else:
            normalized_zip_code = str(zip_code).strip() or None

        if study_uid_text not in study_uid_to_zip_code or study_uid_to_zip_code[study_uid_text] is None:
            study_uid_to_zip_code[study_uid_text] = normalized_zip_code

    return study_uid_to_zip_code


def _load_combined_metadata_for_statistics(
    metadata_json_path: Path | str,
    best_series_json_path: Path | str,
    additional_metadata_json_paths: Path | str | list[Path | str] | None = None,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, dict[str, object | None]]:
    metadata = load_json_mapping(Path(metadata_json_path))
    best_series = load_json_mapping(Path(best_series_json_path))

    valid_case_ids = {
        case_id for case_id, series_list in best_series.items() if series_list
    }
    filtered = {
        case_id: entry
        for case_id, entry in metadata.items()
        if case_id in valid_case_ids
    }
    filtered, excluded_case_ids = _filter_metadata_by_exclusions(
        filtered,
        exclude_categories,
        exclude_mode,
    )

    additional_metadata: dict[str, dict[str, object | None]] = {}
    if additional_metadata_json_paths:
        if isinstance(additional_metadata_json_paths, (str, Path)):
            additional_paths = [additional_metadata_json_paths]
        else:
            additional_paths = list(additional_metadata_json_paths)
        for path in additional_paths:
            additional_metadata.update(load_json_mapping(Path(path)))

    combined: dict[str, dict[str, object | None]] = dict(filtered)
    for case_id, entry in additional_metadata.items():
        if case_id in excluded_case_ids:
            continue
        if case_id not in combined:
            combined[case_id] = entry
            continue
        if not isinstance(entry, dict):
            continue
        merged = dict(combined[case_id])
        for key, value in entry.items():
            if key not in merged or merged[key] is None:
                merged[key] = value
                continue
            try:
                if pd.isna(merged[key]):
                    merged[key] = value
            except ValueError:
                pass
        if merged.get("patient_age") is None and merged.get("parsed_patient_age") is not None:
            merged["patient_age"] = merged.get("parsed_patient_age")
        if merged.get("patient_age") is not None:
            merged["patient_age"] = _parse_patient_age(merged.get("patient_age"))
        if merged.get("patient_weight") is not None:
            merged["patient_weight"] = _parse_float_value(merged.get("patient_weight"))
        if merged.get("patient_height") is not None:
            merged["patient_height"] = _normalize_patient_height_meters(
                merged.get("patient_height")
            )
        merged["bmi"] = _compute_bmi(
            merged.get("patient_weight"),
            merged.get("patient_height"),
        )
        combined[case_id] = merged

    for case_id, entry in combined.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("patient_age") is None and entry.get("parsed_patient_age") is not None:
            entry["patient_age"] = entry.get("parsed_patient_age")
        if entry.get("patient_age") is not None:
            entry["patient_age"] = _parse_patient_age(entry.get("patient_age"))
        if entry.get("patient_weight") is not None:
            entry["patient_weight"] = _parse_float_value(entry.get("patient_weight"))
        if entry.get("patient_height") is not None:
            entry["patient_height"] = _normalize_patient_height_meters(
                entry.get("patient_height")
            )
        entry["bmi"] = _compute_bmi(
            entry.get("patient_weight"),
            entry.get("patient_height"),
        )

    if not combined:
        raise ValueError("No metadata entries available after applying filters.")

    return combined


def add_metadata_from_series(
    metadata_json_path: Path,
    best_series_json_path: Path,
    raw_dicom_path: str | Path | None = None,
    output_json_path: Path | None = None,
) -> dict[str, dict[str, object | None]]:
    """Enrich metadata with DICOM header information from series files.

    Reads existing metadata and best series mappings, then extracts
    manufacturer, series description, slice count, patient age,
    patient sex, patient weight, and patient height from the DICOM
    headers of each mapped series.

    Args:
        metadata_json_path: Path to existing metadata JSON file.
        best_series_json_path: Path to study-to-series mapping JSON.
        raw_dicom_path: Root directory for resolving relative series paths.
        output_json_path: Optional path to write enriched metadata.

    Returns:
        Dictionary of enriched metadata by case ID.
    """
    metadata = load_json_mapping(Path(metadata_json_path))
    best_series = load_json_mapping(Path(best_series_json_path))        

    updated: dict[str, dict[str, object | None]] = {}
    stats = {
        "cases_total": len(metadata),
        "cases_missing_series": 0,
        "cases_missing_dicom": 0,
        "cases_updated": 0,
    }
    dataset_root_cache: dict[str, Path | None] = {}

    for case_id, entry in metadata.items():
        if not isinstance(entry, dict):
            updated[str(case_id)] = entry
            continue

        series_list = best_series.get(case_id)
        if raw_dicom_path is not None:
            series_list = find_series_in_raw_dicom(
                series_list,
                raw_dicom_path=raw_dicom_path,
                case_id=str(case_id),
                dataset_root_cache=dataset_root_cache,
            )

        if not series_list:
            stats["cases_missing_series"] += 1
            updated[str(case_id)] = entry
            continue

        if isinstance(series_list, (list, tuple, set)):
            series_paths = list(series_list)
        else:
            series_paths = [series_list]

        manufacturer = None
        series_description = None
        slices = None
        patient_age = None
        patient_sex = None
        patient_weight = None
        patient_height = None
        for series_path in series_paths:
            if series_path is None:
                continue
            (
                manufacturer,
                series_description,
                slices,
                patient_age,
                patient_sex,
                patient_weight,
                patient_height,
            ) = _read_series_metadata(Path(series_path))
            if slices is not None:
                slices = int(slices)
                break

        if slices is None:
            stats["cases_missing_dicom"] += 1
            updated[str(case_id)] = entry
            continue

        if case_id in '1.2.826.0.1.3680043.8.498.19706732912260053651722595894964092175':
            pass

        patient_weight = _parse_float_value(patient_weight)
        patient_height = _normalize_patient_height_meters(patient_height)
        bmi = _compute_bmi(patient_weight, patient_height)

        refined = dict(entry)
        refined["manufacturer"] = manufacturer
        refined["series_description"] = series_description
        refined["slices"] = slices
        refined["patient_age"] = patient_age
        refined["parsed_patient_age"] = patient_age
        refined["patient_sex"] = patient_sex
        refined["patient_weight"] = patient_weight
        refined["patient_height"] = patient_height
        refined["bmi"] = bmi
        updated[str(case_id)] = refined
        stats["cases_updated"] += 1

    if output_json_path is not None:
        save_json_mapping(updated, output_json_path)

    print(
        "Add metadata summary: "
        f"total={stats['cases_total']}, "
        f"updated={stats['cases_updated']}, "
        f"missing_series={stats['cases_missing_series']}, "
        f"missing_dicom={stats['cases_missing_dicom']}"
    )
    return updated


def filter_mapping_by_stats(
    mapping_json_path: Path | str,
    metadata_json_path: Path | str,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
    zipcode_map_csv_path: Path | str | None = None,
    include_zip_codes: object | list[object] | set[object] | tuple[object, ...] | None = None,
    output_json_path: Path | str | None = None,
) -> dict[str, object]:
    """
    Filter a study-to-series mapping by metadata exclusion rules.

    Removes study UIDs whose metadata entries match the exclusion criteria and
    optionally keeps only study UIDs whose de-identified zip code appears in
    include_zip_codes. Writes a new mapping JSON. When output_json_path is omitted, a
    "{stem}_filtered.json" file is written next to mapping_json_path.
    Empty series entries are dropped and single-series lists are flattened.
    """
    mapping_json_path = Path(mapping_json_path)
    metadata_json_path = Path(metadata_json_path)
    output_path = (
        Path(output_json_path)
        if output_json_path is not None
        else mapping_json_path.with_name(f"{mapping_json_path.stem}_filtered.json")
    )

    mapping = load_json_mapping(mapping_json_path)
    metadata = load_json_mapping(metadata_json_path)

    normalized_exclusions: dict[str, list[object]] = {}
    allowed_zip_codes = _normalize_text_values(include_zip_codes)
    study_uid_to_zip_code: dict[str, str | None] = {}
    if exclude_categories:
        exclude_mode = exclude_mode.strip().lower()
        if exclude_mode not in {"and", "or"}:
            raise ValueError("exclude_mode must be 'and' or 'or'.")
        normalized_exclusions = _normalize_exclusions(exclude_categories)
    if allowed_zip_codes:
        if zipcode_map_csv_path is None:
            raise ValueError(
                "zipcode_map_csv_path is required when include_zip_codes is provided."
            )
        study_uid_to_zip_code = _load_study_uid_to_zip_code(zipcode_map_csv_path)

    filtered: dict[str, object] = {}
    stats = {
        "cases_total": len(mapping),
        "cases_excluded": 0,
        "cases_excluded_by_zip": 0,
        "cases_missing_metadata": 0,
        "cases_missing_zip_code": 0,
        "cases_empty_series": 0,
    }

    for case_id, series_list in mapping.items():
        if series_list is None:
            stats["cases_empty_series"] += 1
            continue
        if isinstance(series_list, (list, tuple, set)):
            series_items = [item for item in series_list if item is not None]
            if not series_items:
                stats["cases_empty_series"] += 1
                continue
            if len(series_items) == 1:
                series_list = series_items[0]
            else:
                series_list = list(series_items)

        if allowed_zip_codes:
            zip_code_value = study_uid_to_zip_code.get(case_id)
            zip_code = str(zip_code_value).strip() if zip_code_value is not None else ""
            if not zip_code:
                stats["cases_missing_zip_code"] += 1
                stats["cases_excluded_by_zip"] += 1
                continue
            if zip_code not in allowed_zip_codes:
                stats["cases_excluded_by_zip"] += 1
                continue

        entry = metadata.get(case_id)
        if exclude_categories:
            if not isinstance(entry, dict):
                stats["cases_missing_metadata"] += 1
            else:
                if _should_exclude_entry(entry, normalized_exclusions, exclude_mode):
                    stats["cases_excluded"] += 1
                    continue
        filtered[case_id] = series_list

    save_json_mapping(filtered, output_path)

    print(
        "Filter mapping summary: "
        f"total={stats['cases_total']}, "
        f"kept={len(filtered)}, "
        f"excluded={stats['cases_excluded']}, "
        f"excluded_by_zip={stats['cases_excluded_by_zip']}, "
        f"missing_metadata={stats['cases_missing_metadata']}, "
        f"missing_zip_code={stats['cases_missing_zip_code']}, "
        f"empty_series={stats['cases_empty_series']}"
    )

    return filtered


def print_bmi_coverage_by_state(
    metadata_json_path: Path | str,
    best_series_json_path: Path | str,
    additional_metadata_json_paths: Path | str | list[Path | str] | None = None,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, dict[str, int]]:
    """Print BMI availability per state using the filtered metadata/best-series set."""
    combined = _load_combined_metadata_for_statistics(
        metadata_json_path=metadata_json_path,
        best_series_json_path=best_series_json_path,
        additional_metadata_json_paths=additional_metadata_json_paths,
        exclude_categories=exclude_categories,
        exclude_mode=exclude_mode,
    )

    by_state: dict[str, dict[str, int]] = {}
    for entry in combined.values():
        state_value = entry.get("state")
        state_name = str(state_value).strip() if state_value is not None else "Unknown"
        if not state_name:
            state_name = "Unknown"

        if state_name not in by_state:
            by_state[state_name] = {"total": 0, "have_bmi": 0}

        by_state[state_name]["total"] += 1
        if _has_valid_numeric(entry.get("bmi")):
            by_state[state_name]["have_bmi"] += 1

    for state_name in sorted(by_state):
        totals = by_state[state_name]
        print(f"{state_name} : total -{totals['total']}; have bmi - {totals['have_bmi']}")

    return by_state


def print_bmi_coverage_by_zip(
    metadata_json_path: Path | str,
    best_series_json_path: Path | str,
    zipcode_map_csv_path: Path | str,
    additional_metadata_json_paths: Path | str | list[Path | str] | None = None,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, dict[str, int]]:
    """Print BMI availability per de-identified zipcode using the filtered metadata set."""
    combined = _load_combined_metadata_for_statistics(
        metadata_json_path=metadata_json_path,
        best_series_json_path=best_series_json_path,
        additional_metadata_json_paths=additional_metadata_json_paths,
        exclude_categories=exclude_categories,
        exclude_mode=exclude_mode,
    )
    study_uid_to_zip_code = _load_study_uid_to_zip_code(zipcode_map_csv_path)

    by_zip_code: dict[str, dict[str, int]] = {}
    for case_id, entry in combined.items():
        zip_code_value = study_uid_to_zip_code.get(case_id)
        zip_code = str(zip_code_value).strip() if zip_code_value is not None else "Unknown"
        if not zip_code:
            zip_code = "Unknown"

        if zip_code not in by_zip_code:
            by_zip_code[zip_code] = {"total": 0, "have_bmi": 0}

        by_zip_code[zip_code]["total"] += 1
        if _has_valid_numeric(entry.get("bmi")):
            by_zip_code[zip_code]["have_bmi"] += 1

    for zip_code in sorted(by_zip_code):
        totals = by_zip_code[zip_code]
        print(f"{zip_code} : total -{totals['total']}; have bmi - {totals['have_bmi']}")

    return by_zip_code


def plot_metadata_histograms(
    metadata_json_path: Path,
    best_series_json_path: Path,
    output_dir: Path | None = None,
    show: bool = False,
    age_bins: int = 20,
    additional_metadata_json_paths: Path | str | list[Path | str] | None = None,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, Path]:
    metadata_json_path = Path(metadata_json_path)
    best_series_json_path = Path(best_series_json_path)
    output_dir = Path(output_dir) if output_dir else metadata_json_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    combined = _load_combined_metadata_for_statistics(
        metadata_json_path=metadata_json_path,
        best_series_json_path=best_series_json_path,
        additional_metadata_json_paths=additional_metadata_json_paths,
        exclude_categories=exclude_categories,
        exclude_mode=exclude_mode,
    )

    df = pd.DataFrame.from_dict(combined, orient="index")
    if "manufacturer" in df.columns:
        df["manufacturer"] = df["manufacturer"].apply(_collapse_repeated_terms)
    columns = [
        "imputed_ethnicity",
        "imputed_race",
        "patient_age",
        "patient_weight",
        "patient_height",
        "bmi",
        "patient_sex",
        "state",
        "manufacturer",
    ]
    columns = [col for col in columns if col in df.columns]
    if not columns:
        raise ValueError("No requested columns found in metadata.")

    n_cols = 3
    n_rows = (len(columns) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, max(6, 4 * n_rows)))
    axes_flat = axes.flatten()
    total_cases = len(df)
    fig.suptitle(f"Metadata histograms (n={total_cases})")

    for ax, col in zip(axes_flat, columns):
        series = df[col]
        if col in {"patient_age", "patient_weight", "patient_height", "bmi"}:
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            counts, bins, _ = ax.hist(numeric, bins=age_bins)
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            ax.set_title(col)
            if len(counts):
                max_count = max(counts)
                for count, left, right in zip(counts, bins[:-1], bins[1:]):
                    if count == 0:
                        continue
                    center = (left + right) / 2
                    ax.text(
                        center,
                        count + 0.02 * max_count,
                        f"{int(count)}",
                        ha="center",
                        va="bottom",
                    )
        else:
            counts = series.fillna("Unknown").astype(str).value_counts()
            x_positions = range(len(counts))
            bars = ax.bar(x_positions, counts.values)
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            ax.set_title(col)
            ax.set_xticks(list(x_positions))
            ax.set_xticklabels(list(counts.index), rotation=45, ha="right")
            max_count = max(counts.values) if len(counts.values) else 0
            for bar in bars:
                height = bar.get_height()
                if height == 0:
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.02 * max_count,
                    f"{int(height)}",
                    ha="center",
                    va="bottom",
                )

    for ax in axes_flat[len(columns):]:
        ax.axis("off")

    output_path = output_dir / "metadata_histograms.png"
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    return {"combined": output_path}


if __name__ == "__main__":
    base_dir = Path(r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw\segmed")
    zipcode_map_csv_path = base_dir / "zip" / "manifest_w_deid_zips_naga_3_27_2026.csv"
    included_zip_codes = {"272", "923"}

    raw_metadatas_dir = base_dir
    aggregate_excel_metadata_into_json(raw_metadatas_dir)

    add_metadata_from_series(metadata_json_path=r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw\all_metadata_by_case.json",
        best_series_json_path=Path("debug") / "best_series_mapping.json",
        output_json_path=Path(r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw\all_metadata_by_case_updated.json"),
        raw_dicom_path=r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw")


    # add_metadata_from_series(metadata_json_path=r"C:\Users\noaml.Noam_Lerner\Documents\lungs_playground\medtronic_additional_metadata\additional_metadata_by_case_filtered.json",
    #     best_series_json_path=Path(r"C:\Users\noaml.Noam_Lerner\Documents\lungs_playground\dataset_v2\case_to_chosen_series.json"),
    #     output_json_path=Path(r"C:\Users\noaml.Noam_Lerner\Documents\lungs_playground\medtronic_additional_metadata\additional_metadata_by_case_filtered_updated.json"),
    #     raw_dicom_path=r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw")


    plot_metadata_histograms(
        metadata_json_path=base_dir / "all_metadata_by_case_updated.json",
        best_series_json_path=Path("debug") / "best_series_mapping.json",
        # additional_metadata_json_paths=[medtronic456_metadata_path],
        # exclude_categories={
        #     "imputed_ethnicity": None,
        #     "imputed_race": None,
        # },
        # exclude_mode="and",
    )

    # print_bmi_coverage_by_state(
    #     metadata_json_path=base_dir / "all_metadata_by_case_updated.json",
    #     best_series_json_path=Path("debug") / "best_series_mapping.json",
    # )

    # print_bmi_coverage_by_zip(
    #     metadata_json_path=base_dir / "all_metadata_by_case_updated.json",
    #     best_series_json_path=Path("debug") / "best_series_mapping.json",
    #     zipcode_map_csv_path=zipcode_map_csv_path,
    # )

    # filter_mapping_by_stats(
    #     mapping_json_path=Path("debug") / "best_series_mapping.json",
    #     metadata_json_path=base_dir / "all_metadata_by_case_updated.json",
    #     zipcode_map_csv_path=zipcode_map_csv_path,
    #     include_zip_codes=included_zip_codes,
    #     output_json_path=Path("debug") / "best_series_mapping_filtered_zip_272_923.json",
    # )
