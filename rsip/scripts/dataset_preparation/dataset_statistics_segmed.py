"""Segmed dataset statistics preparation.

This module mirrors ``dataset_statistics.py`` for the Segmed metadata layout:

1. Build an initial metadata JSON from the Segmed demographic CSV.
2. Enrich it with DICOM tags from the selected series in ``best_series_mapping``.
3. Plot Segmed metadata histograms with zipcode instead of state.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import re

import matplotlib.pyplot as plt
import pandas as pd
import pydicom
from pydicom.tag import Tag

from rsip.scripts.dataset_preparation.common import (
    is_dicom_file,
    load_json_mapping,
    resolve_series_folder,
    sanitize_dicom_text,
    save_json_mapping,
)
from rsip.scripts.dataset_preparation.dataset_statistics import (
    _collapse_repeated_terms,
    _compute_bmi,
    _has_valid_numeric,
    _load_combined_metadata_for_statistics,
    _normalize_exclusions,
    _normalize_text_values,
    _normalize_patient_height_meters,
    _parse_float_value,
    _parse_patient_age,
    _should_exclude_entry,
    find_series_in_raw_dicom,
    print_bmi_coverage_by_state,
)


ETHNIC_GROUP_TAG = Tag(0x0010, 0x2160)
SEGMED_ZIP_FIELD = "first_3_digits_zip_code"
LEGACY_ZIP_FIELDS = ("First_3_digits_ZipCode", "zip_code_3", "deid_zip_code")

SEGMED_METADATA_COLUMNS = (
    "study_id",
    "age",
    "gender",
    "race",
    "ethnicity",
    "manufacturer",
    "state",
    "weight",
    "height",
)

SEGMED_COLUMN_ALIASES = {
    "study_id": ("study_id", "study id"),
    "age": ("age", "patient_age", "parsed_patient_age", "patient age"),
    "gender": ("gender", "sex", "patient_sex", "patient sex"),
    "race": ("race", "imputed_race", "imputed race"),
    "ethnicity": ("ethnicity", "imputed_ethnicity", "imputed ethnicity"),
    "manufacturer": ("manufacturer",),
    "state": ("state",),
    "weight": ("weight", "patient_weight", "patient weight"),
    "height": ("height", "patient_height", "patient height", "patient_size"),
}

SEGMED_OPTIONAL_COLUMN_ALIASES = {
    SEGMED_ZIP_FIELD: (
        "First_3_digits_ZipCode",
        "first_3_digits_zipcode",
        "first_3_digits_zip_code",
        "first 3 digits zipcode",
        "first 3 digits zip code",
    ),
}


def _normalize_column_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _normalize_metadata_value(value: object) -> object | None:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    return value


def _first_non_empty(values: list[object]) -> object | None:
    for value in values:
        normalized = _normalize_metadata_value(value)
        if normalized is not None:
            return normalized
    return None


def _first_present(*values: object) -> object | None:
    for value in values:
        normalized = _normalize_metadata_value(value)
        if normalized is not None:
            return normalized
    return None


def _normalize_patient_sex(value: object) -> str | None:
    value = _normalize_metadata_value(value)
    if value is None:
        return None
    text = str(value).strip()
    normalized = text.lower()
    if normalized in {"m", "male"}:
        return "M"
    if normalized in {"f", "female"}:
        return "F"
    if normalized in {"o", "other"}:
        return "O"
    return text


def _normalize_zip3(value: object) -> str | None:
    value = _normalize_metadata_value(value)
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


def _get_zip3_from_entry(entry: dict[str, object | None]) -> str | None:
    for field in (SEGMED_ZIP_FIELD, *LEGACY_ZIP_FIELDS):
        zip_code = _normalize_zip3(entry.get(field))
        if zip_code is not None:
            return zip_code
    return None


def _normalize_entry_conventions(
    entry: dict[str, object | None],
) -> dict[str, object | None]:
    normalized = dict(entry)
    for field in ("dataset_id", "patient_id", "source_location", "site"):
        normalized.pop(field, None)
    zip_code = _get_zip3_from_entry(normalized)
    for field in LEGACY_ZIP_FIELDS:
        normalized.pop(field, None)
    if zip_code is None:
        normalized.pop(SEGMED_ZIP_FIELD, None)
    else:
        normalized[SEGMED_ZIP_FIELD] = zip_code
    if normalized.get("imputed_ethnicity") is None:
        normalized["imputed_ethnicity"] = normalized.get("ethnic_group")
    normalized.pop("ethnic_group", None)
    if (
        normalized.get("patient_age") is None
        and normalized.get("parsed_patient_age") is not None
    ):
        normalized["patient_age"] = normalized.get("parsed_patient_age")
    if normalized.get("patient_age") is not None:
        normalized["patient_age"] = _parse_patient_age(normalized.get("patient_age"))
        normalized["parsed_patient_age"] = normalized["patient_age"]
    if normalized.get("patient_sex") is not None:
        normalized["patient_sex"] = _normalize_patient_sex(normalized.get("patient_sex"))
    if normalized.get("patient_weight") is not None:
        normalized["patient_weight"] = _parse_float_value(normalized.get("patient_weight"))
    if normalized.get("patient_height") is not None:
        normalized["patient_height"] = _normalize_patient_height_meters(
            normalized.get("patient_height")
        )
    normalized["bmi"] = _compute_bmi(
        normalized.get("patient_weight"),
        normalized.get("patient_height"),
    )
    normalized.setdefault("imputed_ethnicity", None)
    normalized.setdefault("imputed_race", None)
    return normalized


def _read_metadata_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        decode_errors: list[str] = []
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                return pd.read_csv(path, dtype=str, encoding=encoding)
            except UnicodeDecodeError as exc:
                decode_errors.append(f"{encoding}: {exc}")
        errors_text = "; ".join(decode_errors)
        raise UnicodeDecodeError(
            "csv",
            b"",
            0,
            1,
            f"failed to decode {path} with supported encodings: {errors_text}",
        )
    raise ValueError(f"Unsupported Segmed metadata file type, expected .csv: {path}")


def _read_zip_metadata_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(path, dtype=str)
    if suffix == ".csv":
        decode_errors: list[str] = []
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                return pd.read_csv(path, dtype=str, encoding=encoding)
            except UnicodeDecodeError as exc:
                decode_errors.append(f"{encoding}: {exc}")
        errors_text = "; ".join(decode_errors)
        raise UnicodeDecodeError(
            "csv",
            b"",
            0,
            1,
            f"failed to decode {path} with supported encodings: {errors_text}",
        )
    raise ValueError(
        f"Unsupported Segmed zip metadata file type, expected .csv/.xls/.xlsx: {path}"
    )


def _actual_column_for_aliases(
    df: pd.DataFrame,
    aliases: tuple[str, ...],
) -> str | None:
    normalized_to_actual = {
        _normalize_column_name(column): str(column).strip() for column in df.columns
    }
    for alias in aliases:
        normalized_alias = _normalize_column_name(alias)
        if normalized_alias in normalized_to_actual:
            return normalized_to_actual[normalized_alias]
    return None


def _resolve_segmed_columns(df: pd.DataFrame, path: Path) -> dict[str, str]:
    normalized_to_actual = {
        _normalize_column_name(column): str(column).strip() for column in df.columns
    }
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for canonical, aliases in SEGMED_COLUMN_ALIASES.items():
        actual = None
        for alias in aliases:
            normalized_alias = _normalize_column_name(alias)
            if normalized_alias in normalized_to_actual:
                actual = normalized_to_actual[normalized_alias]
                break
        if actual is None:
            missing.append(canonical)
        else:
            resolved[canonical] = actual

    if missing:
        raise ValueError(f"{path} is missing Segmed metadata columns: {missing}")

    return resolved


def _resolve_optional_segmed_columns(df: pd.DataFrame) -> dict[str, str]:
    normalized_to_actual = {
        _normalize_column_name(column): str(column).strip() for column in df.columns
    }
    resolved: dict[str, str] = {}
    for canonical, aliases in SEGMED_OPTIONAL_COLUMN_ALIASES.items():
        for alias in aliases:
            normalized_alias = _normalize_column_name(alias)
            if normalized_alias in normalized_to_actual:
                resolved[canonical] = normalized_to_actual[normalized_alias]
                break
    return resolved


def _candidate_segmed_metadata_files(metadata_path: str | Path) -> list[Path]:
    path = Path(metadata_path)
    if path.is_file():
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"Segmed metadata path not found: {path}")

    return sorted(path.glob("*.csv"))


def _candidate_zip_metadata_files(zip_metadata_path: str | Path) -> list[Path]:
    path = Path(zip_metadata_path)
    if path.is_file():
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"Segmed zip metadata path not found: {path}")

    candidates: list[Path] = []
    for suffix in ("*.csv", "*.xlsx", "*.xls"):
        candidates.extend(path.glob(suffix))
    return sorted(candidates)


def _load_segmed_zip_codes(
    zip_metadata_path: str | Path,
) -> dict[str, str]:
    zip_files = _candidate_zip_metadata_files(zip_metadata_path)
    if not zip_files:
        raise FileNotFoundError(
            f"No .csv/.xls/.xlsx zip metadata files found in {zip_metadata_path}"
        )

    study_to_zip: dict[str, str] = {}
    skipped_files: list[tuple[Path, str]] = []
    for path in zip_files:
        df = _read_zip_metadata_table(path)
        df.columns = [str(column).strip() for column in df.columns]
        study_column = _actual_column_for_aliases(df, SEGMED_COLUMN_ALIASES["study_id"])
        zip_column = _actual_column_for_aliases(
            df,
            SEGMED_OPTIONAL_COLUMN_ALIASES[SEGMED_ZIP_FIELD],
        )
        if study_column is None or zip_column is None:
            skipped_files.append((path, "missing study_id or zip column"))
            continue

        for _, row in df.iterrows():
            study_id = _normalize_metadata_value(row.get(study_column))
            if study_id is None:
                continue
            study_id_text = str(study_id).strip()
            if not study_id_text:
                continue

            zip_code = _normalize_zip3(row.get(zip_column))
            if zip_code is None:
                continue
            if study_id_text not in study_to_zip:
                study_to_zip[study_id_text] = zip_code

    if not study_to_zip:
        skipped_text = "; ".join(
            f"{path.name}: {reason}" for path, reason in skipped_files
        )
        detail = f" Skipped files: {skipped_text}" if skipped_text else ""
        raise ValueError(f"No Segmed zip metadata could be loaded.{detail}")

    return study_to_zip


def _load_segmed_metadata_from_tables(
    file_paths: list[Path],
) -> dict[str, dict[str, Any | None]]:
    frames: list[pd.DataFrame] = []
    skipped_files: list[tuple[Path, str]] = []

    for path in file_paths:
        df = _read_metadata_table(path)
        df.columns = [str(column).strip() for column in df.columns]
        try:
            column_map = _resolve_segmed_columns(df, path)
        except ValueError as exc:
            skipped_files.append((path, str(exc)))
            continue
        optional_column_map = _resolve_optional_segmed_columns(df)

        normalized = pd.DataFrame()
        for canonical in SEGMED_METADATA_COLUMNS:
            normalized[canonical] = df[column_map[canonical]].map(
                _normalize_metadata_value
            )
        for canonical, source_column in optional_column_map.items():
            normalized[canonical] = df[source_column].map(_normalize_metadata_value)
        frames.append(normalized)

    if not frames:
        skipped_text = "; ".join(
            f"{path.name}: {reason}" for path, reason in skipped_files
        )
        detail = f" Skipped files: {skipped_text}" if skipped_text else ""
        raise FileNotFoundError(
            "No Segmed metadata CSV files with the required columns were found."
            f"{detail}"
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["study_id"].notna()]

    metadata: dict[str, dict[str, Any | None]] = {}
    for study_id, group in combined.groupby("study_id", sort=False):
        study_id_text = str(study_id).strip()
        if not study_id_text:
            continue

        patient_age = _parse_patient_age(_first_non_empty(group["age"].tolist()))
        patient_weight = _parse_float_value(_first_non_empty(group["weight"].tolist()))
        patient_height = _normalize_patient_height_meters(
            _first_non_empty(group["height"].tolist())
        )
        entry: dict[str, Any | None] = {
            "study_instance_uid": study_id_text,
            "state": _normalize_metadata_value(
                _first_non_empty(group["state"].tolist())
            ),
            "imputed_ethnicity": _normalize_metadata_value(
                _first_non_empty(group["ethnicity"].tolist())
            ),
            "imputed_race": _normalize_metadata_value(
                _first_non_empty(group["race"].tolist())
            ),
            "patient_age": patient_age,
            "parsed_patient_age": patient_age,
            "patient_sex": _normalize_patient_sex(
                _first_non_empty(group["gender"].tolist())
            ),
            "patient_weight": patient_weight,
            "patient_height": patient_height,
            "bmi": _compute_bmi(patient_weight, patient_height),
            "manufacturer": _normalize_metadata_value(
                _first_non_empty(group["manufacturer"].tolist())
            ),
        }
        if SEGMED_ZIP_FIELD in group.columns:
            zip_code = _normalize_zip3(
                _first_non_empty(group[SEGMED_ZIP_FIELD].tolist())
            )
            if zip_code is not None:
                entry[SEGMED_ZIP_FIELD] = zip_code
        metadata[study_id_text] = entry

    return metadata


def aggregate_segmed_csv_metadata_into_json(
    metadata_path: str | Path,
    output_path: str | Path | None = None,
    zip_metadata_path: str | Path | None = None,
) -> dict[str, dict[str, Any | None]]:
    """Aggregate Segmed CSV metadata into case-keyed JSON.

    Required source columns are study_id, age, gender, race, ethnicity,
    manufacturer, state, weight, and height. They are mapped to the original
    dataset-statistics field names used by downstream scripts. When
    zip_metadata_path is provided, it is read as a separate study_id-to-zip file
    and merged into first_3_digits_zip_code.
    """
    metadata_files = _candidate_segmed_metadata_files(metadata_path)
    metadata = _load_segmed_metadata_from_tables(metadata_files)
    if zip_metadata_path is not None:
        study_to_zip = _load_segmed_zip_codes(zip_metadata_path)
        matched_zip_codes = 0
        for study_id, entry in metadata.items():
            zip_code = study_to_zip.get(study_id)
            if zip_code is None:
                continue
            entry[SEGMED_ZIP_FIELD] = zip_code
            matched_zip_codes += 1
        print(
            "Merged Segmed zip metadata: "
            f"matched={matched_zip_codes}, "
            f"zip_entries={len(study_to_zip)}"
        )

    if output_path is None:
        metadata_path = Path(metadata_path)
        output_root = metadata_path.parent if metadata_path.is_file() else metadata_path
        output_path = output_root / "all_metadata_by_case.json"
    save_json_mapping(metadata, output_path)
    print(f"Wrote {output_path} with {len(metadata)} cases.")
    return metadata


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
    str | None,
]:
    series_folder = resolve_series_folder(series_path)
    if series_folder is None or not series_folder.exists():
        return None, None, None, None, None, None, None, None

    dicom_files = [
        p for p in series_folder.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return None, None, None, None, None, None, None, None

    slices = len(dicom_files)
    manufacturer = None
    series_description = None
    patient_age = None
    patient_sex = None
    patient_weight = None
    patient_height = None
    ethnic_group = None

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
                    "EthnicGroup",
                    ETHNIC_GROUP_TAG,
                ),
            )
        except Exception:
            continue

        if manufacturer is None:
            manufacturer = sanitize_dicom_text(getattr(ds, "Manufacturer", None))
        if series_description is None:
            series_description = sanitize_dicom_text(
                getattr(ds, "SeriesDescription", None)
            )
        if patient_age is None:
            patient_age = _parse_patient_age(getattr(ds, "PatientAge", None))
        if patient_sex is None:
            patient_sex = sanitize_dicom_text(getattr(ds, "PatientSex", None))
        if patient_weight is None:
            patient_weight = _parse_float_value(getattr(ds, "PatientWeight", None))
        if patient_height is None:
            patient_height = _parse_float_value(getattr(ds, "PatientSize", None))
        if ethnic_group is None:
            ethnic_value = getattr(ds, "EthnicGroup", None)
            if ethnic_value is None:
                element = ds.get(ETHNIC_GROUP_TAG)
                ethnic_value = element.value if element is not None else None
            ethnic_group = sanitize_dicom_text(ethnic_value)

        if (
            manufacturer is not None
            and series_description is not None
            and patient_age is not None
            and patient_sex is not None
            and patient_weight is not None
            and patient_height is not None
            and ethnic_group is not None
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
        ethnic_group,
    )


def add_metadata_from_series(
    metadata_json_path: str | Path,
    best_series_json_path: str | Path,
    raw_dicom_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
) -> dict[str, dict[str, object | None]]:
    """Enrich Segmed metadata with DICOM tags from chosen series."""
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
        entry = _normalize_entry_conventions(entry)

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
        ethnic_group = None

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
                ethnic_group,
            ) = _read_series_metadata(Path(series_path))
            if slices is not None:
                slices = int(slices)
                break

        if slices is None:
            stats["cases_missing_dicom"] += 1
            updated[str(case_id)] = entry
            continue

        manufacturer = _first_present(entry.get("manufacturer"), manufacturer)
        patient_age = _parse_patient_age(
            _first_present(
                entry.get("patient_age"),
                entry.get("parsed_patient_age"),
                patient_age,
            )
        )
        patient_sex = _normalize_patient_sex(
            _first_present(entry.get("patient_sex"), patient_sex)
        )
        patient_weight = _parse_float_value(
            _first_present(entry.get("patient_weight"), patient_weight)
        )
        patient_height = _normalize_patient_height_meters(
            _first_present(entry.get("patient_height"), patient_height)
        )
        imputed_ethnicity = _first_present(entry.get("imputed_ethnicity"), ethnic_group)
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
        refined["imputed_ethnicity"] = imputed_ethnicity
        refined.setdefault("imputed_race", None)
        updated[str(case_id)] = refined
        stats["cases_updated"] += 1

    if output_json_path is not None:
        save_json_mapping(updated, output_json_path)

    print(
        "Add Segmed metadata summary: "
        f"total={stats['cases_total']}, "
        f"updated={stats['cases_updated']}, "
        f"missing_series={stats['cases_missing_series']}, "
        f"missing_dicom={stats['cases_missing_dicom']}"
    )
    return updated


def filter_mapping_by_stats(
    mapping_json_path: str | Path,
    metadata_json_path: str | Path,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
    include_zip_codes: object | list[object] | set[object] | tuple[object, ...] | None = None,
    output_json_path: str | Path | None = None,
) -> dict[str, object]:
    """Filter a Segmed study-to-series mapping by metadata and zip rules."""
    mapping_json_path = Path(mapping_json_path)
    output_path = (
        Path(output_json_path)
        if output_json_path is not None
        else mapping_json_path.with_name(f"{mapping_json_path.stem}_filtered.json")
    )

    mapping = load_json_mapping(mapping_json_path)
    metadata = load_json_mapping(metadata_json_path)

    normalized_exclusions: dict[str, list[object]] = {}
    if exclude_categories:
        exclude_mode = exclude_mode.strip().lower()
        if exclude_mode not in {"and", "or"}:
            raise ValueError("exclude_mode must be 'and' or 'or'.")
        normalized_exclusions = _normalize_exclusions(exclude_categories)

    allowed_zip_codes = {
        normalized_zip
        for zip_code in _normalize_text_values(include_zip_codes)
        if (normalized_zip := _normalize_zip3(zip_code)) is not None
    }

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
            series_list = series_items[0] if len(series_items) == 1 else series_items

        entry = metadata.get(case_id)
        if not isinstance(entry, dict):
            stats["cases_missing_metadata"] += 1
            if exclude_categories or allowed_zip_codes:
                continue
        else:
            if allowed_zip_codes:
                zip_code_text = _get_zip3_from_entry(entry) or ""
                if not zip_code_text:
                    stats["cases_missing_zip_code"] += 1
                    stats["cases_excluded_by_zip"] += 1
                    continue
                if zip_code_text not in allowed_zip_codes:
                    stats["cases_excluded_by_zip"] += 1
                    continue

            if exclude_categories and _should_exclude_entry(
                entry,
                normalized_exclusions,
                exclude_mode,
            ):
                stats["cases_excluded"] += 1
                continue

        filtered[case_id] = series_list

    save_json_mapping(filtered, output_path)

    print(
        "Filter Segmed mapping summary: "
        f"total={stats['cases_total']}, "
        f"kept={len(filtered)}, "
        f"excluded={stats['cases_excluded']}, "
        f"excluded_by_zip={stats['cases_excluded_by_zip']}, "
        f"missing_metadata={stats['cases_missing_metadata']}, "
        f"missing_zip_code={stats['cases_missing_zip_code']}, "
        f"empty_series={stats['cases_empty_series']}"
    )

    return filtered


def print_bmi_coverage_by_zip(
    metadata_json_path: str | Path,
    best_series_json_path: str | Path,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, dict[str, int]]:
    """Print BMI availability per Segmed 3-digit zip code."""
    combined = _load_combined_metadata_for_statistics(
        metadata_json_path=metadata_json_path,
        best_series_json_path=best_series_json_path,
        exclude_categories=exclude_categories,
        exclude_mode=exclude_mode,
    )

    by_zip_code: dict[str, dict[str, int]] = {}
    for entry in combined.values():
        zip_code = _get_zip3_from_entry(entry) or "Unknown"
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
    metadata_json_path: str | Path,
    best_series_json_path: str | Path,
    output_dir: str | Path | None = None,
    show: bool = False,
    age_bins: int = 20,
    additional_metadata_json_paths: str | Path | list[str | Path] | None = None,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, Path]:
    """Plot Segmed metadata histograms, using zip code instead of state."""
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

    for entry in combined.values():
        if not isinstance(entry, dict):
            continue
        zip_code = _get_zip3_from_entry(entry)
        if zip_code is not None:
            entry[SEGMED_ZIP_FIELD] = zip_code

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
        SEGMED_ZIP_FIELD,
        "manufacturer",
    ]
    columns = [col for col in columns if col in df.columns]
    if not columns:
        raise ValueError("No requested columns found in metadata.")

    n_cols = 3
    n_rows = (len(columns) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, max(6, 4 * n_rows)))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
    total_cases = len(df)
    fig.suptitle(f"Segmed metadata histograms (n={total_cases})")

    numeric_columns = {"patient_age", "patient_weight", "patient_height", "bmi"}
    for ax, col in zip(axes_flat, columns):
        series = df[col]
        if col in numeric_columns:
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


# Compatibility aliases for older imports/calls in this Segmed module.
aggregate_segmed_excel_metadata_into_json = aggregate_segmed_csv_metadata_into_json
aggregate_excel_metadata_into_json = aggregate_segmed_csv_metadata_into_json


if __name__ == "__main__":
    base_dir = Path(r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw\segmed")
    metadata_csv_path = base_dir / "CO2-2996 RSIP CT Lung_4325.csv"
    zip_metadata_path = base_dir / "CO2-2996_Lung_CTs_Sites_Zip.xlsx"
    all_metadata_path = base_dir / "all_metadata_by_case.json"
    enriched_metadata_path = base_dir / "all_metadata_by_case_updated.json"
    best_series_mapping_path = Path("debug") / "best_series_mapping.json"

    aggregate_segmed_csv_metadata_into_json(
        metadata_csv_path,
        output_path=all_metadata_path,
        zip_metadata_path=zip_metadata_path,
    )

    # add_metadata_from_series(
    #     metadata_json_path=all_metadata_path,
    #     best_series_json_path=best_series_mapping_path,
    #     raw_dicom_path=base_dir,
    #     output_json_path=enriched_metadata_path,
    # )

    plot_metadata_histograms(
        metadata_json_path=all_metadata_path,
        best_series_json_path=best_series_mapping_path,
    )
