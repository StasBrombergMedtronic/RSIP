"""Case-folder metadata statistics module.

This module computes metadata statistics directly from per-case files written by
`save_case_metadatas.py`:
    - case_metadata.json
    - dicom_metadata.txt

The plotting logic mirrors `dataset_statistics.plot_metadata_histograms`.
"""
from __future__ import annotations

from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import pandas as pd

from rsip.scripts.dataset_preparation.common import iter_case_folders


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


def _normalize_zip3(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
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


def _metadata_zip_code(entry: dict[str, object | None]) -> str | None:
    for field in (
        "first_3_digits_zip_code",
        "First_3_digits_ZipCode",
        "zip_code_3",
        "deid_zip_code",
    ):
        zip_code = _normalize_zip3(entry.get(field))
        if zip_code is not None:
            return zip_code
    return None


def _normalize_patient_height_meters(value: object) -> float | None:
    height = _parse_float_value(value)
    if height is None or height <= 0:
        return None
    # DICOM PatientSize is in meters; if values look like centimeters convert.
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


def _parse_dicom_metadata_txt(path: Path) -> dict[str, object | None]:
    parsed: dict[str, object | None] = {}
    if not path.exists():
        return parsed

    tag_name_map = {
        "manufacturer": "manufacturer",
        "seriesdescription": "series_description",
        "patientsex": "patient_sex",
        "patientage": "patient_age",
        "patientweight": "patient_weight",
        "patientsweight": "patient_weight",
        "patientsize": "patient_height",
        "patientssize": "patient_height",
        "patientheight": "patient_height",
    }
    line_pattern = re.compile(
        r"^\([0-9A-Fa-f]{4},\s*[0-9A-Fa-f]{4}\)\s+([^:]+):\s*(.*)$"
    )

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = line_pattern.match(line.strip())
            if not match:
                continue
            raw_name = match.group(1)
            raw_value = match.group(2).strip()
            normalized_name = re.sub(r"[^a-z0-9]+", "", raw_name.lower())
            key = tag_name_map.get(normalized_name)
            if key is None:
                continue
            value: object | None = raw_value if raw_value else None
            if key == "patient_age":
                value = _parse_patient_age(value)
            if key == "patient_weight":
                value = _parse_float_value(value)
            if key == "patient_height":
                value = _normalize_patient_height_meters(value)
            if key not in parsed or parsed[key] is None:
                parsed[key] = value

    return parsed


def _load_single_case_metadata(case_folder: Path) -> dict[str, object | None] | None:
    case_metadata_path = case_folder / "case_metadata.json"
    dicom_metadata_path = case_folder / "dicom_metadata.txt"
    if not case_metadata_path.exists() and not dicom_metadata_path.exists():
        return None

    entry: dict[str, object | None] = {
        "study_instance_uid": case_folder.name,
        "state": None,
        "first_3_digits_zip_code": None,
        "imputed_ethnicity": None,
        "imputed_race": None,
        "patient_age": None,
        "patient_weight": None,
        "patient_height": None,
        "bmi": None,
        "patient_sex": None,
        "manufacturer": None,
        "sequence_name": None,
        "series_description": None,
        "shape": None,
        "spacing": None,
    }

    if case_metadata_path.exists():
        with case_metadata_path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                entry[key] = value

    # Use DICOM text dump as fallback when JSON field is missing.
    from_dicom_txt = _parse_dicom_metadata_txt(dicom_metadata_path)
    for key, value in from_dicom_txt.items():
        if entry.get(key) is None:
            entry[key] = value

    if entry.get("patient_age") is not None:
        entry["patient_age"] = _parse_patient_age(entry.get("patient_age"))
    if entry.get("patient_weight") is not None:
        entry["patient_weight"] = _parse_float_value(entry.get("patient_weight"))
    if entry.get("patient_height") is not None:
        entry["patient_height"] = _normalize_patient_height_meters(entry.get("patient_height"))
    entry["bmi"] = _compute_bmi(entry.get("patient_weight"), entry.get("patient_height"))
    entry["first_3_digits_zip_code"] = _metadata_zip_code(entry)

    return entry


def load_case_metadata_from_folders(
    dataset_roots: list[str | Path],
) -> dict[str, dict[str, object | None]]:
    """Load metadata from case folders under the provided dataset roots."""
    if not dataset_roots:
        raise ValueError("dataset_roots cannot be empty.")

    dataset_root_paths = [Path(root) for root in dataset_roots]
    missing_roots = [root for root in dataset_root_paths if not root.exists()]
    if missing_roots:
        missing_text = ", ".join(str(root) for root in missing_roots)
        raise FileNotFoundError(f"Dataset root not found: {missing_text}")

    case_folders = iter_case_folders(dataset_root_paths)
    metadata: dict[str, dict[str, object | None]] = {}
    for case_folder in case_folders:
        case_entry = _load_single_case_metadata(case_folder)
        if case_entry is None:
            continue
        metadata[case_folder.name] = case_entry
    return metadata


def _load_case_metadata_by_dataset_root(
    dataset_roots: list[str | Path],
) -> dict[str, dict[str, dict[str, object | None]]]:
    """Load metadata separately for each dataset root."""
    if not dataset_roots:
        raise ValueError("dataset_roots cannot be empty.")

    metadata_by_root: dict[str, dict[str, dict[str, object | None]]] = {}
    for dataset_root in dataset_roots:
        root_path = Path(dataset_root)
        metadata_by_root[str(root_path)] = load_case_metadata_from_folders([root_path])

    return metadata_by_root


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


def get_case_ids_for_zip_codes(
    dataset_roots: list[str | Path],
    zipcode_map_csv_path: str | Path,
    zip_codes: object | list[object] | set[object] | tuple[object, ...] = ("272", "923"),
) -> list[str]:
    """Return case IDs whose de-identified zip code matches one of zip_codes.

    The returned case IDs are limited to folders present under dataset_roots.
    """
    if not dataset_roots:
        raise ValueError("dataset_roots cannot be empty.")

    dataset_root_paths = [Path(root) for root in dataset_roots]
    missing_roots = [root for root in dataset_root_paths if not root.exists()]
    if missing_roots:
        missing_text = ", ".join(str(root) for root in missing_roots)
        raise FileNotFoundError(f"Dataset root not found: {missing_text}")

    if isinstance(zip_codes, (list, set, tuple)):
        raw_zip_codes = zip_codes
    else:
        raw_zip_codes = [zip_codes]

    allowed_zip_codes = {
        str(zip_code).strip()
        for zip_code in raw_zip_codes
        if zip_code is not None and str(zip_code).strip()
    }
    if not allowed_zip_codes:
        raise ValueError("zip_codes must contain at least one non-empty value.")

    case_folders = iter_case_folders(dataset_root_paths)
    study_uid_to_zip_code = _load_study_uid_to_zip_code(zipcode_map_csv_path)

    matching_case_ids = [
        case_folder.name
        for case_folder in case_folders
        if (str(study_uid_to_zip_code.get(case_folder.name)).strip() if study_uid_to_zip_code.get(case_folder.name) is not None else "")
        in allowed_zip_codes
    ]
    return sorted(matching_case_ids)


def print_bmi_coverage_by_state(
    dataset_roots: list[str | Path],
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, dict[str, int]]:
    """Print BMI availability per state in the format requested by the user.

    Output line format:
        state_name : total -##; have bmi - ##
    """
    metadata = load_case_metadata_from_folders(dataset_roots)
    if not metadata:
        raise ValueError("No metadata entries found in the provided dataset roots.")

    if exclude_categories:
        exclude_mode = exclude_mode.strip().lower()
        if exclude_mode not in {"and", "or"}:
            raise ValueError("exclude_mode must be 'and' or 'or'.")
        normalized_exclusions = _normalize_exclusions(exclude_categories)
        metadata = {
            case_id: entry
            for case_id, entry in metadata.items()
            if not _should_exclude_entry(entry, normalized_exclusions, exclude_mode)
        }

    if not metadata:
        raise ValueError("No metadata entries available after applying filters.")

    by_state: dict[str, dict[str, int]] = {}
    for entry in metadata.values():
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
    dataset_roots: list[str | Path],
    zipcode_map_csv_path: str | Path,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> dict[str, dict[str, dict[str, int]]]:
    """Print BMI availability per de-identified zipcode.

    The zipcode is resolved by matching each case id / folder name against the
    ``study_uid`` column in the provided CSV.

    Output line format:
        zip_code : total -##; have bmi - ##

    Prints both the combined summary across all dataset roots and a separate
    breakdown for each dataset root.
    """
    metadata = load_case_metadata_from_folders(dataset_roots)
    if not metadata:
        raise ValueError("No metadata entries found in the provided dataset roots.")

    metadata_by_root = _load_case_metadata_by_dataset_root(dataset_roots)

    if exclude_categories:
        exclude_mode = exclude_mode.strip().lower()
        if exclude_mode not in {"and", "or"}:
            raise ValueError("exclude_mode must be 'and' or 'or'.")
        normalized_exclusions = _normalize_exclusions(exclude_categories)
        metadata = {
            case_id: entry
            for case_id, entry in metadata.items()
            if not _should_exclude_entry(entry, normalized_exclusions, exclude_mode)
        }
        metadata_by_root = {
            dataset_root: {
                case_id: entry
                for case_id, entry in root_metadata.items()
                if not _should_exclude_entry(entry, normalized_exclusions, exclude_mode)
            }
            for dataset_root, root_metadata in metadata_by_root.items()
        }

    if not metadata:
        raise ValueError("No metadata entries available after applying filters.")

    study_uid_to_zip_code = _load_study_uid_to_zip_code(zipcode_map_csv_path)
    by_zip_code: dict[str, dict[str, int]] = {}
    for case_id, entry in metadata.items():
        zip_code_value = study_uid_to_zip_code.get(case_id)
        zip_code = str(zip_code_value).strip() if zip_code_value is not None else "Unknown"
        if not zip_code:
            zip_code = "Unknown"

        if zip_code not in by_zip_code:
            by_zip_code[zip_code] = {"total": 0, "have_bmi": 0}

        by_zip_code[zip_code]["total"] += 1
        if _has_valid_numeric(entry.get("bmi")):
            by_zip_code[zip_code]["have_bmi"] += 1

    print("Combined across all dataset roots:")
    for zip_code in sorted(by_zip_code):
        totals = by_zip_code[zip_code]
        print(f"{zip_code} : total -{totals['total']}; have bmi - {totals['have_bmi']}")

    by_dataset_root: dict[str, dict[str, dict[str, int]]] = {}
    for dataset_root, root_metadata in metadata_by_root.items():
        if not root_metadata:
            continue

        root_by_zip_code: dict[str, dict[str, int]] = {}
        for case_id, entry in root_metadata.items():
            zip_code_value = study_uid_to_zip_code.get(case_id)
            zip_code = str(zip_code_value).strip() if zip_code_value is not None else "Unknown"
            if not zip_code:
                zip_code = "Unknown"

            if zip_code not in root_by_zip_code:
                root_by_zip_code[zip_code] = {"total": 0, "have_bmi": 0}

            root_by_zip_code[zip_code]["total"] += 1
            if _has_valid_numeric(entry.get("bmi")):
                root_by_zip_code[zip_code]["have_bmi"] += 1

        if not root_by_zip_code:
            continue
        by_dataset_root[dataset_root] = root_by_zip_code

        print(f"\nDataset root: {dataset_root}")
        for zip_code in sorted(root_by_zip_code):
            totals = root_by_zip_code[zip_code]
            print(f"{zip_code} : total -{totals['total']}; have bmi - {totals['have_bmi']}")

    return {
        "overall": by_zip_code,
        "by_dataset_root": by_dataset_root,
    }


def plot_metadata_histograms_from_case_folders(
    dataset_roots: list[str | Path],
    output_dir: str | Path | None = None,
    show: bool = False,
    age_bins: int = 20,
    exclude_categories: dict[str, object | list[object] | set[object]] | None = None,
    exclude_mode: str = "or",
) -> Path:
    """Generate metadata histograms from case-folder metadata files."""
    metadata = load_case_metadata_from_folders(dataset_roots)
    if not metadata:
        raise ValueError("No metadata entries found in the provided dataset roots.")

    if exclude_categories:
        exclude_mode = exclude_mode.strip().lower()
        if exclude_mode not in {"and", "or"}:
            raise ValueError("exclude_mode must be 'and' or 'or'.")
        normalized_exclusions = _normalize_exclusions(exclude_categories)
        metadata = {
            case_id: entry
            for case_id, entry in metadata.items()
            if not _should_exclude_entry(entry, normalized_exclusions, exclude_mode)
        }

    if not metadata:
        raise ValueError("No metadata entries available after applying filters.")

    df = pd.DataFrame.from_dict(metadata, orient="index")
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
        "first_3_digits_zip_code",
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

    output_root = Path(output_dir) if output_dir else Path(dataset_roots[0])
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "metadata_histograms_from_case_folders.png"

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    print(f"Saved metadata histograms to: {output_path}")
    return output_path


if __name__ == "__main__":
    dataset_roots = [
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic1-04AUG2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic2-08AUG2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic3-18AUG2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic4-21AUG2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic5-26AUG2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic6-12SEP2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic7",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\medtronic8-Replacement-20jan2026",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic8 With Peregrine-03JAN2026",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\Medtronic9-30DEC2025",
            r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii\segmed"
    ]
    zipcode_map_csv_path = (
        r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\metadatas_gradient"
        r"\manifest_w_deid_zips_naga_3_27_2026.csv"
    )

    # exclude_categories={
    #     "imputed_ethnicity": None,
    #     "imputed_race": None,
    # }
    # exclude_mode="and"

    plot_metadata_histograms_from_case_folders(
        dataset_roots=dataset_roots,
    )
    # print("\nBMI coverage by state:")
    # print_bmi_coverage_by_state(
    #     dataset_roots=dataset_roots,
    # )
    # print("\nBMI coverage by de-identified zip code:")
    # print_bmi_coverage_by_zip(
    #     dataset_roots=dataset_roots,
    #     zipcode_map_csv_path=zipcode_map_csv_path,
    # )

    # case_ids = get_case_ids_for_zip_codes(
    #     dataset_roots=dataset_roots,
    #     zipcode_map_csv_path=zipcode_map_csv_path,
    # )
    # print(f"\nCases with de-identified zip code 272 or 923 (n={len(case_ids)}):")
    # for case_id in case_ids:
    #     print(case_id)
