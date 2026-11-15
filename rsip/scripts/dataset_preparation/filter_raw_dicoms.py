"""DICOM Series Filtering and Selection Module.

This module provides a comprehensive pipeline for filtering and selecting
the most appropriate DICOM CT series from large medical imaging datasets.

Key capabilities:
- Validate DICOM series geometry (axial orientation, slice spacing, contiguity)
- Filter out non-axial scans (sagittal, coronal, oblique)
- Exclude contrast-enhanced series
- Score and rank series by multiple criteria (voxel count, kernel, spacing)
- Map studies to valid series with parallel processing
- Extract tar archives containing DICOM data
- Optionally filter selected series by minimum acquisition tier

Series Selection Criteria (applied in order):
    - voxels: Prefer series with maximum voxel count
    - lung_kernel: Prefer series with a LUNG convolution kernel
    - kernel: Prefer higher convolution kernel values (sharper reconstruction)
    - lung_description: Prefer series with 'lung' in description
    - spacing: Prefer series with smaller spacing (higher resolution)
    - image_type: Prefer ORIGINAL/PRIMARY over DERIVED/SECONDARY
    - identical_hu: Deduplicate HU-identical series

Example:
    >>> from filter_raw_dicoms import map_studies_to_valid_series, select_best_series_by_criteria
    >>> mapping = map_studies_to_valid_series(
    ...     dataset_root="/path/to/dicoms",
    ...     min_slices=150,
    ...     max_spacing=2.0,
    ... )
    >>> best = select_best_series_by_criteria(mapping)

Note:
    This module supports either directory structure:
    dataset_root/*/dicomweb/studies/<study_uid>/series/<series_uid>/instances/
    dataset_root/*/<study_uid>/<series_uid>/
"""
import stat
import re
import sys
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom

from rsip.scripts.dataset_preparation.common import (
    get_max_workers,
    is_dicom_file,
    load_json_mapping,
    resolve_series_folder,
    save_json_mapping,
)
from rsip.scripts.dataset_preparation.raw_dicom_tiers import (
    TIER_RANKS,
    evaluate_mapping_tiers,
    filter_mapping_by_minimal_tier,
    normalize_minimal_tier,
    write_series_tier_csv,
)
from rsip.scripts.dataset_preparation.dataset_zip_filter import (
    DEFAULT_TEST_SET_ZIPS_PATH,
    DEFAULT_TRAIN_SET_ZIPS_PATH,
    DatasetZipFilter,
)

TAR_EXTENSIONS = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz")

NON_AXIAL_TERMS = (
    "sagittal",
    "sagital",
    "sag",
    "coronal",
    "cor",
    "coro",
    "oblique",
    "obli",
    "obl",
)

CONTRAST_TAGS = (
    "ContrastBolusAgent",
    "ContrastBolusRoute",
)

REQUIRED_IN_PLANE_SIZE = 512

SERIES_HEADER_TAGS = (
    "SeriesDescription",
    "PatientID",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "PixelSpacing",
    "Rows",
    "Columns",
    *CONTRAST_TAGS,
)

PATIENT_ID_METADATA_FILENAME = "dicom_metadata.txt"
PATIENT_ID_LINE = re.compile(
    r"^\(0010,\s*0020\)\s+Patient ID:\s*(.+)$",
    re.IGNORECASE,
)

SLICE_HEADER_TAGS = (
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "PixelSpacing",
    "Rows",
    "Columns",
)


def _series_is_non_axial(series_description, non_axial_terms):
    """
    Determine whether a series description indicates a non-axial scan.

    Returns True when any configured keyword appears in the lowercased description.
    """
    if not series_description:
        return False
    description = str(series_description).lower()
    return any(term in description for term in non_axial_terms)


def _value_is_non_empty_non_zero(value):
    """
    Determine whether a value is present (non-empty string or non-zero numeric).
    """
    if value is None:
        return False
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    if isinstance(value, str):
        text = value.strip()
        return text != "" and text != "0"
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return float(value) != 0.0
        except (TypeError, ValueError):
            return False
    try:
        iterator = iter(value)
    except TypeError:
        return False
    return any(_value_is_non_empty_non_zero(item) for item in iterator)


def _normalize_patient_id(value) -> str | None:
    """Normalize a Patient ID for exact case-insensitive matching."""
    if value is None:
        return None
    normalized = str(value).strip().casefold()
    return normalized or None


def collect_existing_patient_ids(
    roots: str | Path | list[str | Path] | tuple[str | Path, ...],
) -> set[str]:
    """Collect normalized Patient IDs from ``<root>/<batch>/<case>`` metadata."""
    root_paths = (Path(roots),) if isinstance(roots, (str, Path)) else tuple(
        Path(root) for root in roots
    )
    patient_ids: set[str] = set()
    for root in root_paths:
        if not root.is_dir():
            raise FileNotFoundError(f"Patient ID root not found: {root}")
        for metadata_path in root.glob(f"*/*/{PATIENT_ID_METADATA_FILENAME}"):
            try:
                with metadata_path.open(encoding="utf-8", errors="ignore") as handle:
                    for line in handle:
                        match = PATIENT_ID_LINE.match(line.strip())
                        if match:
                            patient_id = _normalize_patient_id(match.group(1))
                            if patient_id is not None:
                                patient_ids.add(patient_id)
                            break
            except OSError:
                continue
    return patient_ids


def _series_has_contrast_info(dataset, contrast_tags=CONTRAST_TAGS):
    """
    Check for contrast-related tags that are set to non-empty values.
    """
    for tag in contrast_tags:
        value = getattr(dataset, tag, None)
        if _value_is_non_empty_non_zero(value):
            return True
    return False


def save_mapping_json(
    mapping: dict[str, list[str | Path]],
    output_path: str | Path,
) -> None:
    """Serialize the study-to-series mapping to JSON.

    Ensures the parent directory exists and converts Path objects to strings.

    Args:
        mapping: Dictionary mapping study UIDs to lists of series paths.
        output_path: Target path for the JSON output file.
    """
    save_json_mapping(mapping, output_path)


def _failure_report_path(
    output_json_path: str | Path | None,
    failure_report_json_path: str | Path | None,
) -> Path | None:
    if failure_report_json_path is not None:
        return Path(failure_report_json_path)
    if output_json_path is None:
        return None
    output_path = Path(output_json_path)
    suffix = output_path.suffix or ".json"
    return output_path.with_name(f"{output_path.stem}_failure_report{suffix}")


def load_mapping_json(mapping_path: str | Path) -> dict[str, list[str]]:
    """Load a study-to-series mapping from JSON.

    Args:
        mapping_path: Path to the JSON mapping file.

    Returns:
        Dictionary mapping study UIDs to lists of series paths.
        Empty dict if file is missing.
    """
    data = load_json_mapping(mapping_path)
    if not data:
        print(f"Mapping JSON not found or empty: {mapping_path}")
        return {}
    return {study_uid: list(series_list) for study_uid, series_list in data.items()}


def print_valid_series_stats(
    mapping: dict[str, list],
    label: str = "Valid series per study:",
) -> None:
    """Print counts of studies by the number of valid series.

    Args:
        mapping: Dictionary mapping study UIDs to series lists.
        label: Header label for the output.
    """
    if not mapping:
        print("No study mappings found.")
        return
    counts = Counter(len(series_list) for series_list in mapping.values())
    max_series = max(counts.keys(), default=0)
    print(label)
    for series_count in range(max_series + 1):
        print(f"{series_count}: {counts.get(series_count, 0)}")


def _normalize_series_list(series_list):
    """
    Normalize a series list into Path objects.
    """
    if not series_list:
        return []
    return [Path(series_path) for series_path in series_list]


def _select_by_score(
    series_list,
    score_fn,
    prefer="max",
    fallback="keep",
    evaluate_single=False,
):
    """
    Select the best series using a numeric score function.

    prefer controls min/max selection; fallback controls behavior when no scores.
    evaluate_single forces scoring even when only one series is present.
    """
    if not series_list:
        return []
    if len(series_list) == 1 and not evaluate_single:
        return _normalize_series_list(series_list)

    best_score = None
    best_series = []
    for series_path in series_list:
        score = score_fn(series_path)
        if score is None:
            continue
        if best_score is None:
            best_score = score
            best_series = [Path(series_path)]
            continue

        if prefer == "min":
            if score < best_score:
                best_score = score
                best_series = [Path(series_path)]
            elif score == best_score:
                best_series.append(Path(series_path))
        else:
            if score > best_score:
                best_score = score
                best_series = [Path(series_path)]
            elif score == best_score:
                best_series.append(Path(series_path))

    if best_score is None:
        if fallback == "drop":
            return []
        return _normalize_series_list(series_list)
    return best_series


def _select_by_lung_description(series_list):
    """
    Select a unique series whose description contains 'lung'.
    """
    if not series_list:
        return []
    if len(series_list) == 1:
        return _normalize_series_list(series_list)

    lung_series = [
        Path(series_path)
        for series_path in series_list
        if _series_has_lung_description(series_path)
    ]
    if len(lung_series) == 1:
        return lung_series
    return _normalize_series_list(series_list)


def _select_by_identical_hu(series_list):
    """
    Select the first series when all candidates are HU-identical.
    """
    if not series_list:
        return []
    if len(series_list) == 1:
        return _normalize_series_list(series_list)

    reference = series_list[0]
    for candidate in series_list[1:]:
        if not _series_hu_equal(reference, candidate):
            return _normalize_series_list(series_list)
    return [Path(reference)]


DEFAULT_SERIES_CRITERIA = (
    "voxels",
    "lung_kernel",
    "kernel",
    "lung_description",
    "spacing",
    "image_type",
    "identical_hu",
)

SERIES_CRITERIA = {
    "voxels": lambda series_list: _select_by_score(
        series_list,
        _series_voxel_count,
        prefer="max",
        fallback="drop",
        evaluate_single=True,
    ),
    "lung_kernel": lambda series_list: _select_by_score(
        series_list,
        _series_has_lung_kernel,
        prefer="max",
    ),
    "kernel": lambda series_list: _select_by_score(
        series_list,
        _series_kernel_score,
        prefer="max",
    ),
    "lung_description": _select_by_lung_description,
    "spacing": lambda series_list: _select_by_score(
        series_list,
        _series_spacing_norm,
        prefer="min",
    ),
    "image_type": lambda series_list: _select_by_score(
        series_list,
        _series_image_type_score,
        prefer="max",
    ),
    "identical_hu": _select_by_identical_hu,
}


def _resolve_series_criteria(criteria):
    """
    Resolve a list of criteria names into callable selectors.
    """
    if criteria is None:
        criteria = DEFAULT_SERIES_CRITERIA
    resolved = []
    for name in criteria:
        if name not in SERIES_CRITERIA:
            available = ", ".join(sorted(SERIES_CRITERIA.keys()))
            raise ValueError(
                f"Unknown series criterion '{name}'. Options: {available}"
            )
        resolved.append((name, SERIES_CRITERIA[name]))
    return resolved


def _series_uid_from_path(series_path):
    """
    Extract the series UID portion from a series path.
    """
    series_path = Path(series_path)
    if series_path.name.lower() == "instances":
        return series_path.parent.name
    return series_path.name


def _resolve_manual_series(series_list, manual_value):
    """
    Resolve manual overrides to actual series paths within a study.
    """
    if manual_value is None:
        return None

    if isinstance(manual_value, (list, tuple, set)):
        candidates = list(manual_value)
    else:
        candidates = [manual_value]

    series_paths = _normalize_series_list(series_list)
    if not series_paths:
        return None

    selected = []
    selected_set = set()
    for candidate in candidates:
        if candidate is None:
            continue
        candidate_text = str(candidate)
        candidate_path = Path(candidate_text)

        for series_path in series_paths:
            if series_path == candidate_path or series_path.parent == candidate_path:
                if series_path not in selected_set:
                    selected.append(series_path)
                    selected_set.add(series_path)

        for series_path in series_paths:
            if _series_uid_from_path(series_path) == candidate_text:
                if series_path not in selected_set:
                    selected.append(series_path)
                    selected_set.add(series_path)

    if selected:
        return selected
    return None


def _read_series_patient_id(series_path: Path) -> str | None:
    """Read PatientID from the first readable header in sorted file order."""
    try:
        folder = resolve_series_folder(series_path)
        if folder is None:
            return None
        files = sorted(
            path for path in folder.iterdir()
            if path.is_file() and is_dicom_file(path.name)
        )
    except OSError:
        return None
    for path in files:
        header = _read_dicom_header(path, ("PatientID",))
        if header is not None:
            return _normalize_patient_id(getattr(header, "PatientID", None))
    return None


def _deduplicate_selected_patients(
    mapping: dict[str, list[Path]],
    evaluation_cache: dict[Path, dict[str, str]],
    max_workers: int | None,
    show_progress: bool,
    report_output_path: Path | None,
) -> dict[str, list[Path]]:
    """Keep one study per patient, comparing tiers only for duplicate patients."""
    filtered = {study_uid: list(paths) for study_uid, paths in mapping.items()}
    paths = dict.fromkeys(path for series in filtered.values() for path in series)
    patient_ids: dict[Path, str | None] = {}
    if paths:
        workers = get_max_workers(max_workers, len(paths))
        if show_progress:
            _render_progress("Patient ID scan", 0, len(paths))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_read_series_patient_id, path): path for path in paths
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                patient_ids[futures[future]] = future.result()
                if show_progress:
                    _render_progress("Patient ID scan", completed, len(paths))

    patients: dict[str, list[str]] = defaultdict(list)
    studies = {}
    for study_uid in sorted(filtered):
        selected = filtered[study_uid]
        ids = {patient_ids[path] for path in selected}
        entry = {
            "patient_id": None,
            "decision": "excluded",
            "reason": "",
            "winner_study_uid": None,
            "tier_rank": None,
            "series": [
                {"series_path": str(path), "patient_id": patient_ids[path]}
                for path in selected
            ],
        }
        studies[study_uid] = entry
        if not selected:
            entry.update(decision="skipped", reason="no_selected_series")
        elif None in ids:
            entry["reason"] = "missing_patient_id"
            filtered[study_uid] = []
        elif len(ids) > 1:
            entry["reason"] = "conflicting_patient_ids"
            filtered[study_uid] = []
        else:
            patient_id = next(iter(ids))
            entry["patient_id"] = patient_id
            patients[patient_id].append(study_uid)

    duplicate_mapping = {
        study_uid: filtered[study_uid]
        for study_uids in patients.values() if len(study_uids) > 1
        for study_uid in study_uids
    }
    evaluate_mapping_tiers(
        duplicate_mapping, evaluation_cache, max_workers, show_progress,
    )
    for study_uids in patients.values():
        if len(study_uids) == 1:
            study_uid = study_uids[0]
            studies[study_uid].update(
                decision="kept", reason="unique_patient", winner_study_uid=study_uid,
            )
            continue
        for study_uid in study_uids:
            entry = studies[study_uid]
            for path, series_entry in zip(filtered[study_uid], entry["series"]):
                series_entry.update(evaluation_cache[path])
            entry["tier_rank"] = max(
                (evaluation_cache[path]["tier_rank"] for path in filtered[study_uid]),
                key=TIER_RANKS.__getitem__,
            )
        winner = min(
            study_uids,
            key=lambda uid: (-TIER_RANKS[studies[uid]["tier_rank"]], uid),
        )
        tied = sum(
            studies[uid]["tier_rank"] == studies[winner]["tier_rank"]
            for uid in study_uids
        ) > 1
        for study_uid in study_uids:
            entry = studies[study_uid]
            entry["winner_study_uid"] = winner
            if study_uid == winner:
                entry.update(
                    decision="kept",
                    reason="study_uid_tiebreak" if tied else "highest_tier",
                )
            else:
                entry["reason"] = "duplicate_patient_id"
                filtered[study_uid] = []

    reasons = Counter(entry["reason"] for entry in studies.values())
    input_series = sum(len(paths) for paths in mapping.values())
    kept_series = sum(len(paths) for paths in filtered.values())
    summary = {
        "input_cases": len(mapping),
        "kept_cases": sum(bool(paths) for paths in filtered.values()),
        "excluded_cases": sum(entry["decision"] == "excluded" for entry in studies.values()),
        "empty_cases": reasons["no_selected_series"],
        "duplicate_patient_ids": sum(len(uids) > 1 for uids in patients.values()),
        "duplicate_cases_excluded": reasons["duplicate_patient_id"],
        "missing_patient_id_cases": reasons["missing_patient_id"],
        "conflicting_patient_id_cases": reasons["conflicting_patient_ids"],
        "input_series": input_series,
        "kept_series": kept_series,
        "excluded_series": input_series - kept_series,
    }
    if show_progress:
        print(
            f"Patient deduplication: {summary['kept_cases']} cases kept, "
            f"{summary['duplicate_cases_excluded']} duplicate cases excluded, "
            f"{summary['missing_patient_id_cases']} missing Patient ID, "
            f"{summary['conflicting_patient_id_cases']} conflicting Patient IDs."
        )
    if report_output_path is not None:
        save_json_mapping({"summary": summary, "studies": studies}, report_output_path)
    return filtered


def select_best_series_by_criteria(
    mapping: dict[str, list[str | Path]],
    criteria: tuple[str, ...] | list[str] | None = None,
    manual_best_series: dict[str, str | list[str]] | None = None,
    max_workers: int | None = None,
    output_json_path: str | Path | None = None,
    show_progress: bool = True,
    *,
    minimal_tier: str | None = None,
    dataset_split: str | None = None,
    metadata_folder: str | Path | None = None,
    test_set_zips_path: str | Path = DEFAULT_TEST_SET_ZIPS_PATH,
    train_set_zips_path: str | Path = DEFAULT_TRAIN_SET_ZIPS_PATH,
    prompt_for_new_rules: bool = False,
    tier_evaluation_cache: dict[Path, dict[str, str]] | None = None,
) -> dict[str, list[Path]]:
    """Select the best series per study using an ordered list of criteria.

    Order matters; criteria are applied sequentially and ties propagate.
    manual_best_series overrides selection for specified study UIDs and accepts
    series UIDs or full series paths. After selection, keep one study per
    normalized PatientID, choosing its highest selected-series acquisition tier
    and breaking ties by study UID. Missing or conflicting PatientIDs exclude
    the study. Deduplication precedes minimum-tier and geography filtering.

    Args:
        mapping: Dictionary mapping study UIDs to lists of series paths.
        criteria: Ordered list of criteria names (default: DEFAULT_SERIES_CRITERIA).
            Options: voxels, lung_kernel, kernel, lung_description, spacing,
                image_type, identical_hu.
        manual_best_series: Dict of study_uid -> series to force-select.
        max_workers: Number of parallel workers (None = auto based on CPU count).
        output_json_path: Optional path to write the best series mapping and a
            _patient_dedup_report.json sidecar describing patient deduplication.
        show_progress: Whether to display progress bar.
        minimal_tier: Optional minimum acquisition tier, applied after selection
            and before geography filtering. High > Medium > Low > Not evaluated.
            None disables filtering. Names are case-insensitive. When saving a
            mapping, stage decisions are saved in a _tier_filter_report.csv.
        dataset_split: Optional 'train' or 'test' geography filter. ZIP data is
            required; rules match site, then ZIP, then state. A matching rule
            forbids the opposite split; conflicting/unmatched cases are excluded.
        metadata_folder: Folder of CSV/XLSX metadata, required when filtering.
        test_set_zips_path: CSV containing reserved test sites and ZIP prefixes.
            When output_json_path is provided, consolidated metadata and a
            classification report are saved beside the final filtered mapping.
        train_set_zips_path: CSV containing train site, ZIP, and state rules.
        prompt_for_new_rules: In an interactive terminal, confirm saving all
            available site/ZIP/state information for unmatched geography to the
            CSV selected by dataset_split. False never prompts or edits CSVs.
        tier_evaluation_cache: Optional run-local cache shared by patient
            deduplication, minimum-tier filtering, and later tier CSV exports.

    Returns:
        Dictionary mapping study UIDs to lists of selected series Paths.
    """
    minimal_tier = normalize_minimal_tier(minimal_tier)
    if dataset_split is not None and dataset_split not in {"train", "test"}:
        raise ValueError("dataset_split must be None, 'train', or 'test'")
    zip_filter = None
    if dataset_split is not None:
        if metadata_folder is None:
            raise ValueError("metadata_folder is required when dataset_split is enabled")
        zip_filter = DatasetZipFilter(
            metadata_folder, test_set_zips_path, train_set_zips_path
        )

    evaluations = tier_evaluation_cache if tier_evaluation_cache is not None else {}

    def finalize(best_mapping):
        patient_report_path = None
        if output_json_path is not None:
            output_path = Path(output_json_path)
            patient_report_path = output_path.with_name(
                f"{output_path.stem}_patient_dedup_report.json"
            )
        best_mapping = _deduplicate_selected_patients(
            best_mapping, evaluations, max_workers, show_progress, patient_report_path,
        )
        if minimal_tier is not None:
            report_path = None
            if output_json_path is not None:
                output_path = Path(output_json_path)
                report_path = output_path.with_name(f"{output_path.stem}_tier_filter_report.csv")
            best_mapping = filter_mapping_by_minimal_tier(
                best_mapping, minimal_tier, report_output_path=report_path,
                max_workers=max_workers, show_progress=show_progress,
                evaluation_cache=evaluations,
            )
        if zip_filter is not None:
            best_mapping = zip_filter.apply(
                best_mapping, dataset_split, output_json_path,
                prompt_for_new_rules=prompt_for_new_rules,
            )
        if output_json_path is not None:
            save_mapping_json(best_mapping, output_json_path)
        return best_mapping

    if not mapping:
        return finalize({})

    study_items = list(mapping.items())
    if not study_items:
        return {}

    resolved_criteria = _resolve_series_criteria(criteria)
    if not resolved_criteria:
        best_mapping = {
            study_uid: _normalize_series_list(series_list)
            for study_uid, series_list in study_items
        }
        return finalize(best_mapping)

    total_studies = len(study_items)
    workers = get_max_workers(max_workers, total_studies)
    
    if show_progress:
        _render_progress("Best series", 0, total_studies)

    def _best_series_for_study(study_uid, series_list):
        if manual_best_series:
            manual_value = manual_best_series.get(study_uid)
            manual_override = _resolve_manual_series(series_list, manual_value)
            if manual_override is not None:
                return manual_override

        selected = _normalize_series_list(series_list)
        for _, selector in resolved_criteria:
            if len(selected) <= 1:
                break
            selected = selector(selected)
        return selected

    best_mapping = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_study = {
            executor.submit(_best_series_for_study, study_uid, series_list): study_uid
            for study_uid, series_list in study_items
        }

        completed = 0
        for future in as_completed(future_to_study):
            study_uid = future_to_study[future]
            try:
                best_series = future.result()
            except Exception as exc:
                print(f"Best series failed: {study_uid}: {exc}")
                best_series = []

            best_mapping[study_uid] = list(best_series)
            completed += 1
            if show_progress:
                _render_progress("Best series", completed, total_studies)

    return finalize(best_mapping)


def _render_progress(prefix, current, total, width=30):
    """
    Render a simple progress bar to stdout.

    Uses carriage returns to update in-place and prints a newline on completion.
    """
    if total <= 0:
        return
    filled = int(width * current / total)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r{prefix} [{bar}] {current}/{total}")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def _read_dicom_header(file_path, specific_tags):
    """
    Read selected DICOM header tags without pixel data.

    Returns None when parsing fails to keep scanning resilient.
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


def _series_voxel_count(series_folder):
    """
    Estimate voxel count for a series by Rows * Columns * slice count.
    """

    series_path = Path(series_folder)
    if not series_path.exists():
        return None
    dicom_files = [
        p for p in series_path.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return None

    rows = None
    cols = None
    for dicom_file in dicom_files:
        ds = _read_dicom_header(dicom_file, ("Rows", "Columns"))
        if ds is None:
            continue
        if hasattr(ds, "Rows") and hasattr(ds, "Columns"):
            try:
                rows = int(ds.Rows)
                cols = int(ds.Columns)
                break
            except (TypeError, ValueError):
                continue

    if rows is None or cols is None:
        return None
    return rows * cols * len(dicom_files)


def _kernel_numeric_values(kernel_value):
    """
    Extract numeric values from a Convolution Kernel tag.
    """
    if kernel_value is None:
        return []
    if isinstance(kernel_value, (list, tuple)):
        items = kernel_value
    else:
        items = str(kernel_value).split("\\")
    numbers = []
    for item in items:
        if item is None:
            continue
        for match in re.findall(r"\d+(?:\.\d+)?", str(item)):
            try:
                numbers.append(float(match))
            except ValueError:
                continue
    return numbers


def _series_kernel_score(series_folder):
    """
    Extract the highest numeric kernel value for a series.
    """
    series_path = Path(series_folder)
    if not series_path.exists():
        return None
    dicom_files = [
        p for p in series_path.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return None

    for dicom_file in dicom_files:
        ds = _read_dicom_header(dicom_file, ("ConvolutionKernel",))
        if ds is None:
            continue
        kernel_value = getattr(ds, "ConvolutionKernel", None)
        numbers = _kernel_numeric_values(kernel_value)
        if numbers:
            return max(numbers)
    return None


def _series_has_lung_kernel(series_folder):
    """Check the first nonempty ConvolutionKernel tag for an exact LUNG value."""
    series_path = Path(series_folder)
    if not series_path.exists():
        return False

    for dicom_file in series_path.iterdir():
        if not dicom_file.is_file() or not is_dicom_file(dicom_file.name):
            continue
        ds = _read_dicom_header(dicom_file, ("ConvolutionKernel",))
        if ds is None:
            continue
        kernel_value = getattr(ds, "ConvolutionKernel", None)
        if not kernel_value:
            continue
        values = kernel_value.split("\\") if isinstance(kernel_value, str) else kernel_value
        names = [str(value).strip().casefold() for value in values if value is not None]
        if any(names):
            return "lung" in names
    return False


def _series_has_lung_description(series_folder):
    """
    Check whether SeriesDescription contains 'lung' (case-insensitive).
    """
    series_path = Path(series_folder)
    if not series_path.exists():
        return False
    dicom_files = [
        p for p in series_path.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return False

    for dicom_file in dicom_files:
        ds = _read_dicom_header(dicom_file, ("SeriesDescription",))
        if ds is None:
            continue
        description = getattr(ds, "SeriesDescription", None)
        if description is None:
            continue
        if "lung" in str(description).lower():
            return True
        return False
    return False


def _series_spacing_norm(series_folder):
    """
    Compute the norm of the spacing vector [row, col, slice] for a series.
    """
    series_path = Path(series_folder)
    if not series_path.exists():
        return None
    dicom_files = [
        p for p in series_path.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return None

    slice_spacing = _series_slice_spacing_from_positions(dicom_files)
    if slice_spacing is None:
        return None

    for dicom_file in dicom_files:
        ds = _read_dicom_header(
            dicom_file,
            ("PixelSpacing",),
        )
        if ds is None:
            continue
        if not hasattr(ds, "PixelSpacing"):
            continue
        try:
            row_spacing, col_spacing = map(float, ds.PixelSpacing)
        except (TypeError, ValueError):
            continue

        spacing_vector = np.array([row_spacing, col_spacing, slice_spacing], dtype=float)
        return float(np.linalg.norm(spacing_vector))
    return None


def _image_type_tokens(image_type_value):
    """
    Normalize ImageType values to uppercase tokens.
    """
    if image_type_value is None:
        return []
    if isinstance(image_type_value, (list, tuple)):
        items = image_type_value
    else:
        items = [image_type_value]
    tokens = []
    for item in items:
        if item is None:
            continue
        for token in re.findall(r"[A-Za-z0-9]+", str(item)):
            tokens.append(token.upper())
    return tokens


def _series_image_type_score(series_folder):
    """
    Score a series based on ImageType preference.
    """
    series_path = Path(series_folder)
    if not series_path.exists():
        return None
    dicom_files = [
        p for p in series_path.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return None

    for dicom_file in dicom_files:
        ds = _read_dicom_header(dicom_file, ("ImageType",))
        if ds is None:
            continue
        image_type = getattr(ds, "ImageType", None)
        tokens = _image_type_tokens(image_type)
        if not tokens:
            continue
        score = 0
        if "ORIGINAL" in tokens:
            score += 2
        if "PRIMARY" in tokens:
            score += 1
        if "DERIVED" in tokens:
            score -= 2
        if "SECONDARY" in tokens:
            score -= 1
        return score
    return None


def _sorted_series_dicom_files(series_folder):
    """
    Sort DICOM files in a series by instance number or position.
    """
    series_path = Path(series_folder)
    if not series_path.exists():
        return []
    dicom_files = [
        p for p in series_path.iterdir() if p.is_file() and is_dicom_file(p.name)
    ]
    if not dicom_files:
        return []

    items = []
    normal = None
    for dicom_file in dicom_files:
        ds = _read_dicom_header(
            dicom_file,
            ("InstanceNumber", "ImagePositionPatient", "ImageOrientationPatient"),
        )
        if ds is None:
            continue
        if normal is None and hasattr(ds, "ImageOrientationPatient"):
            normal = _slice_normal(ds.ImageOrientationPatient)

        key = None
        if hasattr(ds, "InstanceNumber"):
            try:
                key = int(ds.InstanceNumber)
            except (TypeError, ValueError):
                key = None
        if key is None and hasattr(ds, "ImagePositionPatient"):
            try:
                ipp = np.array(ds.ImagePositionPatient, dtype=float)
                if normal is None:
                    key = tuple(ipp.tolist())
                else:
                    key = float(np.dot(ipp, normal))
            except (TypeError, ValueError):
                key = None
        if key is None:
            key = dicom_file.name

        items.append((key, dicom_file))

    if not items:
        return []
    return [item[1] for item in sorted(items, key=lambda item: item[0])]


def _series_hu_volume(series_folder):
    """
    Load a series into a 3D HU volume.
    """
    files = _sorted_series_dicom_files(series_folder)
    if not files:
        return None

    volume_slices = []
    slice_shape = None
    for dicom_file in files:
        try:
            ds = pydicom.dcmread(dicom_file, force=True)
        except Exception:
            return None

        if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
            return None
        try:
            rows = int(ds.Rows)
            cols = int(ds.Columns)
        except (TypeError, ValueError):
            return None

        if slice_shape is None:
            slice_shape = (rows, cols)
        elif slice_shape != (rows, cols):
            return None

        try:
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        except (TypeError, ValueError):
            return None

        try:
            pixels = ds.pixel_array
        except Exception:
            return None

        hu_slice = pixels.astype(np.float32) * slope + intercept
        if hu_slice.shape != slice_shape:
            return None
        volume_slices.append(hu_slice)

    if not volume_slices:
        return None
    return np.stack(volume_slices, axis=0)


def _series_hu_equal(series_a, series_b, diff_tolerance=1.0, min_match_ratio=0.95):
    """
    Compare two series by HU values across the full volume.
    """
    volume_a = _series_hu_volume(series_a)
    volume_b = _series_hu_volume(series_b)
    if volume_a is None or volume_b is None:
        return False
    if volume_a.shape != volume_b.shape:
        return False

    diff = np.abs(volume_a - volume_b)
    match_ratio = float(np.mean(diff <= diff_tolerance))
    return match_ratio >= min_match_ratio


def _has_required_slice_tags(dataset):
    """
    Check that required geometry tags exist on the dataset.

    Requires orientation, position, spacing, and in-plane dimensions.
    """
    return (
        hasattr(dataset, "ImagePositionPatient")
        and hasattr(dataset, "ImageOrientationPatient")
        and hasattr(dataset, "PixelSpacing")
        and hasattr(dataset, "Rows")
        and hasattr(dataset, "Columns")
    )


def _slice_normal(image_orientation_patient):
    """
    Compute a unit slice normal from ImageOrientationPatient.

    Returns None when the orientation vectors are invalid or degenerate.
    """
    iop = np.array(image_orientation_patient, dtype=float)
    row_cos = iop[:3]
    col_cos = iop[3:]
    normal = np.cross(row_cos, col_cos)
    norm = np.linalg.norm(normal)
    if norm == 0:
        return None
    return normal / norm


def _is_axial_orientation(image_orientation_patient, axial_normal_threshold):
    """
    Decide if the slice normal is sufficiently aligned to the axial axis.

    Uses the absolute Z component to compare against axial_normal_threshold.
    """
    normal = _slice_normal(image_orientation_patient)
    if normal is None:
        return False
    return abs(normal[2]) >= axial_normal_threshold


def _has_512_square_slices(dataset, spacing_tolerance=1e-3):
    """
    Validate that in-plane dimensions are 512x512 and spacing is isotropic.

    Checks Rows/Columns are both 512 and PixelSpacing similarity within tolerance.
    """
    if not hasattr(dataset, "Rows") or not hasattr(dataset, "Columns"):
        return False
    if (
        int(dataset.Rows) != REQUIRED_IN_PLANE_SIZE
        or int(dataset.Columns) != REQUIRED_IN_PLANE_SIZE
    ):
        return False
    if not hasattr(dataset, "PixelSpacing"):
        return False
    row_spacing, col_spacing = map(float, dataset.PixelSpacing)
    return abs(row_spacing - col_spacing) <= spacing_tolerance


def _slice_position_diffs(positions):
    """
    Return sorted adjacent slice-position differences.
    """
    if len(positions) < 2:
        return None
    positions_sorted = np.sort(np.array(positions, dtype=float))
    diffs = np.diff(positions_sorted)
    if np.any(diffs <= 0):
        return None
    return diffs


def _slice_spacing_from_positions(positions):
    """
    Estimate actual slice spacing from ImagePositionPatient-derived positions.
    """
    diffs = _slice_position_diffs(positions)
    if diffs is None:
        return None
    return float(np.median(diffs))


def _is_contiguous_spacing(positions, reference_spacing, max_spacing, rtol=0.05, atol=0.1):
    """
    Verify that slices are contiguous and spacing stays within bounds.

    Sorts positions, rejects duplicates, estimates expected spacing, and ensures
    gaps match within tolerance and do not exceed max_spacing.
    """
    diffs = _slice_position_diffs(positions)
    if diffs is None:
        return False
    expected = (
        float(np.median(diffs))
        if reference_spacing is None
        else float(reference_spacing)
    )
    if expected <= 0 or expected > max_spacing:
        return False
    return np.allclose(diffs, expected, rtol=rtol, atol=atol)


def _contiguous_spacing_from_positions(
    positions,
    max_spacing,
    rtol=0.05,
    atol=0.1,
):
    """
    Return geometric slice spacing only after contiguity validation passes.
    """
    if not _is_contiguous_spacing(
        positions,
        reference_spacing=None,
        max_spacing=max_spacing,
        rtol=rtol,
        atol=atol,
    ):
        return None
    return _slice_spacing_from_positions(positions)


def _validate_spacing_bounds(
    min_spacing: float | None,
    max_spacing: float | None,
) -> None:
    """Validate optional inclusive slice-spacing bounds."""
    if min_spacing is not None and max_spacing is not None:
        if min_spacing > max_spacing:
            raise ValueError(
                "min_spacing must be less than or equal to max_spacing"
            )


def _spacing_failure_reason(
    slice_spacing: float,
    min_spacing: float | None,
    max_spacing: float | None,
) -> str | None:
    """Return the failure reason for a slice spacing outside configured bounds."""
    _validate_spacing_bounds(min_spacing, max_spacing)
    if min_spacing is not None and slice_spacing < min_spacing:
        return "slice_spacing_too_small"
    if max_spacing is not None and slice_spacing > max_spacing:
        return "slice_spacing_too_large"
    return None


def _series_slice_spacing_from_positions(dicom_files):
    """
    Estimate a series' slice spacing from slice positions.
    """
    normal = None
    positions = []
    for dicom_file in dicom_files:
        ds = _read_dicom_header(
            dicom_file,
            ("ImageOrientationPatient", "ImagePositionPatient"),
        )
        if ds is None:
            continue
        if not hasattr(ds, "ImageOrientationPatient"):
            continue
        if not hasattr(ds, "ImagePositionPatient"):
            continue

        if normal is None:
            try:
                normal = _slice_normal(ds.ImageOrientationPatient)
            except (TypeError, ValueError):
                continue
            if normal is None:
                continue

        try:
            ipp = np.array(ds.ImagePositionPatient, dtype=float)
            positions.append(float(np.dot(ipp, normal)))
        except (TypeError, ValueError):
            continue

    return _contiguous_spacing_from_positions(positions, max_spacing=float("inf"))


def _folder_has_dicom_or_tar_files(folder: Path) -> bool:
    return any(
        p.is_file() and (is_dicom_file(p.name) or p.name.endswith(TAR_EXTENSIONS))
        for p in folder.iterdir()
    )


def _looks_like_series_folder(folder: Path) -> bool:
    return (folder / "instances").is_dir() or _folder_has_dicom_or_tar_files(folder)


def _looks_like_study_folder(folder: Path) -> bool:
    return any(
        p.is_dir() and _looks_like_series_folder(p)
        for p in folder.iterdir()
    )


def _study_series_pairs_from_dataset_dir(dataset_dir: Path) -> list[tuple[str, Path]]:
    pairs = []
    studies_path = dataset_dir / "dicomweb" / "studies"
    if studies_path.exists():
        for study_uid in studies_path.iterdir():
            if not study_uid.is_dir():
                continue
            series_folder = study_uid / "series"
            if series_folder.exists():
                pairs.append((study_uid.name, series_folder))
        return pairs

    for study_uid in dataset_dir.iterdir():
        if not study_uid.is_dir():
            continue
        if not (
            _looks_like_study_folder(study_uid)
            or _folder_has_dicom_or_tar_files(study_uid)
        ):
            continue
        pairs.append((study_uid.name, study_uid))
    return pairs


def _collect_study_series_pairs(root_path: Path) -> list[tuple[str, Path]]:
    """Collect study-to-series-root pairs for old dicomweb and direct UID layouts."""
    pairs = []
    seen = set()
    candidate_roots = [root_path]
    candidate_roots.extend(p for p in root_path.iterdir() if p.is_dir())

    for dataset_dir in candidate_roots:
        for study_uid, series_root in _study_series_pairs_from_dataset_dir(dataset_dir):
            key = (study_uid, series_root.resolve())
            if key in seen:
                continue
            seen.add(key)
            pairs.append((study_uid, series_root))
    return pairs


def _candidate_series_folders(series_root: Path) -> list[Path]:
    if any(p.is_file() and is_dicom_file(p.name) for p in series_root.iterdir()):
        return [series_root]
    return [p for p in series_root.iterdir() if p.is_dir()]


def _series_failure(series_path: Path, reason: str, details: dict | None = None) -> dict:
    entry = {
        "series_path": str(series_path),
        "reason": reason,
    }
    if details:
        entry["details"] = details
    return entry


def _shape_failure_details(dataset) -> dict:
    details = {
        "required_size": REQUIRED_IN_PLANE_SIZE,
    }
    if hasattr(dataset, "Rows"):
        try:
            details["rows"] = int(dataset.Rows)
        except (TypeError, ValueError):
            details["rows"] = str(dataset.Rows)
    if hasattr(dataset, "Columns"):
        try:
            details["columns"] = int(dataset.Columns)
        except (TypeError, ValueError):
            details["columns"] = str(dataset.Columns)
    if hasattr(dataset, "PixelSpacing"):
        try:
            details["pixel_spacing"] = [str(value) for value in dataset.PixelSpacing]
        except TypeError:
            details["pixel_spacing"] = str(dataset.PixelSpacing)
    return details


def _validate_dicom_series(
    series_folder: str | Path,
    min_slices: int,
    max_spacing: float | None,
    non_axial_terms: tuple[str, ...],
    axial_normal_threshold: float,
    existing_patient_ids: set[str] | None = None,
    min_spacing: float | None = None,
) -> tuple[Path | None, dict | None]:
    _validate_spacing_bounds(min_spacing, max_spacing)
    original_series_folder = Path(series_folder)
    resolved_series_folder = resolve_series_folder(original_series_folder)
    if resolved_series_folder is None or not resolved_series_folder.exists():
        return None, _series_failure(
            original_series_folder,
            "series_folder_missing",
        )

    dicom_files = [
        p
        for p in resolved_series_folder.iterdir()
        if p.is_file() and is_dicom_file(p.name)
    ]
    if len(dicom_files) < min_slices:
        return None, _series_failure(
            resolved_series_folder,
            "too_few_files",
            {
                "dicom_file_count": len(dicom_files),
                "min_slices": min_slices,
            },
        )

    ds0 = None
    ds0_path = None
    readable_header_count = 0
    missing_required_tags_count = 0
    for dicom_file in dicom_files:
        ds = _read_dicom_header(dicom_file, SERIES_HEADER_TAGS)
        if ds is None:
            continue
        readable_header_count += 1
        if not _has_required_slice_tags(ds):
            missing_required_tags_count += 1
            continue
        ds0 = ds
        ds0_path = dicom_file
        break

    if ds0 is None:
        if readable_header_count == 0:
            return None, _series_failure(
                resolved_series_folder,
                "no_readable_header",
                {
                    "dicom_file_count": len(dicom_files),
                },
            )
        return None, _series_failure(
            resolved_series_folder,
            "missing_required_tags",
            {
                "readable_header_count": readable_header_count,
                "missing_required_tags_count": missing_required_tags_count,
            },
        )

    patient_id = _normalize_patient_id(getattr(ds0, "PatientID", None))
    if (
        patient_id is not None
        and existing_patient_ids
        and patient_id in existing_patient_ids
    ):
        return None, _series_failure(
            resolved_series_folder,
            "patient_id_already_on_nas",
        )

    if _series_has_contrast_info(ds0):
        return None, _series_failure(resolved_series_folder, "contrast_series")

    if _series_is_non_axial(ds0.get("SeriesDescription"), non_axial_terms):
        return None, _series_failure(
            resolved_series_folder,
            "non_axial_description",
            {
                "series_description": str(ds0.get("SeriesDescription")),
            },
        )

    try:
        has_512_square_slices = _has_512_square_slices(ds0)
    except (TypeError, ValueError) as exc:
        details = _shape_failure_details(ds0)
        details["error"] = str(exc)
        return None, _series_failure(
            resolved_series_folder,
            "not_512_square_slices",
            details,
        )
    if not has_512_square_slices:
        return None, _series_failure(
            resolved_series_folder,
            "not_512_square_slices",
            _shape_failure_details(ds0),
        )

    try:
        normal = _slice_normal(ds0.ImageOrientationPatient)
    except (TypeError, ValueError) as exc:
        return None, _series_failure(
            resolved_series_folder,
            "invalid_slice_normal",
            {
                "image_orientation_patient": [
                    str(value) for value in ds0.ImageOrientationPatient
                ],
                "error": str(exc),
            },
        )
    if normal is None:
        return None, _series_failure(
            resolved_series_folder,
            "invalid_slice_normal",
            {
                "image_orientation_patient": [
                    str(value) for value in ds0.ImageOrientationPatient
                ],
            },
        )

    if abs(normal[2]) < axial_normal_threshold:
        return None, _series_failure(
            resolved_series_folder,
            "non_axial_orientation",
            {
                "axial_normal_threshold": axial_normal_threshold,
                "image_orientation_patient": [
                    str(value) for value in ds0.ImageOrientationPatient
                ],
            },
        )

    positions = []
    try:
        ipp0 = np.array(ds0.ImagePositionPatient, dtype=float)
        positions.append(float(np.dot(ipp0, normal)))
    except (TypeError, ValueError) as exc:
        return None, _series_failure(
            resolved_series_folder,
            "missing_required_tags",
            {
                "invalid_tag": "ImagePositionPatient",
                "dicom_file": str(ds0_path),
                "error": str(exc),
            },
        )
    valid_count = 1

    for dicom_file in dicom_files:
        if dicom_file == ds0_path:
            continue
        ds = _read_dicom_header(dicom_file, SLICE_HEADER_TAGS)
        if ds is None:
            continue
        if not _has_required_slice_tags(ds):
            continue
        try:
            ipp = np.array(ds.ImagePositionPatient, dtype=float)
            positions.append(float(np.dot(ipp, normal)))
        except (TypeError, ValueError):
            continue
        valid_count += 1

    if valid_count < min_slices:
        return None, _series_failure(
            resolved_series_folder,
            "too_few_valid_slices",
            {
                "valid_slice_count": valid_count,
                "min_slices": min_slices,
                "dicom_file_count": len(dicom_files),
            },
        )

    slice_spacing = _contiguous_spacing_from_positions(
        positions,
        max_spacing=float("inf"),
    )
    if slice_spacing is None:
        return None, _series_failure(
            resolved_series_folder,
            "non_contiguous_spacing",
            {
                "valid_slice_count": valid_count,
                "reference_spacing": None,
                "max_spacing": max_spacing,
            },
        )
    spacing_failure_reason = _spacing_failure_reason(
        slice_spacing,
        min_spacing=min_spacing,
        max_spacing=max_spacing,
    )
    if spacing_failure_reason is not None:
        details = {"slice_spacing": slice_spacing}
        if min_spacing is not None:
            details["min_spacing"] = min_spacing
        if max_spacing is not None:
            details["max_spacing"] = max_spacing
        return None, _series_failure(
            resolved_series_folder,
            spacing_failure_reason,
            details,
        )

    return resolved_series_folder, None


def _find_valid_dicom_series_with_failures(
    series_root: str | Path,
    min_slices: int = 150,
    max_spacing: float | None = 2.0,
    non_axial_terms: tuple[str, ...] = NON_AXIAL_TERMS,
    axial_normal_threshold: float = 0.9,
    existing_patient_ids: set[str] | None = None,
    min_spacing: float | None = None,
) -> tuple[list[Path], list[dict]]:
    _validate_spacing_bounds(min_spacing, max_spacing)
    root_path = Path(series_root)
    if not root_path.exists():
        return [], [_series_failure(root_path, "series_folder_missing")]

    series_folders = _candidate_series_folders(root_path)
    if not series_folders:
        return [], [
            _series_failure(
                root_path,
                "series_folder_missing",
                {
                    "candidate_series_count": 0,
                },
            )
        ]

    valid_series = []
    failures = []
    for series_folder in series_folders:
        valid_path, failure = _validate_dicom_series(
            series_folder,
            min_slices=min_slices,
            max_spacing=max_spacing,
            existing_patient_ids=existing_patient_ids,
            min_spacing=min_spacing,
            non_axial_terms=non_axial_terms,
            axial_normal_threshold=axial_normal_threshold,
        )
        if valid_path is not None:
            valid_series.append(valid_path)
        elif failure is not None:
            failures.append(failure)

    return valid_series, failures


def find_valid_dicom_series(
    series_root: str | Path,
    min_slices: int = 150,
    max_spacing: float | None = 2.0,
    non_axial_terms: tuple[str, ...] = NON_AXIAL_TERMS,
    axial_normal_threshold: float = 0.9,
    min_spacing: float | None = None,
) -> list[Path]:
    """Scan series folders and return those that meet the filtering rules.

    Accepts a series folder or a parent containing series folders. For each
    series DICOM folder it validates:
    - 512x512 square in-plane slices
    - Axial orientation
    - Spacing within the configured inclusive bounds
    - Contiguous slice positions
    - Minimum slice count

    Args:
        series_root: Path to scan for series folders.
        min_slices: Minimum number of slices required.
        max_spacing: Maximum allowed slice spacing in mm, or None for no maximum.
        min_spacing: Minimum allowed slice spacing in mm, or None for no minimum.
        non_axial_terms: Keywords indicating non-axial scans.
        axial_normal_threshold: Minimum Z-component for axial orientation.

    Returns:
        List of valid series folder Paths.
    """
    valid_series, _ = _find_valid_dicom_series_with_failures(
        series_root,
        min_slices=min_slices,
        max_spacing=max_spacing,
        min_spacing=min_spacing,
        non_axial_terms=non_axial_terms,
        axial_normal_threshold=axial_normal_threshold,
    )
    return valid_series


def map_studies_to_valid_series(
    dataset_root: str | Path,
    min_slices: int = 150,
    max_spacing: float | None = 2.0,
    non_axial_terms: tuple[str, ...] = NON_AXIAL_TERMS,
    axial_normal_threshold: float = 0.9,
    max_workers: int | None = None,
    output_json_path: str | Path | None = None,
    show_progress: bool = True,
    failure_report_json_path: str | Path | None = None,
    existing_patient_id_roots: str
    | Path
    | list[str | Path]
    | tuple[str | Path, ...]
    | None = None,
    min_spacing: float | None = None,
) -> dict[str, list[Path]]:
    """Map study UID to list of valid series folders under a dataset root.

    Traverses either dataset_root/*/dicomweb/studies/*/series or
    dataset_root/*/<study_uid>/<series_uid> and runs find_valid_dicom_series
    in parallel.

    Args:
        dataset_root: Root directory containing the dataset structure.
        min_slices: Minimum number of slices required per series.
        max_spacing: Maximum allowed slice spacing in mm, or None for no maximum.
        min_spacing: Minimum allowed slice spacing in mm, or None for no minimum.
        non_axial_terms: Keywords indicating non-axial scans.
        axial_normal_threshold: Minimum Z-component for axial orientation.
        max_workers: Number of parallel workers (None = auto based on CPU count).
        output_json_path: Optional path to write the mapping JSON.
        show_progress: Whether to display progress bar.
        failure_report_json_path: Optional path to write invalid-study failure
            details. Defaults to output_json_path stem + "_failure_report.json"
            when output_json_path is provided.
        existing_patient_id_roots: Optional processed-data root or roots used to
            exclude raw DICOM series whose Patient ID already exists on NAS.

    Returns:
        Dictionary mapping study UIDs to lists of valid series Paths.
    """
    existing_patient_ids = (
        collect_existing_patient_ids(existing_patient_id_roots)
        if existing_patient_id_roots is not None
        else None
    )
    _validate_spacing_bounds(min_spacing, max_spacing)
    root_path = Path(dataset_root).resolve()
    if not root_path.exists():
        print(f"Dataset root not found: {root_path}")
        return {}

    study_series_pairs = _collect_study_series_pairs(root_path)

    if not study_series_pairs:
        return {}

    total_studies = len(study_series_pairs)
    workers = get_max_workers(max_workers, total_studies)
    
    mapping = {}
    failure_report = {}
    if show_progress:
        _render_progress("Study scan", 0, total_studies)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_study = {
            executor.submit(
                _find_valid_dicom_series_with_failures,
                series_folder,
                min_slices=min_slices,
                max_spacing=max_spacing,
                existing_patient_ids=existing_patient_ids,
                min_spacing=min_spacing,
                non_axial_terms=non_axial_terms,
                axial_normal_threshold=axial_normal_threshold,
            ): (study_uid, series_folder)
            for study_uid, series_folder in study_series_pairs
        }

        completed = 0
        for future in as_completed(future_to_study):
            study_uid, series_folder = future_to_study[future]
            try:
                valid_series, series_failures = future.result()
            except Exception as exc:
                print(f"Study failed: {study_uid} ({series_folder}): {exc}")
                valid_series = []
                series_failures = [
                    _series_failure(
                        series_folder,
                        "study_scan_failed",
                        {
                            "error": str(exc),
                        },
                    )
                ]

            if study_uid in mapping:
                mapping[study_uid].extend(valid_series)
            else:
                mapping[study_uid] = list(valid_series)

            if series_failures:
                if study_uid not in failure_report:
                    failure_report[study_uid] = {
                        "series_root": str(series_folder),
                        "series": [],
                    }
                failure_report[study_uid]["series"].extend(series_failures)

            completed += 1
            if show_progress:
                _render_progress("Study scan", completed, total_studies)

    if output_json_path is not None:
        save_mapping_json(mapping, output_json_path)

    report_path = _failure_report_path(output_json_path, failure_report_json_path)
    if report_path is not None:
        invalid_study_report = {
            study_uid: report_entry
            for study_uid, report_entry in failure_report.items()
            if not mapping.get(study_uid)
        }
        save_json_mapping(invalid_study_report, report_path)

    return mapping


def extract_unextracted_tars(
    folder: str | Path,
    delete_tars: bool = False,
) -> None:
    """Extract tar archives in a folder that are not already extracted.

    Uses the tar filename to derive the target directory and optionally deletes
    the archive after successful extraction.

    Args:
        folder: Directory containing tar files to extract.
        delete_tars: Whether to delete tar files after extraction.
    """
    folder_path = Path(folder).resolve()
    if not folder_path.exists():
        print(f"Folder not found: {folder_path}")
        return

    for filepath in folder_path.iterdir():
        if not filepath.is_file():
            continue

        # Check if it's a tar-like file
        if not filepath.name.endswith(TAR_EXTENSIONS):
            continue

        # Name of the folder that should exist after extraction
        base_name = filepath.name.split(".tar")[0]
        target_dir = folder_path / base_name

        if target_dir.exists():
            print(f"Already extracted: {filepath.name}")
            if delete_tars:
                try:
                    filepath.chmod(stat.S_IWRITE)
                    filepath.unlink()
                    print(f"Deleted tar: {filepath.name}")
                except Exception as delete_error:
                    print(f"Failed to delete {filepath.name}: {delete_error}")
            continue

        print(f"Extracting: {filepath.name} ...")

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(filepath, "r:*") as tar:
                tar.extractall(target_dir)
            print(f"Extracted into: {target_dir}")

            if delete_tars:
                try:
                    filepath.chmod(stat.S_IWRITE)
                    filepath.unlink()
                    print(f"Deleted tar: {filepath.name}")
                except Exception as delete_error:
                    print(f"Failed to delete {filepath.name}: {delete_error}")
        except Exception as e:
            print(f"Failed to extract {filepath.name}: {e}")


def extract_tars_in_all_subfolders(
    root_folder: str | Path,
    delete_tars: bool = False,
    max_workers: int | None = None,
    show_progress: bool = True,
) -> None:
    """Recursively extract tar files under dataset structure.

    Scans either dataset_root/*/dicomweb/studies/*/series or
    dataset_root/*/<study_uid> for tar archives and extracts them in parallel.

    Args:
        root_folder: Root directory of the dataset.
        delete_tars: Whether to delete tar files after extraction.
        max_workers: Number of parallel workers (None = auto based on CPU count).
        show_progress: Whether to display progress bar.
    """
    root_path = Path(root_folder).resolve()
    if not root_path.exists():
        print(f"Root folder not found: {root_path}")
        return

    series_folders = []
    seen = set()
    for _, series_folder in _collect_study_series_pairs(root_path):
        key = series_folder.resolve()
        if key in seen:
            continue
        seen.add(key)
        series_folders.append(series_folder)

    if not series_folders:
        return

    total_series = len(series_folders)
    workers = get_max_workers(max_workers, total_series)
    
    if show_progress:
        _render_progress("Tar extract", 0, total_series)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_series = {
            executor.submit(
                extract_unextracted_tars,
                folder=series_folder,
                delete_tars=delete_tars,
            ): series_folder
            for series_folder in series_folders
        }

        completed = 0
        for future in as_completed(future_to_series):
            series_folder = future_to_series[future]
            try:
                future.result()
            except Exception as exc:
                print(f"Series failed: {series_folder}: {exc}")
            completed += 1
            if show_progress:
                _render_progress("Tar extract", completed, total_series)


datasets_to_run = [
    r"/NAS/Medical/Lungs/Medtronic/lung_seg/raw_data/new_lung_CT_2.0",
]

# Optional tier filtering: None (disabled), "High", "Medium", "Low", "Not evaluated".
minimal_tier = "High"

# Optional geography filtering: None (disabled), "train", or "test".
dataset_split = "test"
metadata_folder = Path(
    "/NAS/Medical/Lungs/Medtronic/lung_seg/metadatas/metadatas_gradient"
)
test_set_zips_path = DEFAULT_TEST_SET_ZIPS_PATH
train_set_zips_path = DEFAULT_TRAIN_SET_ZIPS_PATH
prompt_for_new_rules = True  # Used only with an enabled split and interactive stdin.


if __name__ == "__main__":
    for dataset in datasets_to_run:
        extract_tars_in_all_subfolders(dataset, delete_tars=False, max_workers=12)
        valid_matches_mapping_output_name = "valid_series_mapping_new_lung_CT_2.0.json"

        output_path = Path("debug") / valid_matches_mapping_output_name
        load_from_debug = True
        if load_from_debug and output_path.exists():
            mapping = load_mapping_json(output_path)
        else:
            mapping = map_studies_to_valid_series(
                dataset,
                min_slices=150,
                max_spacing=2.0,
                max_workers=12,
                output_json_path=output_path,
                existing_patient_id_roots=[
                    "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii",
                    "/NAS/Medical/Lungs/Medtronic/lung_seg/medtronic_test_cases",
                    "/NAS/Medical/Lungs/Medtronic/lung_seg/down_the_road",
                ],
            )
        print_valid_series_stats(mapping)

        series_criteria = [
            "voxels",
            "kernel",
            "lung_kernel",
            "lung_description",
            "spacing",
            "image_type",
            "identical_hu",
        ]

        manual_best_series = {}

        best_mapping_output_name = "best_series_mapping_new_lung_CT_2.0_test_high.json"
        best_output_path = Path("debug") / best_mapping_output_name
        tier_evaluation_cache = {}
        best_mapping = select_best_series_by_criteria(
            mapping,
            criteria=series_criteria,
            manual_best_series=manual_best_series,
            max_workers=12,
            output_json_path=best_output_path,
            show_progress=True,
            minimal_tier=minimal_tier,
            dataset_split=dataset_split,
            metadata_folder=metadata_folder,
            test_set_zips_path=test_set_zips_path,
            train_set_zips_path=train_set_zips_path,
            prompt_for_new_rules=prompt_for_new_rules,
            tier_evaluation_cache=tier_evaluation_cache,
        )
        write_series_tier_csv(
            best_mapping,
            best_output_path.with_name(f"{best_output_path.stem}_tiers.csv"),
            max_workers=12,
            evaluation_cache=tier_evaluation_cache,
            metadata_folder=metadata_folder,
        )
        print_valid_series_stats(best_mapping, label="Best series per study:")
