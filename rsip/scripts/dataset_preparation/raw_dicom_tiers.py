"""Acquisition tiers from the supplied Appendix A rules, using raw DICOM geometry."""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom

from rsip.scripts.dataset_preparation.common import (
    collate_metadata,
    get_max_workers,
    is_dicom_file,
    resolve_series_folder,
)
from rsip.scripts.dataset_preparation.filter_reports import write_tier_filter_report

HIGH = "High"
MEDIUM = "Medium"
LOW = "Low"
NOT_EVALUATED = "Not evaluated"
TIER_RANKS = {NOT_EVALUATED: 0, LOW: 1, MEDIUM: 2, HIGH: 3}
VALUE_TOLERANCE = 1e-4
ORIENTATION_TOLERANCE = 1e-3
NO_CONTRAST_VALUES = {"", "none", "no", "0", "false", "no contrast"}
UNKNOWN_TEXT_VALUES = {"unknown", "n/a", "na", "null", "not reported"}
HEADER_TAGS = (
    "SliceThickness", "PixelSpacing", "ReconstructionFieldOfView",
    "ReconstructionDiameter", "KVP", "SpiralPitchFactor", "PatientPosition",
    "ImageOrientationPatient", "ImagePositionPatient", "SpacingBetweenSlices",
    "Rows", "Columns", "ContrastBolusAgent", "ContrastBolusRoute", "ImageType",
    "StudyDescription", "SeriesDescription", "ManufacturerModelName", "Modality",
)
CSV_COLUMNS = (
    "case_id", "chosen_series_id", "tier_rank",
    "low_reasons", "medium_reasons", "unverified_reasons",
    "state", "zipcode",
)


@dataclass(frozen=True)
class Evaluation:
    tier: str
    reason: str = ""


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _numbers(value) -> list[float | None]:
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"[\\,;/\s]+", value.strip("[]()"))
    try:
        return [_number(part) for part in value]
    except TypeError:
        return []


def _positive(value) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def _numeric_tier(value, maximum, high_maximum=None, minimum=None, unit="") -> Evaluation:
    if not _positive(value):
        return Evaluation(NOT_EVALUATED, "Missing or invalid; requires a finite positive value")
    if value > maximum + VALUE_TOLERANCE:
        return Evaluation(LOW, f"Value {value:g}{unit} exceeds {maximum:g}{unit}")
    if minimum is not None and value < minimum - VALUE_TOLERANCE:
        return Evaluation(LOW, f"Value {value:g}{unit} is below {minimum:g}{unit}")
    if high_maximum is not None and value > high_maximum + VALUE_TOLERANCE:
        return Evaluation(
            MEDIUM,
            f"Value {value:g}{unit} is > {high_maximum:g}{unit} and <= {maximum:g}{unit}",
        )
    return Evaluation(HIGH)


def _text_tier(value, accepted) -> Evaluation:
    text = str(value or "").strip().upper()
    if not text or text.lower() in UNKNOWN_TEXT_VALUES:
        return Evaluation(NOT_EVALUATED, f"Missing or ambiguous; requires {' or '.join(sorted(accepted))}")
    if text not in accepted:
        return Evaluation(LOW, f"Unsupported value {text!r}; requires {' or '.join(sorted(accepted))}")
    return Evaluation(HIGH)


def _pixel_spacing_tier(spacing) -> Evaluation:
    if any(_positive(value) and value > 1.5 + VALUE_TOLERANCE for value in spacing[:2]):
        return Evaluation(LOW, f"Axes {spacing} mm include a value > 1.5 mm")
    if len(spacing) != 2 or not all(_positive(value) for value in spacing):
        return Evaluation(NOT_EVALUATED, f"Axes {spacing}; requires two finite positive axes")
    return _numeric_tier(max(spacing), 1.5, high_maximum=1, unit=" mm")


def _fov(header, spacing, rows, columns) -> float | None:
    if (len(spacing) == 2 and all(_positive(value) for value in spacing)
            and _positive(rows) and _positive(columns)):
        return max(rows * spacing[0], columns * spacing[1])
    fov = _numbers(header.get("ReconstructionFieldOfView"))
    if len(fov) == 2 and all(_positive(value) for value in fov):
        return max(fov)
    return _number(header.get("ReconstructionDiameter"))


def _orientation_tier(orientation) -> Evaluation:
    if len(orientation) != 6 or any(value is None for value in orientation):
        return Evaluation(NOT_EVALUATED, "Missing or invalid; requires six finite components")
    for row_sign in (1, -1):
        for column_sign in (1, -1):
            target = (row_sign, 0, 0, 0, column_sign, 0)
            if np.allclose(orientation, target, rtol=0, atol=ORIENTATION_TOLERANCE):
                return Evaluation(HIGH)
    return Evaluation(LOW, f"Orientation {orientation} differs from supported axial variations")


def _interval_tier(headers, image_count, thickness) -> Evaluation:
    orientation = _numbers(headers[0].get("ImageOrientationPatient"))
    positions = []
    if len(orientation) == 6 and all(value is not None for value in orientation):
        normal = np.cross(orientation[:3], orientation[3:])
        magnitude = np.linalg.norm(normal)
        if math.isfinite(magnitude) and magnitude > 0:
            normal /= magnitude
            for header in headers:
                position = _numbers(header.get("ImagePositionPatient"))
                if len(position) == 3 and all(value is not None for value in position):
                    positions.append(float(np.dot(position, normal)))

    interval = _number(headers[0].get("SpacingBetweenSlices"))
    complete = False
    if len(positions) >= 2:
        differences = np.diff(sorted(positions))
        if np.any(differences <= 0):
            return Evaluation(LOW, "Duplicate slice positions; slice interval is not positive")
        if len(positions) != image_count:
            return Evaluation(
                NOT_EVALUATED,
                f"Incomplete slice positions ({len(positions)}/{image_count}); "
                "uniformity and gaps are unverified",
            )
        interval = float(np.median(differences))
        # Match filter_raw_dicoms._is_contiguous_spacing tolerances.
        if not np.allclose(differences, interval, rtol=0.05, atol=0.1):
            return Evaluation(LOW, f"Nonuniform slice intervals: {min(differences):g}-{max(differences):g} mm")
        complete = len(positions) == image_count
    if (_positive(interval) and _positive(thickness)
            and interval > thickness + VALUE_TOLERANCE):
        return Evaluation(LOW, f"Interval {interval:g} mm exceeds thickness {thickness:g} mm: gaps between slices")
    if not complete or not _positive(interval) or not _positive(thickness):
        return Evaluation(
            NOT_EVALUATED,
            "Uniform spacing and absence of gaps unverified; "
            f"valid positions={len(positions)}/{image_count}, "
            f"interval={interval}, thickness={thickness}",
        )
    return Evaluation(HIGH)


def _matrix_tier(rows, columns) -> Evaluation:
    if any(_positive(value) and value.is_integer() and value != 512 for value in (rows, columns)):
        return Evaluation(LOW, f"Matrix {rows}x{columns} differs from 512x512")
    if not all(_positive(value) and value.is_integer() for value in (rows, columns)):
        return Evaluation(NOT_EVALUATED, f"Matrix {rows}x{columns} is missing or invalid")
    return Evaluation(HIGH)


def _contrast_tier(header) -> Evaluation:
    values = {label: str(header.get(tag) or "").strip().lower() for label, tag in (
        ("agent", "ContrastBolusAgent"), ("route", "ContrastBolusRoute"),
    )}
    recorded = [f"{label}={value}" for label, value in values.items()
                if value not in NO_CONTRAST_VALUES | UNKNOWN_TEXT_VALUES]
    if recorded:
        return Evaluation(LOW, f"Contrast recorded: {', '.join(recorded)}")
    if any(value in UNKNOWN_TEXT_VALUES for value in values.values()):
        return Evaluation(NOT_EVALUATED, f"Ambiguous contrast attributes: {values}")
    return Evaluation(HIGH)


def _summarize(evaluations: dict[str, Evaluation]) -> dict[str, str]:
    """Combine acquisition checks and retain their grouped supporting reasons.

    Any Low check makes the series Low. Otherwise missing/unverified evidence
    makes it Not evaluated, then a Medium check makes it Medium; all remaining
    checks pass as High. This evidence precedence differs from the acceptance
    ranking High > Medium > Low > Not evaluated used by the minimum-tier filter.
    """
    tiers = {evaluation.tier for evaluation in evaluations.values()}
    result = {"tier_rank": next((tier for tier in (LOW, NOT_EVALUATED, MEDIUM) if tier in tiers), HIGH)}
    for tier, column in ((LOW, "low_reasons"), (MEDIUM, "medium_reasons"),
                         (NOT_EVALUATED, "unverified_reasons")):
        result[column] = "; ".join(f"{label}: {evaluation.reason}"
                                   for label, evaluation in evaluations.items()
                                   if evaluation.tier == tier)
    return result


def evaluate_series_tier(series_path: str | Path) -> str:
    """Return High, Medium, Low, or Not evaluated for a single-frame CT series."""
    return evaluate_series_details(series_path)["tier_rank"]


def normalize_minimal_tier(value: str | None) -> str | None:
    """Validate an optional threshold using High > Medium > Low > Not evaluated."""
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().casefold()
        for tier in TIER_RANKS:
            if normalized == tier.casefold():
                return tier
    raise ValueError("minimal_tier must be None, 'High', 'Medium', 'Low', or 'Not evaluated'")


def evaluate_mapping_tiers(mapping, evaluation_cache, max_workers, show_progress):
    """Evaluate each unique selected path once, reusing this run's results."""
    paths = dict.fromkeys(Path(path) for series_paths in mapping.values() for path in series_paths)
    pending = [path for path in paths if path not in evaluation_cache]
    if not pending:
        return
    workers = get_max_workers(max_workers, len(pending))
    total = len(paths)
    completed = total - len(pending)

    def progress():
        if show_progress:
            print(
                f"\rTier evaluation: {completed}/{total} series ({workers} workers)",
                end="\n" if completed == total else "", flush=True,
            )

    progress()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(evaluate_series_details, path): path for path in pending}
        for future in as_completed(futures):
            path = futures[future]
            try:
                evaluation_cache[path] = future.result()
            except Exception as error:
                raise RuntimeError(f"Tier evaluation failed for {path}: {error}") from error
            completed += 1
            progress()


def filter_mapping_by_minimal_tier(
    mapping: dict[str, list[str | Path]],
    minimal_tier: str | None = None,
    *,
    report_output_path: str | Path | None = None,
    max_workers: int | None = None,
    show_progress: bool = True,
    evaluation_cache: dict[Path, dict[str, str]] | None = None,
) -> dict[str, list[Path]]:
    """Prune selected series below a threshold without choosing replacements.

    Empty case keys remain present. The CSV report describes this stage's decisions,
    before any later geography filtering. None disables evaluation and reporting.
    Pass a run-local evaluation_cache to reuse results for the tier CSV.

    Compare each selected series using High > Medium > Low > Not evaluated.
    A case is kept if any series passes; only passing series survive. A case
    arriving empty has reason no_selected_series and case decision excluded,
    but contributes to empty_cases rather than newly excluded_cases in the
    console summary. report_output_path, when supplied, receives CSV content.
    """
    minimal_tier = normalize_minimal_tier(minimal_tier)
    if minimal_tier is None:
        return {case_id: [Path(path) for path in paths] for case_id, paths in mapping.items()}

    evaluations = evaluation_cache if evaluation_cache is not None else {}
    evaluate_mapping_tiers(mapping, evaluations, max_workers, show_progress)
    filtered, studies = {}, {}
    tier_counts = Counter()
    summary = {
        "input_cases": len(mapping), "kept_cases": 0, "excluded_cases": 0,
        "empty_cases": 0, "input_series": 0, "kept_series": 0, "excluded_series": 0,
    }
    for case_id, series_paths in mapping.items():
        retained, decisions = [], []
        for series_path in series_paths:
            path = Path(series_path)
            details = evaluations[path]
            tier = details["tier_rank"]
            passes = TIER_RANKS[tier] >= TIER_RANKS[minimal_tier]
            if passes:
                retained.append(path)
            tier_counts[tier] += 1
            decisions.append({
                "series_path": str(path), **details,
                "decision": "kept" if passes else "excluded",
                "reason": "meets_minimal_tier" if passes else "below_minimal_tier",
            })
        filtered[case_id] = retained
        reason = (
            "no_selected_series" if not series_paths
            else "meets_minimal_tier" if retained else "below_minimal_tier"
        )
        studies[case_id] = {
            "decision": "kept" if retained else "excluded", "reason": reason,
            "input_series_count": len(series_paths), "output_series_count": len(retained),
            "series": decisions,
        }
        summary["kept_cases" if retained else "excluded_cases" if series_paths else "empty_cases"] += 1
        summary["input_series"] += len(series_paths)
        summary["kept_series"] += len(retained)
        summary["excluded_series"] += len(series_paths) - len(retained)

    print(
        f"Minimum tier ({minimal_tier}): {summary['kept_cases']} cases kept, "
        f"{summary['excluded_cases']} cases excluded, {summary['empty_cases']} already empty; "
        f"{summary['excluded_series']} series below threshold."
    )
    if report_output_path is not None:
        write_tier_filter_report({
            "minimal_tier": minimal_tier, "summary": summary,
            "series_counts_by_tier": {tier: tier_counts[tier] for tier in TIER_RANKS},
            "studies": studies,
        }, report_output_path)
    return filtered


def evaluate_series_details(series_path: str | Path) -> dict[str, str]:
    """Return the final tier and grouped reasons for a single-frame CT series.

    The first readable header supplies acquisition attributes. All slice headers
    supply position evidence; incomplete evidence cannot certify High/Medium.
    Confirmed exclusions take precedence over missing evidence.
    """
    folder = resolve_series_folder(series_path)
    if folder is None:
        return _summarize({
            "DICOM metadata": Evaluation(NOT_EVALUATED, "Selected series folder is missing"),
        })
    try:
        files = sorted(path for path in folder.iterdir()
                       if path.is_file() and is_dicom_file(path.name))
    except OSError as error:
        return _summarize({
            "DICOM metadata": Evaluation(NOT_EVALUATED, f"Cannot list selected series folder: {error}"),
        })
    if not files:
        return _summarize({
            "DICOM metadata": Evaluation(NOT_EVALUATED, "Selected series contains no DICOM files"),
        })
    headers = []
    for path in files:
        try:
            headers.append(pydicom.dcmread(
                path, stop_before_pixels=True, force=True, specific_tags=HEADER_TAGS,
            ))
        except Exception:
            continue
    if not headers:
        return _summarize({
            "DICOM metadata": Evaluation(NOT_EVALUATED, "No readable DICOM headers in selected series"),
        })

    header = headers[0]
    thickness = _number(header.get("SliceThickness"))
    spacing = _numbers(header.get("PixelSpacing"))
    rows, columns = (_number(header.get(tag)) for tag in ("Rows", "Columns"))
    pet_text = " ".join(str(header.get(tag, "")) for tag in (
        "ImageType", "StudyDescription", "SeriesDescription", "ManufacturerModelName", "Modality",
    ))
    pet_ct = bool(re.search(r"\bpet\s*(?:/|-)?\s*ct\b|\bpetct\b|\bpet\b", pet_text, re.IGNORECASE))
    evaluations = {
        "Slice Thickness": _numeric_tier(thickness, 3, high_maximum=1, unit=" mm"),
        "Pixel Spacing": _pixel_spacing_tier(spacing),
        "Field of View": _numeric_tier(_fov(header, spacing, rows, columns), 500, unit=" mm"),
        "kVp": _numeric_tier(_number(header.get("KVP")), 150, minimum=100),
        "Pitch": _numeric_tier(_number(header.get("SpiralPitchFactor")), 1.5),
        "Patient Position": _text_tier(header.get("PatientPosition"), {"HFS", "FFS"}),
        "Image Orientation": _orientation_tier(_numbers(header.get("ImageOrientationPatient"))),
        "Spacing between Slices / Overlap": _interval_tier(headers, len(files), thickness),
        "Image Size (Matrix)": _matrix_tier(rows, columns),
        "Contrast Agent": _contrast_tier(header),
        "PET/CT Restriction": (
            Evaluation(LOW, f"PET/CT indicator found in metadata: {pet_text}")
            if pet_ct else Evaluation(HIGH)
        ),
        "Number of Images": _numeric_tier(len(files), 1200),
        "Modality": _text_tier(header.get("Modality"), {"CT"}),
        "DICOM headers": (
            Evaluation(NOT_EVALUATED, f"Only {len(headers)} of {len(files)} DICOM headers are readable")
            if len(headers) != len(files) else Evaluation(HIGH)
        ),
    }
    return _summarize(evaluations)


def write_series_tier_csv(
    mapping: dict[str, list[str | Path]], output_path: str | Path,
    *,
    max_workers: int | None = None,
    show_progress: bool = True,
    evaluation_cache: dict[Path, dict[str, str]] | None = None,
    metadata_folder: str | Path | None = None,
) -> None:
    """Write sorted tier rows, reusing evaluation_cache from this run if supplied.

    When metadata_folder is supplied, refresh shared metadata and match geography
    by case ID. Missing or ambiguous state/ZIP values are blank; ZIPs retain their
    normalized three-digit prefixes. Without metadata, geography columns are blank.
    """
    metadata = collate_metadata(metadata_folder)[0] if metadata_folder is not None else {}
    selections = []
    for case_id, series_paths in mapping.items():
        for series_path in series_paths:
            path = Path(series_path)
            series_id = path.parent.name if path.name.lower() == "instances" else path.name
            selections.append((case_id, series_id, path))
    output_path = Path(output_path)
    if show_progress:
        print(f"Writing tier CSV: {len(selections)} series -> {output_path}", flush=True)
    evaluations = evaluation_cache if evaluation_cache is not None else {}
    evaluate_mapping_tiers(mapping, evaluations, max_workers, show_progress)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for case_id, series_id, path in sorted(selections):
            entry = metadata.get(case_id, {})
            writer.writerow({"case_id": case_id, "chosen_series_id": series_id,
                             **evaluations[path], "state": entry.get("state") or "",
                             "zipcode": entry.get("first_3_digits_zip_code") or ""})
