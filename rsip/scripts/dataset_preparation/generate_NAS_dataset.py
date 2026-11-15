"""NAS Dataset Generation Module.

This module provides utilities for converting DICOM CT series to normalized
NIfTI format suitable for deep learning pipelines. The conversion includes
several preprocessing steps to ensure consistent data quality.

Key processing steps:
    1. DICOM to NIfTI conversion using medio library
    2. Intensity normalization based on percentile mapping
    3. FOV (Field of View) cleaning to remove scanner padding artifacts
    4. Clipping extreme values to valid HU range

Normalization Details:
    - Computes 5th and 95th percentiles from central cylindrical region
    - Maps percentiles to reference values (-1023 for p5, 135 for p95)
    - Excludes values outside [-1500, 1500] HU from percentile calculation

FOV Cleaning:
    - Identifies valid HU regions (-1500 to 3000)
    - Applies morphological closing to fill gaps
    - Keeps largest connected component per slice
    - Replaces padding with air value (-1000 HU)

Example:
    >>> from generate_NAS_dataset import process_dicom_folders
    >>> process_dicom_folders(
    ...     root_dir="/raw/dicoms",
    ...     out_dir="/processed/nifti",
    ...     dicom_folders=["series1", "series2"],
    ...     max_workers=8,
    ... )
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

import medio
import numpy as np
from skimage import morphology, measure

from rsip.scripts.dataset_preparation.common import (
    HU_MIN_VALID,
    HU_MAX_VALID,
    HU_AIR,
    HU_MIN_CLIP,
    HU_IGNORE_MIN,
    HU_IGNORE_MAX,
    REF_P5_HU,
    REF_P95_HU,
    get_max_workers,
    load_json_mapping,
    resolve_series_folder,
)

# Morphological structuring element radius for FOV cleaning
FOV_CLOSING_RADIUS = 15

CASE_SERIES_MAPPING_PATHS = {
    target: Path("/NAS/Medical/Lungs/Medtronic/lung_seg/metadatas")
    / f"metadatas_{target}" / f"case_series_mapping_{target}.json"
    for target in ("gradient", "segmed")
}


def clean_case_series_choices(mapping: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Extract one numeric series UID per case from IDs or either raw layout.

    Empty, malformed, mismatched-case and ambiguous entries are reported in the
    second result. Duplicate representations of the same series are accepted.
    """
    choices = {}
    skipped = {}
    uid_pattern = r"[0-9]+(?:\.[0-9]+)+"
    for case_id, values in mapping.items():
        if not isinstance(case_id, str) or not re.fullmatch(uid_pattern, case_id):
            skipped[case_id] = "invalid case UID"
            continue
        if values is None or values == "" or values == [] or values == ():
            skipped[case_id] = "empty choice"
            continue
        candidates = values if isinstance(values, (list, tuple)) else [values]
        series_ids = set()
        for value in candidates:
            if not isinstance(value, (str, Path)):
                skipped[case_id] = "invalid series choice"
                break
            parts = str(value).strip().replace("\\", "/").rstrip("/").split("/")
            if parts[-1].lower() == "instances":
                parts = parts[:-1]
            if not parts or not re.fullmatch(uid_pattern, parts[-1]):
                skipped[case_id] = "invalid series UID"
                break
            if len(parts) > 1:
                path_case = parts[-3] if parts[-2].lower() == "series" and len(parts) >= 3 else parts[-2]
                if path_case != case_id:
                    skipped[case_id] = "series path does not match case UID"
                    break
            series_ids.add(parts[-1])
        if case_id in skipped:
            continue
        if len(series_ids) != 1:
            skipped[case_id] = "multiple distinct selected series"
            continue
        choices[case_id] = next(iter(series_ids))
    return choices, skipped


def merge_case_series_choices(mapping: dict, mapping_path: str | Path) -> dict:
    """Add clean missing choices, preserving existing entries and saving a backup.

    This helper also supports backfilling selections without converting scans.
    The destination must already exist and contain string-to-string entries.
    """
    mapping_path = Path(mapping_path)
    original = mapping_path.read_bytes()
    existing = json.loads(original)
    if not isinstance(existing, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in existing.items()
    ):
        raise ValueError(f"Expected case UID to series UID strings in {mapping_path}")
    choices, skipped = clean_case_series_choices(mapping)
    conflicts = {
        case_id: {"existing": existing[case_id], "selected": series_id}
        for case_id, series_id in choices.items()
        if case_id in existing and existing[case_id] != series_id
    }
    additions = {key: value for key, value in choices.items() if key not in existing}
    report = {
        "added": len(additions),
        "unchanged": sum(existing.get(key) == value for key, value in choices.items()),
        "skipped": len(skipped), "conflicts": len(conflicts),
        "skipped_cases": skipped, "conflicting_cases": conflicts, "backup_path": None,
    }
    if additions:
        merged = {**existing, **additions}
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=mapping_path.parent,
                prefix=f".{mapping_path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                os.fchmod(handle.fileno(), stat.S_IMODE(mapping_path.stat().st_mode))
                json.dump(merged, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            if mapping_path.read_bytes() != original:
                raise RuntimeError(f"Mapping changed during update: {mapping_path}")
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup_path = mapping_path.with_name(f"{mapping_path.name}.bak.{timestamp}")
            shutil.copy2(mapping_path, backup_path)
            if backup_path.read_bytes() != original:
                raise RuntimeError(f"Mapping changed while backing up: {mapping_path}")
            os.replace(temporary_path, mapping_path)
            report["backup_path"] = str(backup_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    print(
        f"Mapping {mapping_path}: added={report['added']}, unchanged={report['unchanged']}, "
        f"skipped={report['skipped']}, conflicts={report['conflicts']}"
    )
    for case_id, reason in skipped.items():
        if reason != "empty choice":
            print(f"Mapping skipped {case_id}: {reason}")
    for case_id, values in conflicts.items():
        print(f"Mapping conflict {case_id}: keeping {values['existing']}; selected {values['selected']}")
    return report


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
    if discovered_dataset_name is not None:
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


def _resolve_case_output_dir(root_dir: Path, out_dir: Path, dicom_folder: Path) -> Path:
    """Determine the output directory for a converted case.

    Parses the DICOM folder path to extract the dataset name and study UID,
    then constructs an output path as out_dir/dataset_name/study_uid.

    Args:
        root_dir: Root directory of the raw DICOM dataset.
        out_dir: Target output directory for converted files.
        dicom_folder: Path to the DICOM series folder being converted.

    Returns:
        Path object representing the case output directory.
    """
    root_dir = Path(root_dir)
    out_dir = Path(out_dir)
    dicom_folder = Path(dicom_folder)

    try:
        relative_parts = dicom_folder.relative_to(root_dir).parts
    except ValueError:
        relative_parts = dicom_folder.parts

    top_folder = root_dir.name
    if relative_parts:
        first = relative_parts[0]
        if first.lower() not in {"dicomweb", "studies", "series", "instances"}:
            top_folder = first

    study_uid = None
    lowered = [part.lower() for part in relative_parts]
    if "studies" in lowered:
        idx = lowered.index("studies")
        if idx + 1 < len(relative_parts):
            study_uid = relative_parts[idx + 1]

    if study_uid is None and "series" in lowered:
        idx = lowered.index("series")
        if idx - 1 >= 0:
            study_uid = relative_parts[idx - 1]

    has_layout_labels = any(
        part in {"dicomweb", "studies", "series"}
        for part in lowered
    )
    if study_uid is None and not has_layout_labels:
        if dicom_folder.name.lower() == "instances" and len(relative_parts) >= 3:
            study_uid = relative_parts[-3]
            top_folder = relative_parts[0] if len(relative_parts) >= 4 else root_dir.name
        elif len(relative_parts) >= 2:
            study_uid = relative_parts[-2]
            top_folder = relative_parts[0] if len(relative_parts) >= 3 else root_dir.name

    if study_uid is None and dicom_folder.name.lower() == "instances":
        study_uid = dicom_folder.parent.parent.name

    if study_uid is None:
        study_uid = dicom_folder.parent.name

    return out_dir / top_folder / study_uid

def process_dicom_folders(
    root_dir: str | Path,
    out_dir: str | Path,
    dicom_folders: list[str | Path],
    max_workers: int | None = None,
    show_progress: bool = True,
    progress_prefix: str = "DICOM convert",
    case_series_mapping_path: str | Path | None = None,
) -> None:
    """Process DICOM folders and convert to normalized NIfTI format.

    Args:
        root_dir: Root directory containing DICOM folders.
        out_dir: Target output directory for NIfTI files.
        dicom_folders: Iterable of series folders to convert.
        max_workers: Number of parallel threads; None or 1 runs sequentially.
        show_progress: Whether to display progress bar.
        progress_prefix: Label prefix for progress bar.
        case_series_mapping_path: Optional existing registry to update after the
            batch. Successful conversions and existing CT outputs are eligible;
            conflicting existing choices and ambiguous selections are preserved.
    """

    root_dir = Path(root_dir)
    out_dir = Path(out_dir)
    dicom_folders = list(dicom_folders)
    selected_series = defaultdict(list)
    completed_cases = set()
    if case_series_mapping_path is not None:
        # Keep all selections, including unsuccessful ones, so multiple selected
        # series for one case cannot become an arbitrary registry choice.
        for folder in dicom_folders:
            case_dir = _resolve_case_output_dir(root_dir, out_dir, Path(folder))
            selected_series[case_dir.name].append(str(folder))

    def _update_mapping():
        if case_series_mapping_path is not None:
            merge_case_series_choices(
                {case_id: selected_series[case_id] for case_id in sorted(completed_cases)},
                case_series_mapping_path,
            )

    def _process_folder(folder):
        folder_path = resolve_series_folder(Path(folder))
        if folder_path is None:
            print(f"Series folder not found: {folder}")
            return
        print(f"Processing folder: {folder_path}")

        output_dir = _resolve_case_output_dir(root_dir, out_dir, folder_path)
        nifti_output_path = output_dir / "CT.nii.gz"

        if nifti_output_path.exists():
            print(f"NIfTI already exists: {nifti_output_path}")
            return output_dir.name

        scan, metadata = medio.read_img(folder_path)
        normalized_scan = normalize_scan_array(scan)

        nifti_output_path.parent.mkdir(parents=True, exist_ok=True)
        medio.save_img(nifti_output_path, normalized_scan, metadata)
        print(f"Saved NIfTI file to: {nifti_output_path}")
        return output_dir.name

    if not dicom_folders:
        return

    total_folders = len(dicom_folders)
    if show_progress:
        _render_progress(progress_prefix, 0, total_folders)

    workers = get_max_workers(max_workers, total_folders)
    
    if workers <= 1:
        completed = 0
        for folder in dicom_folders:
            try:
                case_id = _process_folder(folder)
                if case_id is not None:
                    completed_cases.add(case_id)
            except Exception as exc:
                print(f"Failed converting {folder}: {exc}")
            completed += 1
            if show_progress:
                _render_progress(progress_prefix, completed, total_folders)
        _update_mapping()
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_folder = {
            executor.submit(_process_folder, folder): folder for folder in dicom_folders
        }
        completed = 0
        for future in as_completed(future_to_folder):
            try:
                case_id = future.result()
                if case_id is not None:
                    completed_cases.add(case_id)
            except Exception as exc:
                folder = future_to_folder[future]
                print(f"Failed converting {folder}: {exc}")
            completed += 1
            if show_progress:
                _render_progress(progress_prefix, completed, total_folders)
    _update_mapping()


def extract_cylinder_values(arr: np.ndarray, radius_factor: float = 0.95) -> np.ndarray:
    """Extract values from a cylindrical region centered in a 3D array.

    Creates a circular mask in the XY plane and applies it across all slices
    to extract values within the specified radius from the center.

    Args:
        arr: 3D input array with shape (H, W, D).
        radius_factor: Fraction of min(height, width)/2 to use as radius.

    Returns:
        1D array of values inside the cylindrical region.
    """
    h, w, d = arr.shape
    cy, cx = h // 2, w // 2
    radius = radius_factor * min(h, w) / 2

    y, x, _ = np.mgrid[:h, :w, :d]
    mask = (x - cx)**2 + (y - cy)**2 <= radius**2
    return arr[mask]

def compute_percentiles_from_array(
    data: np.ndarray,
    crop_fraction: float = 0.9,
    exclude_below_above_hu: tuple[float, float] = (HU_IGNORE_MIN, HU_IGNORE_MAX),
) -> tuple[float, float]:
    """Compute 5th and 95th percentiles from central cylindrical region.

    Extracts values from the central cylinder, filters by HU range, and
    computes intensity percentiles for normalization reference.

    Args:
        data: 3D CT volume array.
        crop_fraction: Radius factor for cylindrical extraction.
        exclude_below_above_hu: HU range tuple (min, max) for valid values.

    Returns:
        Tuple of (p5, p95) percentile values.
    """
    cropped = extract_cylinder_values(data, radius_factor=crop_fraction)
    cropped = cropped[
        (cropped > exclude_below_above_hu[0]) & (cropped < exclude_below_above_hu[1])
    ]
    p5 = np.percentile(cropped, 5)
    p95 = np.percentile(cropped, 95)
    return p5, p95


def clean_ct_fov_vectorized(volume: np.ndarray, air_value: float = HU_AIR) -> np.ndarray:
    """Clean CT volume by removing scanner padding artifacts.

    Performs vectorized FOV (Field of View) cleaning:
    1. Creates a mask of plausible HU values (HU_MIN_VALID to HU_MAX_VALID)
    2. Applies morphological closing to fill interior gaps
    3. Keeps the largest connected component per slice as the FOV
    4. Replaces values outside FOV with air_value

    Args:
        volume: 3D CT volume array with shape (Z, H, W).
        air_value: HU value to assign to padding regions.

    Returns:
        Cleaned volume with padding replaced by air_value.
    """
    
    vol = volume.copy()
    
    # ---- Step 1: Build mask of "plausible" HU values for entire 3D volume ----
    valid_mask = (vol > HU_MIN_VALID) & (vol < HU_MAX_VALID)

    # ---- Step 2: Morphological closing to fill interior gaps ----
    r = FOV_CLOSING_RADIUS
    selem = morphology.disk(r)

    valid_closed = np.stack(
        [
            morphology.binary_closing(
                np.pad(valid_mask[z], r, mode="constant", constant_values=False),
                selem,
            )[r:-r, r:-r]
            for z in range(valid_mask.shape[0])
        ]
    )

    # ---- Step 3: Largest connected component per slice (vectorized-ish) ----
    fov_masks = []
    for z in range(valid_closed.shape[0]):
        labels = measure.label(valid_closed[z], connectivity=1)
        if labels.max() == 0:
            # Whole slice valid fallback
            fov_masks.append(np.ones_like(labels, dtype=bool))
            continue
        # Largest CC = slice FOV
        counts = np.bincount(labels.ravel())
        biggest_label = np.argmax(counts[1:]) + 1
        fov_masks.append(labels == biggest_label)

    fov_masks = np.stack(fov_masks)  # shape: (Z, H, W)

    # ---- Step 4: Replace everything outside the circle with air ----
    vol[~fov_masks] = air_value

    return vol

def normalize_scan_array(
    scan: np.ndarray,
    ref_p5: float = REF_P5_HU,
    ref_p95: float = REF_P95_HU,
    crop_fraction: float = 0.9,
    exclude_below_above_hu: tuple[float, float] = (HU_IGNORE_MIN, HU_IGNORE_MAX),
) -> np.ndarray:
    """Normalize CT scan intensities using percentile-based mapping.

    Computes the 5th and 95th percentiles from the central cylinder,
    linearly maps them to reference values, cleans FOV artifacts,
    and clips values below -1023 HU.

    Args:
        scan: Input 3D CT volume array.
        ref_p5: Target value for 5th percentile (default: -1023).
        ref_p95: Target value for 95th percentile (default: 135).
        crop_fraction: Radius factor for percentile computation.
        exclude_below_above_hu: HU range for valid values in percentile calc.

    Returns:
        Normalized and cleaned CT volume.

    Raises:
        ValueError: If percentiles are identical (cannot scale).
    """
    p5, p95 = compute_percentiles_from_array(
        scan,
        crop_fraction=crop_fraction,
        exclude_below_above_hu=exclude_below_above_hu,
    )

    if p95 == p5:
        raise ValueError("Input image percentiles are identical, cannot scale.")

    scale = (ref_p95 - ref_p5) / (p95 - p5)
    mapped = (scan - p5) * scale + ref_p5

    mapped_clean_fov = clean_ct_fov_vectorized(mapped, air_value=HU_AIR)
    mapped_clean_fov[mapped_clean_fov < HU_MIN_CLIP] = HU_MIN_CLIP

    return mapped_clean_fov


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


def load_series_folders_from_json(
    json_path: str | Path,
    root_dir: str | Path | None = None,
) -> list[str]:
    """Load unique series folder paths from a study-to-series mapping JSON.

    Args:
        json_path: Path to the JSON file containing the mapping.
        root_dir: Optional raw DICOM root. When provided, bare series UIDs are
            resolved using the study UID from the mapping, including the Segmed
            raw layout ``root/dataset_name/study_uid/series_uid``.

    Returns:
        List of unique series folder paths.
    """
    mapping = load_json_mapping(json_path)
    raw_root = Path(root_dir) if root_dir is not None else None

    dicom_folders = []
    seen = set()
    dataset_name_cache: dict[str, str | None] = {}
    for study_uid, series_list in mapping.items():
        if not series_list:
            continue
        if isinstance(series_list, (list, tuple)):
            candidates = series_list
        else:
            candidates = [series_list]
        for series_path in candidates:
            resolved_series_path = _resolve_series_path(
                series_path,
                raw_root=raw_root,
                case_id=str(study_uid),
                dataset_name_cache=dataset_name_cache,
            )
            if resolved_series_path is None:
                continue
            resolved_series_text = str(resolved_series_path)
            if resolved_series_text in seen:
                continue
            seen.add(resolved_series_text)
            dicom_folders.append(resolved_series_text)

    return dicom_folders


def main() -> None:
    """Main entry point for batch DICOM-to-NIfTI conversion.

    Loads series folders from a JSON mapping file and converts each
    to normalized NIfTI format using parallel processing.
    """
    # NOTE: Update these paths for your environment
    best_series_json_path = Path(
        "/workspace/debug/best_series_mapping_new_lung_CT_2.0_test_high.json"
    )
    root_dir = "/NAS/Medical/Lungs/Medtronic/lung_seg/raw_data"
    out_dir = "/NAS/Medical/Lungs/Medtronic/lung_seg/medtronic_500_final_test"
    mapping_target = "gradient"  # "gradient", "segmed", or None to disable updates.
    if mapping_target is not None and mapping_target not in CASE_SERIES_MAPPING_PATHS:
        raise ValueError("mapping_target must be 'gradient', 'segmed', or None")
    case_series_mapping_path = CASE_SERIES_MAPPING_PATHS.get(mapping_target)

    dicom_folders = load_series_folders_from_json(best_series_json_path, root_dir=root_dir)
    if not dicom_folders:
        print("No series folders found in mapping.")
        return

    process_dicom_folders(
        root_dir=root_dir,
        out_dir=out_dir,
        dicom_folders=dicom_folders,
        max_workers=9,
        case_series_mapping_path=case_series_mapping_path,
    )


if __name__ == "__main__":
    main()
