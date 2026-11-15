"""Dataset discovery and end-to-end lesion-overlap orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .google_workflow import (
    _build_review_row_with_case_link,
    _build_uploaded_overlap_case,
    _review_row_key,
    _sync_local_file_to_google_drive,
    build_case_annotator_lookup,
    build_google_services,
    build_review_row,
    download_sheet_csv,
    find_existing_review_keys,
    get_cases_with_nodules_consensus,
    get_review_sheet_context,
    insert_review_rows,
)
from .definitions import (
    ANNOTATOR_SOURCE_URL,
    DEFAULT_FILTER_CONNECTIVITY,
    DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    DATASET_ROOT_NAMES,
    GOOGLE_DRIVE_FOLDER_ID,
    GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER,
    GOOGLE_SHEETS_REVIEW_ROW_COLOR_HEX,
    GOOGLE_SHEETS_SPREADSHEET_ID,
    SEGMENTATION_TYPE,
    OverlapBuildRunStats,
    PendingReviewRow,
    ReviewSheetContext,
    UploadedOverlapCase,
)
from .overlap import build_overlap_segmentation


def _print_overlap_build_run_summary(stats: OverlapBuildRunStats) -> None:
    print(
        "Overlap build summary: requested={requested}, built={built}, uploaded={uploaded}, "
        "existing_overlap_skipped={existing}, missing_case_dirs={missing}, "
        "invalid_annotator_file_count={invalid}, build_failed={build_failed}, upload_failed={upload_failed}, "
        "missing_ct={missing_ct}, multiple_case_matches={multiple}, blank_case_ids={blank}.".format(
            requested=stats.requested_cases,
            built=stats.built,
            uploaded=stats.uploaded,
            existing=stats.existing_overlap_skipped,
            missing=stats.missing_case_dirs,
            invalid=stats.invalid_annotator_file_count,
            build_failed=stats.build_failed,
            upload_failed=stats.upload_failed,
            missing_ct=stats.missing_ct,
            multiple=stats.multiple_case_matches,
            blank=stats.blank_case_ids,
        )
    )
    print(
        "Review row summary: prepared={prepared}, inserted={inserted}, "
        "existing_skipped={existing}, duplicate_skipped={duplicate}.".format(
            prepared=stats.review_rows_prepared,
            inserted=stats.review_rows_inserted,
            existing=stats.review_rows_existing_skipped,
            duplicate=stats.review_rows_duplicate_skipped,
        )
    )


def _index_case_dirs(dataset_roots: Iterable[str | Path]) -> dict[str, list[Path]]:
    case_map: dict[str, list[Path]] = {}
    for root in dataset_roots:
        root_path = Path(root)
        if not root_path.exists():
            print(f"Warning: dataset root not found: {root_path}")
            continue
        for batch_dir in sorted(path for path in root_path.iterdir() if path.is_dir()):
            for case_dir in sorted(
                path for path in batch_dir.iterdir() if path.is_dir()
            ):
                case_map.setdefault(case_dir.name, []).append(case_dir)
    return case_map


def _find_case_ct_nifti(case_dir: Path) -> Path | None:
    for name in ("CT.nii.gz", "CT.nii", "ct.nii.gz", "ct.nii"):
        candidate = case_dir / name
        if candidate.exists():
            return candidate

    nii_candidates = sorted(path for path in case_dir.glob("*.nii*") if path.is_file())
    for path in nii_candidates:
        lower = path.name.lower()
        if lower.startswith("ct.") and "seg" not in lower:
            return path
    for path in nii_candidates:
        lower = path.name.lower()
        if "ct" in lower and "seg" not in lower:
            return path
    return None


def build_overlap_for_cases(
    dataset_roots: Iterable[str | Path],
    cases: Iterable[str],
    *,
    overwrite: bool = False,
    filter_min_major_axis_mm: float = DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    filter_min_minor_axis_mm: float = DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    filter_minor_axis_volume_override_mm3: float = DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    filter_connectivity: int = DEFAULT_FILTER_CONNECTIVITY,
    debug_component_measurements: bool = False,
    upload_to_google_drive: bool = False,
    google_drive_dry_run: bool = False,
) -> None:
    """Generate selected case overlaps and optionally publish them for review.

    The public entrypoint retains its historical signature. The internal runner
    accepts a source-sheet snapshot so `main()` does not download the same CSV
    twice during a successful run.
    """

    _build_overlap_for_cases(
        dataset_roots,
        cases,
        overwrite=overwrite,
        filter_min_major_axis_mm=filter_min_major_axis_mm,
        filter_min_minor_axis_mm=filter_min_minor_axis_mm,
        filter_minor_axis_volume_override_mm3=filter_minor_axis_volume_override_mm3,
        filter_connectivity=filter_connectivity,
        debug_component_measurements=debug_component_measurements,
        upload_to_google_drive=upload_to_google_drive,
        google_drive_dry_run=google_drive_dry_run,
        source_csv_text=None,
    )


def _build_overlap_for_cases(
    dataset_roots: Iterable[str | Path],
    cases: Iterable[str],
    *,
    overwrite: bool,
    filter_min_major_axis_mm: float,
    filter_min_minor_axis_mm: float,
    filter_minor_axis_volume_override_mm3: float,
    filter_connectivity: int,
    debug_component_measurements: bool,
    upload_to_google_drive: bool,
    google_drive_dry_run: bool,
    source_csv_text: str | None,
) -> None:
    """Internal batch runner that may reuse an already downloaded CSV snapshot."""

    case_dirs = _index_case_dirs(dataset_roots)
    drive_service = None
    sheets_service = None
    review_context: ReviewSheetContext | None = None
    case_annotator_lookup: dict[str, str] = {}
    existing_review_keys: set[tuple[str, str, str]] = set()
    uploaded_overlap_cases: list[UploadedOverlapCase] = []
    drive_folder_cache: dict[tuple[str, str], str] = {}
    case_folder_links: dict[Path, str] = {}
    cases = list(cases)
    run_stats = OverlapBuildRunStats(requested_cases=len(cases))

    if upload_to_google_drive:
        print("\nAuthenticating with Google Drive and Google Sheets...")
        try:
            drive_service, sheets_service = build_google_services()
        except Exception as exc:
            if not google_drive_dry_run:
                raise RuntimeError(
                    f"Failed to initialize Google Drive/Sheets clients: {exc}"
                ) from exc
            print(f"Warning: failed to initialize Google Drive/Sheets clients: {exc}")
            print("Dry-run upload preview will continue without live Google services.")
            drive_service = object()
        else:
            suffix = " (DRY RUN - read-only)" if google_drive_dry_run else ""
            print(f"Google Drive and Sheets authentication successful{suffix}")

        try:
            annotator_csv_text = source_csv_text or download_sheet_csv(
                ANNOTATOR_SOURCE_URL
            )
            case_annotator_lookup = build_case_annotator_lookup(annotator_csv_text)
            print(
                "Loaded {} case-to-annotator mapping(s) from the source sheet.".format(
                    len(case_annotator_lookup)
                )
            )
        except Exception as exc:
            if not google_drive_dry_run:
                raise RuntimeError(
                    f"Failed to load annotator source sheet: {exc}"
                ) from exc
            print(f"Warning: failed to load annotator source sheet: {exc}")
            print("Dry-run review-row preview will continue without annotator names.")

        if sheets_service is not None:
            try:
                review_context = get_review_sheet_context(sheets_service)
                existing_review_keys = find_existing_review_keys(review_context)
                print(
                    "Review sheet target: spreadsheet={spreadsheet}, worksheet='{title}' "
                    "(id={worksheet_id}), insert_row={insert_row}".format(
                        spreadsheet=GOOGLE_SHEETS_SPREADSHEET_ID,
                        title=review_context.worksheet_title,
                        worksheet_id=review_context.worksheet_id,
                        insert_row=GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER,
                    )
                )
                print(f"Existing review row keys in sheet: {len(existing_review_keys)}")
            except Exception as exc:
                if not google_drive_dry_run:
                    raise RuntimeError(
                        f"Failed to initialize review sheet context: {exc}"
                    ) from exc
                print(f"Warning: failed to initialize review sheet context: {exc}")
                print(
                    "Dry-run review-row preview will continue without duplicate checks."
                )

    for case_id in cases:
        case_key = str(case_id).strip()
        if not case_key:
            run_stats.blank_case_ids += 1
            continue

        matches = case_dirs.get(case_key, [])
        if not matches:
            run_stats.missing_case_dirs += 1
            continue

        if len(matches) > 1:
            run_stats.multiple_case_matches += 1
            matches = sorted(matches)
            print(
                "Warning: case {case} found in multiple locations; using first: {path}".format(
                    case=case_key,
                    path=matches[0],
                )
            )

        case_dir = matches[0]
        excluded_overlap_names = {
            "lesions_overlap.seg.nrrd",
            "lesions_overlap_orig.seg.nrrd",
            "lesions_overlap_cap_by_consensus.seg.nrrd"
        }
        seg_paths = sorted(
            path
            for path in case_dir.glob("*.seg.nrrd")
            if path.name.lower() not in excluded_overlap_names
        )

        if len(seg_paths) != 3:
            run_stats.invalid_annotator_file_count += 1
            print(
                "Warning: case {case} in {path} has {count} .seg.nrrd files (expected 3). Skipping.".format(
                    case=case_key,
                    path=case_dir,
                    count=len(seg_paths),
                )
            )
            continue

        output_path = case_dir / "lesions_overlap.seg.nrrd"
        if output_path.exists() and not overwrite:
            run_stats.existing_overlap_skipped += 1
            continue

        ct_path = _find_case_ct_nifti(case_dir)
        if ct_path is None:
            run_stats.missing_ct += 1
            print(
                f"Warning: case {case_key} has no CT NIfTI in {case_dir}; output may remain cropped."
            )

        try:
            build_overlap_segmentation(
                seg_paths,
                output_path,
                filter_min_major_axis_mm=filter_min_major_axis_mm,
                filter_min_minor_axis_mm=filter_min_minor_axis_mm,
                filter_minor_axis_volume_override_mm3=filter_minor_axis_volume_override_mm3,
                filter_connectivity=filter_connectivity,
                debug_component_measurements=debug_component_measurements,
                ct_nifti_path=ct_path,
            )
        except Exception as exc:
            run_stats.build_failed += 1
            print(f"Warning: case {case_key} failed to build overlap: {exc}")
            continue
        run_stats.built += 1

        if drive_service is None:
            continue

        try:
            print(f"Uploading overlap for case {case_key} to Google Drive...")
            _, case_folder_id = _sync_local_file_to_google_drive(
                drive_service,
                output_path,
                root_folder_id=GOOGLE_DRIVE_FOLDER_ID,
                dry_run=google_drive_dry_run,
                dataset_root_names=DATASET_ROOT_NAMES,
                root_name_map=None,
                folder_cache=drive_folder_cache,
            )
            if case_folder_id is not None:
                case_folder_links[case_dir] = (
                    f"https://drive.google.com/drive/folders/{case_folder_id}"
                )
        except Exception as exc:
            run_stats.upload_failed += 1
            print(f"Warning: case {case_key} failed to upload overlap: {exc}")
            continue
        run_stats.uploaded += 1
        print(f"Upload complete for case {case_key}; queueing its review row.")
        review_case = _build_uploaded_overlap_case(
            case_key, case_dir, case_annotator_lookup
        )
        uploaded_overlap_cases.append(review_case)

    if not upload_to_google_drive or not uploaded_overlap_cases:
        _print_overlap_build_run_summary(run_stats)
        return

    if review_context is None:
        if google_drive_dry_run:
            for case in uploaded_overlap_cases:
                print(
                    "[DRY RUN] Would insert review row for case {case_id} | Medtronic {medtronic} | annotator {annotator}".format(
                        case_id=case.case_id,
                        medtronic=case.medtronic_number,
                        annotator=case.annotator_name or "(blank)",
                    )
                )
                run_stats.review_rows_prepared += 1
        _print_overlap_build_run_summary(run_stats)
        return

    rows_to_insert: list[PendingReviewRow] = []
    pending_review_keys: set[tuple[str, str, str]] = set()
    print(
        f"Preparing review rows for {len(uploaded_overlap_cases)} uploaded case(s)..."
    )
    for case in uploaded_overlap_cases:
        review_key = _review_row_key(
            case.case_id, SEGMENTATION_TYPE, case.annotator_name
        )
        if review_key in existing_review_keys:
            run_stats.review_rows_existing_skipped += 1
            print(
                f"Skipping review row for case {case.case_id}: row already exists in sheet."
            )
            continue
        if review_key in pending_review_keys:
            run_stats.review_rows_duplicate_skipped += 1
            print(
                f"Skipping review row for case {case.case_id}: duplicate within current run."
            )
            continue

        pending_review_keys.add(review_key)
        case_folder_link = case_folder_links.get(case.case_dir)
        if case_folder_link is None:
            pending_row = build_review_row(case, review_context, drive_service)
        else:
            pending_row = _build_review_row_with_case_link(
                case,
                review_context,
                case_folder_link,
            )
        rows_to_insert.append(pending_row)
        run_stats.review_rows_prepared += 1
        print(
            "Prepared review row for case {case_id} | Medtronic {medtronic} | annotator {annotator}".format(
                case_id=case.case_id,
                medtronic=case.medtronic_number,
                annotator=case.annotator_name or "(blank)",
            )
        )

    if not rows_to_insert:
        print("No new review rows need to be inserted.")
        _print_overlap_build_run_summary(run_stats)
        return

    action = "[DRY RUN] Would insert" if google_drive_dry_run else "Inserting"
    print(
        f"{action} {len(rows_to_insert)} review row(s) at row "
        f"{GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER} with background {GOOGLE_SHEETS_REVIEW_ROW_COLOR_HEX}."
    )
    if google_drive_dry_run:
        _print_overlap_build_run_summary(run_stats)
        return

    try:
        insert_review_rows(sheets_service, review_context, rows_to_insert)
    except Exception as exc:
        print(f"Error: Google Sheets review-row insertion failed: {exc}")
        raise
    run_stats.review_rows_inserted = len(rows_to_insert)
    print("Review row insertion complete.")
    _print_overlap_build_run_summary(run_stats)


def main() -> None:
    """Run the configured consensus-case overlap and publication workflow."""

    csv_text = download_sheet_csv(ANNOTATOR_SOURCE_URL)
    cases = get_cases_with_nodules_consensus(csv_text)

    dataset_roots = [
        r"/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii",
        r"/NAS/Medical/Lungs/Medtronic/lung_seg/medtronic_test_cases",
    ]
    overwrite_existing = False
    upload_overlap_to_google_drive = True
    google_drive_dry_run = False

    _build_overlap_for_cases(
        dataset_roots,
        cases,
        overwrite=overwrite_existing,
        filter_min_major_axis_mm=DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
        filter_min_minor_axis_mm=DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
        filter_minor_axis_volume_override_mm3=DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
        filter_connectivity=DEFAULT_FILTER_CONNECTIVITY,
        debug_component_measurements=False,
        upload_to_google_drive=upload_overlap_to_google_drive,
        google_drive_dry_run=google_drive_dry_run,
        source_csv_text=csv_text or None,
    )


__all__ = [
    "_print_overlap_build_run_summary",
    "_index_case_dirs",
    "_find_case_ct_nifti",
    "_build_overlap_for_cases",
    "build_overlap_for_cases",
    "main",
]
