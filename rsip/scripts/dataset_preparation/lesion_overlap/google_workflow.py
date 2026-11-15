"""CSV, Google Drive, and Google Sheets integration."""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import time
from pathlib import Path
from typing import Mapping, MutableMapping, Sequence
from urllib import error, parse, request

from .definitions import (
    ANNOTATOR_SOURCE_CASE_HEADER,
    ANNOTATOR_SOURCE_NAME_HEADER,
    DATASET_ROOT_NAMES,
    GOOGLE_API_SCOPES,
    GOOGLE_DRIVE_FOLDER_ID,
    GOOGLE_DRIVE_SCOPES,
    GOOGLE_DRIVE_SERVICE_ACCOUNT_ENV,
    GOOGLE_SHEETS_REVIEW_HEADERS,
    GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER,
    GOOGLE_SHEETS_REVIEW_ROW_COLOR,
    GOOGLE_SHEETS_REVIEW_VERIFY_ATTEMPTS,
    GOOGLE_SHEETS_REVIEW_VERIFY_SLEEP_SECONDS,
    GOOGLE_SHEETS_REVIEW_WORKSHEET_ID,
    GOOGLE_SHEETS_SPREADSHEET_ID,
    SEGMENTATION_TYPE,
    SERVICE_ACCOUNT_FILE,
    GoogleDriveUploadResult,
    PendingReviewRow,
    ReviewSheetContext,
    UploadedOverlapCase,
)


def download_sheet_csv(url: str) -> str:
    """Download and normalize a Google Sheet CSV, returning an empty string on URL errors."""

    normalized_url = normalize_sheet_url(url)
    try:
        with request.urlopen(normalized_url) as response:
            payload = response.read()
    except error.URLError as exc:
        logging.warning(
            "Failed downloading Google Sheet CSV from %s: %s", normalized_url, exc
        )
        return ""

    decoded = _decode_csv_payload(payload)
    return _collapse_multiline_cells(decoded)


def normalize_sheet_url(url: str) -> str:
    """Convert a Google Sheets editing URL to its CSV export endpoint."""

    if "export?format=csv" in url:
        return url

    parsed = parse.urlparse(url)
    if "docs.google.com" not in parsed.netloc:
        return url

    sheet_id, gid = _extract_sheet_identifiers(parsed)
    if sheet_id is None:
        return url

    return (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    )


def _decode_csv_payload(payload: bytes) -> str:
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        return payload.decode("utf-8", errors="ignore")


def _collapse_multiline_cells(csv_text: str) -> str:
    stream = io.StringIO(csv_text)
    reader = csv.reader(stream)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    for row in reader:
        writer.writerow([_flatten_cell(cell) for cell in row])
    return output.getvalue()


def _flatten_cell(cell: str) -> str:
    if "\n" not in cell and "\r" not in cell:
        return cell
    return cell.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ")


def _extract_sheet_identifiers(parsed_url: parse.ParseResult) -> tuple[str | None, str]:
    path_parts = [part for part in parsed_url.path.split("/") if part]
    sheet_id = None
    for index, part in enumerate(path_parts[:-1]):
        if part == "d":
            sheet_id = path_parts[index + 1]
            break

    query = parse.parse_qs(parsed_url.query)
    gid = query.get("gid", ["0"])[0]
    if parsed_url.fragment.startswith("gid="):
        gid = parsed_url.fragment.split("=", 1)[1]
    return sheet_id, gid


def _normalize_csv_header(header: str) -> str:
    text = (header or "").strip().lower()
    text = text.rstrip(":")
    return " ".join(text.split())


def _coerce_csv_bool(value: object) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0", "", "nan", "none", "null", "na", "n/a"}:
        return False
    return False


def get_cases_with_nodules_consensus(csv_text: str) -> list[str]:
    """Return cases marked positive by all three nodule-consensus columns."""

    if not csv_text or not csv_text.strip():
        return []

    stream = io.StringIO(csv_text)
    next(stream, None)
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        return []

    header_lookup = {
        _normalize_csv_header(name): name
        for name in reader.fieldnames
        if name is not None
    }
    required_headers = [f"nas - nodules {index}" for index in (1, 2, 3)]
    missing = [name for name in required_headers if name not in header_lookup]
    if "case" not in header_lookup:
        missing.append("case:")
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    case_header = header_lookup["case"]
    nodule_headers = [header_lookup[name] for name in required_headers]
    cases: list[str] = []
    for row in reader:
        if not row:
            continue
        if all(_coerce_csv_bool(row.get(column)) for column in nodule_headers):
            case_id = (row.get(case_header) or "").strip()
            if case_id:
                cases.append(case_id)
    return cases


def resolve_service_account_file(
    service_account_file: str | Path = SERVICE_ACCOUNT_FILE,
) -> Path:
    """Resolve and validate the configured Google service-account JSON path."""

    env_path = os.environ.get(GOOGLE_DRIVE_SERVICE_ACCOUNT_ENV, "").strip()
    if env_path:
        candidate = Path(os.path.expandvars(os.path.expanduser(env_path)))
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            "Google service account file from "
            f"{GOOGLE_DRIVE_SERVICE_ACCOUNT_ENV} was not found: {candidate}"
        )

    candidate = Path(service_account_file)
    if candidate.is_file():
        return candidate

    raise FileNotFoundError(
        "Google service account file not found. "
        f"Set {GOOGLE_DRIVE_SERVICE_ACCOUNT_ENV} or place the file here: {candidate}"
    )


def _build_service_account_credentials(
    *,
    service_account_file: str | Path = SERVICE_ACCOUNT_FILE,
    scopes: Sequence[str] = GOOGLE_DRIVE_SCOPES,
):
    service_account_path = resolve_service_account_file(service_account_file)
    try:
        from google.oauth2 import service_account
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Google Drive dependencies. Install with "
            "`pip install google-auth google-api-python-client`."
        ) from exc

    return service_account.Credentials.from_service_account_file(
        str(service_account_path),
        scopes=list(scopes),
    )


def build_google_services(
    *,
    service_account_file: str | Path = SERVICE_ACCOUNT_FILE,
    scopes: Sequence[str] = GOOGLE_API_SCOPES,
):
    """Create authenticated Drive and Sheets API clients."""

    try:
        from googleapiclient.discovery import build
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Google API dependencies. Install with "
            "`pip install google-auth google-api-python-client`."
        ) from exc

    credentials = _build_service_account_credentials(
        service_account_file=service_account_file,
        scopes=scopes,
    )
    drive_service = build("drive", "v3", credentials=credentials, cache_discovery=False)
    sheets_service = build(
        "sheets", "v4", credentials=credentials, cache_discovery=False
    )
    return drive_service, sheets_service


def escape_query_value(value: str | None) -> str:
    """Escape a string embedded in a Google Drive query expression."""

    return (value or "").replace("\\", "\\\\").replace("'", "\\'")


def find_folder(service, parent_id: str, folder_name: str) -> str | None:
    """Find a named child folder in Drive, returning its ID when present."""

    escaped_name = escape_query_value(folder_name)
    escaped_parent = escape_query_value(parent_id)
    query = (
        f"name = '{escaped_name}' and '{escaped_parent}' in parents and trashed = false and "
        "mimeType = 'application/vnd.google-apps.folder'"
    )

    response = (
        service.files()
        .list(
            q=query,
            spaces="drive",
            fields="files(id,name)",
            pageSize=1,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        )
        .execute()
    )
    files = response.get("files", [])
    return files[0]["id"] if files else None


def create_folder(service, parent_id: str, folder_name: str) -> str:
    """Create a Drive child folder and return its ID."""

    metadata = {
        "name": folder_name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    created = (
        service.files()
        .create(
            body=metadata,
            fields="id",
            supportsAllDrives=True,
        )
        .execute()
    )
    return created["id"]


def get_or_create_folder(
    service, parent_id: str, folder_name: str, *, dry_run: bool = False
) -> str:
    """Resolve a Drive child folder or create it when absent."""

    if dry_run:
        print(f"  [DRY RUN] Would check/create folder: {folder_name}")
        return f"dry-run-folder-{folder_name}"

    folder_id = find_folder(service, parent_id, folder_name)
    if folder_id:
        print(f"  Found existing folder: {folder_name}")
        return folder_id

    print(f"  Creating folder: {folder_name}")
    return create_folder(service, parent_id, folder_name)


def ensure_folder_path(
    service,
    root_folder_id: str,
    folder_parts: Sequence[str],
    *,
    dry_run: bool = False,
) -> str:
    """Resolve or create a Drive folder chain."""

    return _ensure_folder_path(
        service,
        root_folder_id,
        folder_parts,
        dry_run=dry_run,
        folder_cache=None,
    )


def _ensure_folder_path(
    service,
    root_folder_id: str,
    folder_parts: Sequence[str],
    *,
    dry_run: bool,
    folder_cache: MutableMapping[tuple[str, str], str] | None,
) -> str:
    """Resolve a folder chain, optionally reusing IDs within one batch run."""

    parent_id = root_folder_id
    for folder_name in folder_parts:
        cache_key = (parent_id, folder_name)
        cached_id = folder_cache.get(cache_key) if folder_cache is not None else None
        if cached_id is not None:
            print(f"  Found existing folder: {folder_name}")
            parent_id = cached_id
            continue
        child_id = get_or_create_folder(
            service, parent_id, folder_name, dry_run=dry_run
        )
        if folder_cache is not None and not dry_run:
            folder_cache[cache_key] = child_id
        parent_id = child_id
    return parent_id


def find_file(service, parent_id: str, file_name: str) -> str | None:
    """Find a named non-folder Drive child and return its ID."""

    escaped_name = escape_query_value(file_name)
    escaped_parent = escape_query_value(parent_id)
    query = (
        f"name = '{escaped_name}' and '{escaped_parent}' in parents and trashed = false and "
        "mimeType != 'application/vnd.google-apps.folder'"
    )

    response = (
        service.files()
        .list(
            q=query,
            spaces="drive",
            fields="files(id,name)",
            pageSize=1,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        )
        .execute()
    )
    files = response.get("files", [])
    return files[0]["id"] if files else None


def upload_or_update_file(
    service,
    parent_id: str,
    file_name: str,
    local_file_path: str | Path,
    *,
    dry_run: bool = False,
) -> str:
    """Create or update one Drive file and return the performed action."""

    local_path = Path(local_file_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"Local file not found: {local_path}")

    if dry_run:
        file_size = local_path.stat().st_size
        print(f"  [DRY RUN] Would check for existing file: {file_name}")
        print(f"  [DRY RUN] Would upload file from: {local_path}")
        print(
            f"  [DRY RUN] File size: {file_size:,} bytes ({file_size / 1024 / 1024:.2f} MB)"
        )
        print("  [DRY RUN] Would upload/update file successfully")
        return "dry-run"

    try:
        from googleapiclient.http import MediaFileUpload
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Google Drive dependencies. Install with "
            "`pip install google-auth google-api-python-client`."
        ) from exc

    existing_file_id = find_file(service, parent_id, file_name)
    media = MediaFileUpload(str(local_path), resumable=True)
    if existing_file_id:
        print(f"  Updating existing file: {file_name}")
        service.files().update(
            fileId=existing_file_id,
            media_body=media,
            supportsAllDrives=True,
        ).execute()
        print("  File updated successfully")
        return "updated"

    print(f"  Creating new file: {file_name}")
    metadata = {"name": file_name, "parents": [parent_id]}
    service.files().create(
        body=metadata,
        media_body=media,
        supportsAllDrives=True,
    ).execute()
    print("  File created successfully")
    return "created"


def extract_drive_folder_parts(
    local_file_path: str | Path,
    *,
    dataset_root_names: Sequence[str] = DATASET_ROOT_NAMES,
    root_name_map: Mapping[str, str] | None = None,
) -> tuple[list[str], str]:
    """Map a local dataset file to Drive folder components and file name."""

    path = Path(local_file_path)
    normalized_root_map = {
        str(local_root).lower(): str(drive_root)
        for local_root, drive_root in (root_name_map or {}).items()
    }
    allowed_roots = {root_name.lower() for root_name in dataset_root_names}
    allowed_roots.update(normalized_root_map)
    allowed_roots.update(
        drive_root.lower() for drive_root in normalized_root_map.values()
    )

    for index, part in enumerate(path.parts[:-1]):
        part_key = part.lower()
        if part_key in allowed_roots:
            drive_root_name = normalized_root_map.get(part_key, part)
            return [drive_root_name, *path.parts[index + 1 : -1]], path.name

    expected_roots = ", ".join(dataset_root_names)
    raise ValueError(f"Expected path under one of [{expected_roots}]: {path}")


def sync_local_file_to_google_drive(
    service,
    local_file_path: str | Path,
    *,
    root_folder_id: str = GOOGLE_DRIVE_FOLDER_ID,
    dry_run: bool = False,
    dataset_root_names: Sequence[str] = DATASET_ROOT_NAMES,
    root_name_map: Mapping[str, str] | None = None,
) -> GoogleDriveUploadResult:
    """Mirror a local dataset-relative file path into the configured Drive root."""

    result, _ = _sync_local_file_to_google_drive(
        service,
        local_file_path,
        root_folder_id=root_folder_id,
        dry_run=dry_run,
        dataset_root_names=dataset_root_names,
        root_name_map=root_name_map,
        folder_cache=None,
    )
    return result


def _sync_local_file_to_google_drive(
    service,
    local_file_path: str | Path,
    *,
    root_folder_id: str,
    dry_run: bool,
    dataset_root_names: Sequence[str],
    root_name_map: Mapping[str, str] | None,
    folder_cache: MutableMapping[tuple[str, str], str] | None,
) -> tuple[GoogleDriveUploadResult, str | None]:
    """Internal upload variant that also returns the resolved parent folder ID."""

    local_path = Path(local_file_path)
    folder_parts, file_name = extract_drive_folder_parts(
        local_path,
        dataset_root_names=dataset_root_names,
        root_name_map=root_name_map,
    )
    drive_path = "/" + "/".join([*folder_parts, file_name])

    print(f"Local file: {local_path}")
    print(f"Google Drive path: {drive_path}")
    print("Ensuring folder structure exists...")
    parent_id = _ensure_folder_path(
        service,
        root_folder_id,
        folder_parts,
        dry_run=dry_run,
        folder_cache=folder_cache,
    )

    print("Uploading file...")
    action = upload_or_update_file(
        service,
        parent_id,
        file_name,
        local_path,
        dry_run=dry_run,
    )
    print(f"Upload action: {action}")
    result = GoogleDriveUploadResult(drive_path=drive_path, action=action)
    return result, None if dry_run else parent_id


def _normalize_header(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _normalize_value(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _row_value(row_values: Sequence[str], column_index: int) -> str:
    if column_index < 0 or column_index >= len(row_values):
        return ""
    return row_values[column_index]


def _column_index_to_letters(column_index: int) -> str:
    if column_index < 0:
        raise ValueError(f"Invalid Google Sheet column index: {column_index}")

    letters: list[str] = []
    index = column_index
    while True:
        index, remainder = divmod(index, 26)
        letters.append(chr(ord("A") + remainder))
        if index == 0:
            break
        index -= 1
    return "".join(reversed(letters))


def _column_letters_to_index(letters: str) -> int:
    value = 0
    for letter in (letters or "").upper():
        if not ("A" <= letter <= "Z"):
            continue
        value = (value * 26) + (ord(letter) - ord("A") + 1)
    return max(value - 1, 0)


def _parse_google_sheet_range_start(range_value: str) -> tuple[int, int]:
    match = re.search(r"!([A-Z]+)(\d+)", range_value or "")
    if not match:
        return 0, 0
    return int(match.group(2)) - 1, _column_letters_to_index(match.group(1))


def _build_header_index(row_values: Sequence[str]) -> dict[str, int]:
    header_index: dict[str, int] = {}
    for column_index, cell_value in enumerate(row_values):
        header_key = _normalize_header(cell_value)
        if header_key and header_key not in header_index:
            header_index[header_key] = column_index
    return header_index


def _find_required_header_row(
    values: Sequence[Sequence[str]],
    required_headers: Sequence[str],
) -> tuple[int, dict[str, int]]:
    required_header_keys = [_normalize_header(header) for header in required_headers]
    for row_index, row_values in enumerate(values):
        header_index = _build_header_index(row_values)
        if all(header_key in header_index for header_key in required_header_keys):
            return row_index, header_index
    raise RuntimeError(
        "Could not find the required headers in the review request sheet."
    )


def _find_review_header_row(
    values: Sequence[Sequence[str]],
) -> tuple[int, dict[str, int]]:
    return _find_required_header_row(values, GOOGLE_SHEETS_REVIEW_HEADERS.values())


def _find_worksheet_by_id(spreadsheet: dict, worksheet_id: int) -> dict:
    for sheet in spreadsheet.get("sheets", []):
        if sheet.get("properties", {}).get("sheetId") == worksheet_id:
            return sheet
    raise RuntimeError(
        f"Could not find the Google worksheet with sheet id {worksheet_id}."
    )


def _escape_google_sheet_title(title: str) -> str:
    return (title or "").replace("'", "''")


def _extract_drive_relative_parts(local_path: str | Path) -> list[str]:
    path = Path(local_path)
    allowed_roots = {root_name.lower() for root_name in DATASET_ROOT_NAMES}
    for index, part in enumerate(path.parts):
        if part.lower() in allowed_roots:
            return [
                segment for segment in path.parts[index:] if segment and segment != "."
            ]
    expected_roots = ", ".join(DATASET_ROOT_NAMES)
    raise ValueError(f"Expected path under one of [{expected_roots}]: {path}")


def _get_drive_folder_link_for_case_dir(drive_service, case_dir: Path) -> str | None:
    try:
        folder_parts = _extract_drive_relative_parts(case_dir)
    except ValueError:
        return None

    try:
        parent_id = GOOGLE_DRIVE_FOLDER_ID
        for folder_name in folder_parts:
            parent_id = find_folder(drive_service, parent_id, folder_name)
            if not parent_id:
                return None
        return f"https://drive.google.com/drive/folders/{parent_id}"
    except Exception:
        return None


def build_case_annotator_lookup(csv_text: str) -> dict[str, str]:
    """Parse the source sheet into a case-to-annotator mapping."""

    if not csv_text or not csv_text.strip():
        raise RuntimeError("Downloaded annotator source CSV is empty.")

    stream = io.StringIO(csv_text)
    next(stream, None)
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        raise RuntimeError("Failed to detect annotator source CSV headers.")

    header_lookup = {
        _normalize_csv_header(name): name
        for name in reader.fieldnames
        if name is not None
    }
    missing: list[str] = []
    if "case" not in header_lookup:
        missing.append(ANNOTATOR_SOURCE_CASE_HEADER)
    annotator_header_key = _normalize_csv_header(ANNOTATOR_SOURCE_NAME_HEADER)
    if annotator_header_key not in header_lookup:
        missing.append(ANNOTATOR_SOURCE_NAME_HEADER)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    case_header = header_lookup["case"]
    annotator_header = header_lookup[annotator_header_key]
    case_annotator_lookup: dict[str, str] = {}
    conflicting_cases: list[str] = []

    for row in reader:
        if not row:
            continue
        case_id = (row.get(case_header) or "").strip()
        annotator_name = (row.get(annotator_header) or "").strip()
        if not case_id:
            continue

        existing = case_annotator_lookup.get(case_id)
        if existing and annotator_name and existing != annotator_name:
            conflicting_cases.append(case_id)
        if annotator_name or case_id not in case_annotator_lookup:
            case_annotator_lookup[case_id] = annotator_name

    if conflicting_cases:
        preview = ", ".join(sorted(set(conflicting_cases))[:10])
        print(
            "Warning: conflicting '{}' values found for some cases; using the last non-empty value. Cases: {}".format(
                ANNOTATOR_SOURCE_NAME_HEADER,
                preview,
            )
        )

    return case_annotator_lookup


def medtronic_number_from_dataset_name(dataset_name: str, case_dir: Path) -> str:
    """Return the review-sheet dataset identifier derived from ``dataset_name``.

    Historical Medtronic dataset names contribute their numeric suffix.  Newer
    datasets use the first non-empty prefix before ``_`` instead.  ``case_dir``
    remains part of the compatibility signature; an unidentifiable name simply
    produces a blank review-sheet value rather than preventing a review row.
    """

    normalized_name = (dataset_name or "").strip()
    match = re.search(r"medtronic\s*(\d+)", normalized_name, re.IGNORECASE)
    if match:
        return match.group(1)
    return normalized_name.split("_", maxsplit=1)[0].strip()


def get_review_sheet_context(sheets_service) -> ReviewSheetContext:
    """Load and validate the configured review worksheet layout and values."""

    spreadsheet = (
        sheets_service.spreadsheets()
        .get(
            spreadsheetId=GOOGLE_SHEETS_SPREADSHEET_ID,
            fields="sheets(properties(title,index,sheetId))",
        )
        .execute()
    )
    worksheet = _find_worksheet_by_id(spreadsheet, GOOGLE_SHEETS_REVIEW_WORKSHEET_ID)
    worksheet_title = (worksheet.get("properties", {}).get("title") or "").strip()
    if not worksheet_title:
        raise RuntimeError("Could not determine the review worksheet title.")

    values_response = (
        sheets_service.spreadsheets()
        .values()
        .get(
            spreadsheetId=GOOGLE_SHEETS_SPREADSHEET_ID,
            range=f"'{_escape_google_sheet_title(worksheet_title)}'!A1:ZZZ",
            majorDimension="ROWS",
        )
        .execute()
    )
    values = values_response.get("values", [])
    row_offset, _ = _parse_google_sheet_range_start(values_response.get("range", ""))
    header_row_index, header_index = _find_review_header_row(values)
    if row_offset + header_row_index + 1 != 1:
        raise RuntimeError(
            "Review worksheet headers were not found in row 1, so inserting at row 2 would be unsafe."
        )

    row_width = max(len(values[header_row_index]), max(header_index.values()) + 1)
    return ReviewSheetContext(
        worksheet_title=worksheet_title,
        worksheet_id=GOOGLE_SHEETS_REVIEW_WORKSHEET_ID,
        header_index=header_index,
        row_width=row_width,
        values=values,
    )


def _review_row_key(
    case_id: str, segmentation_type: str, annotator_name: str
) -> tuple[str, str, str]:
    return (
        _normalize_value(case_id),
        _normalize_value(segmentation_type),
        _normalize_value(annotator_name),
    )


def find_existing_review_keys(context: ReviewSheetContext) -> set[tuple[str, str, str]]:
    """Return normalized keys for review rows already present in the worksheet."""

    case_column = context.header_index[
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["case_number"])
    ]
    annotator_column = context.header_index[
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["annotator_name"])
    ]
    segmentation_column = context.header_index[
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["segmentation_type"])
    ]

    existing: set[tuple[str, str, str]] = set()
    for row_values in context.values[1:]:
        case_number = _normalize_value(_row_value(row_values, case_column))
        segmentation_type = _normalize_value(
            _row_value(row_values, segmentation_column)
        )
        if not case_number or not segmentation_type:
            continue
        annotator_name = _normalize_value(_row_value(row_values, annotator_column))
        existing.add((case_number, segmentation_type, annotator_name))
    return existing


def _review_keys_for_pending_rows(
    rows_to_insert: Sequence[PendingReviewRow],
    context: ReviewSheetContext,
) -> set[tuple[str, str, str]]:
    case_column = context.header_index[
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["case_number"])
    ]
    annotator_column = context.header_index[
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["annotator_name"])
    ]
    segmentation_column = context.header_index[
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["segmentation_type"])
    ]
    return {
        _review_row_key(
            _row_value(pending_row.values, case_column),
            _row_value(pending_row.values, segmentation_column),
            _row_value(pending_row.values, annotator_column),
        )
        for pending_row in rows_to_insert
    }


def verify_review_rows_inserted(
    sheets_service,
    context: ReviewSheetContext,
    rows_to_insert: Sequence[PendingReviewRow],
) -> None:
    """Read the worksheet back until every newly inserted row key is visible."""

    expected_keys = _review_keys_for_pending_rows(rows_to_insert, context)
    if not expected_keys:
        return

    missing_keys = expected_keys
    for attempt in range(1, GOOGLE_SHEETS_REVIEW_VERIFY_ATTEMPTS + 1):
        print(
            "Verifying inserted review rows in Google Sheets "
            f"(attempt {attempt}/{GOOGLE_SHEETS_REVIEW_VERIFY_ATTEMPTS})..."
        )
        values_response = (
            sheets_service.spreadsheets()
            .values()
            .get(
                spreadsheetId=GOOGLE_SHEETS_SPREADSHEET_ID,
                range=f"'{_escape_google_sheet_title(context.worksheet_title)}'!A1:ZZZ",
                majorDimension="ROWS",
            )
            .execute()
        )
        values = values_response.get("values", [])
        _, header_index = _find_review_header_row(values)
        refreshed_context = ReviewSheetContext(
            worksheet_title=context.worksheet_title,
            worksheet_id=context.worksheet_id,
            header_index=header_index,
            row_width=context.row_width,
            values=values,
        )
        existing_keys = find_existing_review_keys(refreshed_context)
        missing_keys = expected_keys - existing_keys
        if not missing_keys:
            print(
                "Verified {count} review row key(s) in Google Sheet after insertion.".format(
                    count=len(expected_keys)
                )
            )
            return

        if attempt < GOOGLE_SHEETS_REVIEW_VERIFY_ATTEMPTS:
            print(
                "Inserted review rows are not visible yet; waiting before the next "
                "verification attempt."
            )
            time.sleep(GOOGLE_SHEETS_REVIEW_VERIFY_SLEEP_SECONDS)

    preview = ", ".join(
        f"{case_id}|{segmentation_type}|{annotator_name}"
        for case_id, segmentation_type, annotator_name in sorted(missing_keys)[:10]
    )
    raise RuntimeError(
        "Google Sheets insert API calls completed, but read-back verification could not find "
        f"{len(missing_keys)} expected review row key(s). Missing: {preview}"
    )


def build_review_row(
    case: UploadedOverlapCase,
    context: ReviewSheetContext,
    drive_service,
) -> PendingReviewRow:
    """Build a review row, resolving the case folder link when possible."""

    case_folder_link = (
        _get_drive_folder_link_for_case_dir(drive_service, case.case_dir)
        if drive_service
        else None
    )
    return _build_review_row_with_case_link(case, context, case_folder_link)


def _build_review_row_with_case_link(
    case: UploadedOverlapCase,
    context: ReviewSheetContext,
    case_folder_link: str | None,
) -> PendingReviewRow:
    """Build a review row using a folder link already resolved during upload."""

    row_values = ["" for _ in range(context.row_width)]

    review_value_map = {
        GOOGLE_SHEETS_REVIEW_HEADERS["case_number"]: case.case_id,
        GOOGLE_SHEETS_REVIEW_HEADERS["medtronic_number"]: case.medtronic_number,
        GOOGLE_SHEETS_REVIEW_HEADERS["segmentation_type"]: SEGMENTATION_TYPE,
        GOOGLE_SHEETS_REVIEW_HEADERS["annotator_name"]: case.annotator_name,
        GOOGLE_SHEETS_REVIEW_HEADERS["annotator_question"]: "",
    }
    for header, value in review_value_map.items():
        column_index = context.header_index.get(_normalize_header(header))
        if column_index is None:
            raise RuntimeError(
                f"Could not find the '{header}' column in the review worksheet."
            )
        row_values[column_index] = value
    return PendingReviewRow(values=row_values, case_folder_link=case_folder_link)


def _build_review_case_link_requests(
    context: ReviewSheetContext,
    rows_to_insert: Sequence[PendingReviewRow],
    insert_row_index: int,
) -> list[dict]:
    case_column_index = context.header_index.get(
        _normalize_header(GOOGLE_SHEETS_REVIEW_HEADERS["case_number"])
    )
    if case_column_index is None:
        raise RuntimeError(
            "Could not find the case number column in the review worksheet."
        )

    requests: list[dict] = []
    for row_offset, pending_row in enumerate(rows_to_insert):
        if not pending_row.case_folder_link:
            continue
        # Keep the visible case id as plain text and add the Drive URL as a rich-text cell link.
        requests.append(
            {
                "repeatCell": {
                    "range": {
                        "sheetId": context.worksheet_id,
                        "startRowIndex": insert_row_index + row_offset,
                        "endRowIndex": insert_row_index + row_offset + 1,
                        "startColumnIndex": case_column_index,
                        "endColumnIndex": case_column_index + 1,
                    },
                    "cell": {
                        "userEnteredFormat": {
                            "textFormat": {
                                "link": {"uri": pending_row.case_folder_link},
                            }
                        }
                    },
                    "fields": "userEnteredFormat.textFormat.link",
                }
            }
        )
    return requests


def insert_review_rows(
    sheets_service,
    context: ReviewSheetContext,
    rows_to_insert: Sequence[PendingReviewRow],
) -> None:
    """Insert, populate, format, link, and verify a batch of review rows."""

    if not rows_to_insert:
        return

    insert_row_index = GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER - 1
    print(f"Inserting {len(rows_to_insert)} blank review row(s) in Google Sheets...")
    sheets_service.spreadsheets().batchUpdate(
        spreadsheetId=GOOGLE_SHEETS_SPREADSHEET_ID,
        body={
            "requests": [
                {
                    "insertDimension": {
                        "range": {
                            "sheetId": context.worksheet_id,
                            "dimension": "ROWS",
                            "startIndex": insert_row_index,
                            "endIndex": insert_row_index + len(rows_to_insert),
                        },
                        "inheritFromBefore": False,
                    }
                }
            ]
        },
    ).execute()

    end_column_letter = _column_index_to_letters(context.row_width - 1)
    end_row_number = GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER + len(rows_to_insert) - 1
    print("Writing review-row values in Google Sheets...")
    values_update_response = (
        sheets_service.spreadsheets()
        .values()
        .update(
            spreadsheetId=GOOGLE_SHEETS_SPREADSHEET_ID,
            range=(
                f"'{_escape_google_sheet_title(context.worksheet_title)}'!"
                f"A{GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER}:{end_column_letter}{end_row_number}"
            ),
            valueInputOption="USER_ENTERED",
            body={"values": [pending_row.values for pending_row in rows_to_insert]},
        )
        .execute()
    )
    print(
        (
            "Google Sheets values update acknowledged: "
            "updatedRows={rows}, updatedCells={cells}, updatedRange={range}"
        ).format(
            rows=values_update_response.get("updatedRows", "unknown"),
            cells=values_update_response.get("updatedCells", "unknown"),
            range=values_update_response.get("updatedRange", "unknown"),
        )
    )

    requests = [
        {
            "repeatCell": {
                "range": {
                    "sheetId": context.worksheet_id,
                    "startRowIndex": insert_row_index,
                    "endRowIndex": insert_row_index + len(rows_to_insert),
                    "startColumnIndex": 0,
                    "endColumnIndex": context.row_width,
                },
                "cell": {
                    "userEnteredFormat": {
                        "backgroundColor": GOOGLE_SHEETS_REVIEW_ROW_COLOR,
                    }
                },
                "fields": "userEnteredFormat.backgroundColor",
            }
        }
    ]
    requests.extend(
        _build_review_case_link_requests(context, rows_to_insert, insert_row_index)
    )
    print("Applying review-row formatting and Drive links in Google Sheets...")
    sheets_service.spreadsheets().batchUpdate(
        spreadsheetId=GOOGLE_SHEETS_SPREADSHEET_ID,
        body={"requests": requests},
    ).execute()
    print("Starting Google Sheets review-row read-back verification...")
    verify_review_rows_inserted(sheets_service, context, rows_to_insert)


def _build_uploaded_overlap_case(
    case_id: str,
    case_dir: Path,
    case_annotator_lookup: dict[str, str],
) -> UploadedOverlapCase:
    """Build a review-row source for an uploaded overlap without dropping it.

    Missing source-sheet metadata becomes a blank field with a warning.  The
    caller still applies the intentional existing/in-run duplicate guard.
    """

    if case_id not in case_annotator_lookup:
        print(
            "Warning: case {case_id} was not found in the annotator source sheet. "
            "Adding its review row with a blank annotator.".format(
                case_id=case_id,
            )
        )

    dataset_name = case_dir.parent.name.strip()
    medtronic_number = medtronic_number_from_dataset_name(dataset_name, case_dir)
    if not medtronic_number:
        print(
            "Warning: could not derive a dataset identifier from case directory "
            f"{case_dir}. Adding review row for case {case_id} with a blank Medtronic field."
        )

    return UploadedOverlapCase(
        case_id=case_id,
        case_dir=case_dir,
        dataset_name=dataset_name,
        medtronic_number=medtronic_number,
        annotator_name=case_annotator_lookup.get(case_id, "").strip(),
    )


__all__ = [
    "download_sheet_csv",
    "normalize_sheet_url",
    "_decode_csv_payload",
    "_collapse_multiline_cells",
    "_flatten_cell",
    "_extract_sheet_identifiers",
    "_normalize_csv_header",
    "_coerce_csv_bool",
    "get_cases_with_nodules_consensus",
    "resolve_service_account_file",
    "_build_service_account_credentials",
    "build_google_services",
    "escape_query_value",
    "find_folder",
    "create_folder",
    "get_or_create_folder",
    "ensure_folder_path",
    "find_file",
    "upload_or_update_file",
    "extract_drive_folder_parts",
    "sync_local_file_to_google_drive",
    "_normalize_header",
    "_normalize_value",
    "_row_value",
    "_column_index_to_letters",
    "_column_letters_to_index",
    "_parse_google_sheet_range_start",
    "_build_header_index",
    "_find_required_header_row",
    "_find_review_header_row",
    "_find_worksheet_by_id",
    "_escape_google_sheet_title",
    "_extract_drive_relative_parts",
    "_get_drive_folder_link_for_case_dir",
    "build_case_annotator_lookup",
    "medtronic_number_from_dataset_name",
    "get_review_sheet_context",
    "_review_row_key",
    "find_existing_review_keys",
    "_review_keys_for_pending_rows",
    "verify_review_rows_inserted",
    "build_review_row",
    "_build_review_case_link_requests",
    "insert_review_rows",
    "_build_uploaded_overlap_case",
]
