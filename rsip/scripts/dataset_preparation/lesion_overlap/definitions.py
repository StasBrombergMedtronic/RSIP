"""Constants and shared data definitions for lesion-overlap generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rsip.src.utils.volumes.lesion_filtering import (
    DEFAULT_MIN_MAJOR_AXIS_MM,
    DEFAULT_MIN_MINOR_AXIS_MM,
    DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
)

# Google Drive and review-sheet configuration.
GOOGLE_DRIVE_FOLDER_ID = "0APMioI1CqGjkUk9PVA"
GOOGLE_DRIVE_SERVICE_ACCOUNT_ENV = "RSIP_GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON"
GOOGLE_DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
GOOGLE_SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
GOOGLE_API_SCOPES = [*GOOGLE_DRIVE_SCOPES, *GOOGLE_SHEETS_SCOPES]
SERVICE_ACCOUNT_FILE = Path(
    "/NAS/Medical/Lungs/Medtronic/lung_seg/secrets/google_drive_service_account.json"
)
DATASET_ROOT_NAMES = ("data_nii", "medtronic_test_cases")
GOOGLE_SHEETS_SPREADSHEET_ID = "1uMETQHz_OgwqW7COGJ6F9YTEtpojmAuXiYm4y99FMWk"
GOOGLE_SHEETS_REVIEW_WORKSHEET_ID = 1650257100
GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER = 2
GOOGLE_SHEETS_REVIEW_ROW_COLOR_HEX = "#ea9999"
GOOGLE_SHEETS_REVIEW_ROW_COLOR = {
    "red": 234.0 / 255.0,
    "green": 153.0 / 255.0,
    "blue": 153.0 / 255.0,
}
GOOGLE_SHEETS_REVIEW_VERIFY_ATTEMPTS = 3
GOOGLE_SHEETS_REVIEW_VERIFY_SLEEP_SECONDS = 2.0
GOOGLE_SHEETS_REVIEW_HEADERS = {
    "case_number": "Case Number",
    "medtronic_number": "Medtronic",
    "segmentation_type": "Segmentation Type",
    "annotator_name": "Annotator Name",
    "annotator_question": "Annotator question",
}
ANNOTATOR_SOURCE_URL = (
    "https://docs.google.com/spreadsheets/d/1uMETQHz_OgwqW7COGJ6F9YTEtpojmAuXiYm4y99FMWk/"
    "export?format=csv&gid=0"
)
ANNOTATOR_SOURCE_CASE_HEADER = "case:"
ANNOTATOR_SOURCE_NAME_HEADER = "nodules annotator 3"
SEGMENTATION_TYPE = "nodule"

# Lesion filtering, capping, and output metadata.
DEFAULT_FILTER_MIN_MAJOR_AXIS_MM = DEFAULT_MIN_MAJOR_AXIS_MM
DEFAULT_FILTER_MIN_MINOR_AXIS_MM = DEFAULT_MIN_MINOR_AXIS_MM
DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3 = DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3
DEFAULT_FILTER_CONNECTIVITY = 26
DEFAULT_OVERLAP_SEGMENT_CAP_THRESHOLD = 15
DEFAULT_OVERLAP_SEGMENT_CAP_KEEP_COUNT = 5
DEFAULT_NRRD_FILE_MODE = 0o775
FILTERED_COMPONENT_SEGMENT_NAME = "not a nodule (filtered <3mm)"
CAP_THRESHOLD_REMOVED_SEGMENT_NAME = "not a nodule (removed cap_threshold)"
RADIOLOGIST_REVIEW_REMOVED_SEGMENT_NAME = "not a nodule (removed by radiologist review)"
SMALL_LESION_NAME_SUFFIX = "(>=3,<5mm)"
SMALL_LESION_SUFFIX_MIN_MAJOR_AXIS_MM = 3.0
SMALL_LESION_SUFFIX_MAX_MAJOR_AXIS_MM = 5.0

# Slicer NRRD parsing and reference-geometry constants.
_LABEL_LUT_MAX = 1_000_000
_SEGMENT_KEY_PATTERN = re.compile(r"^Segment(\d+)_(.+)$")
_REFERENCE_IMAGE_GEOMETRY_NAME = "Reference image geometry"
_REFERENCE_IMAGE_GEOMETRY_DESCRIPTION = (
    "Image geometry description string determining the geometry of the labelmap that is created in "
    "course of conversion. Can be copied from a volume, using the button."
)
_CONVERSION_PARAMETER_SEPARATOR = "&"
_CONVERSION_PARAMETER_INNER_SEPARATOR = "|"
_GEOMETRY_SEPARATOR = ";"


@dataclass(frozen=True)
class _SegmentMeta:
    """Normalized metadata for one Slicer segment definition."""

    segment_index: int
    label_value: int
    name: str
    layer: int


@dataclass(frozen=True)
class OverlapSegment:
    """One output segment and the metadata written to its Slicer header."""

    label_value: int
    name: str
    overlap_count: int
    color: tuple[float, float, float]
    extent: str


@dataclass(frozen=True)
class OverlapBuildStages:
    """Raw and legacy-capped overlap results used by generation and recovery."""

    base_header: dict
    uncapped_labelmap: np.ndarray
    uncapped_segments: list[OverlapSegment]
    capped_labelmap: np.ndarray
    capped_segments: list[OverlapSegment]


@dataclass(frozen=True)
class ComponentMeasurement:
    """Physical size measurements for a connected lesion component."""

    voxel_count: int
    volume_mm3: float
    major_axis_mm: float
    minor_axis_mm: float
    axis_lengths_mm: tuple[float, float, float]


@dataclass(frozen=True)
class SegmentFilterStats:
    """Component filtering counts for one segment."""

    segment_key: str
    kept_components: int
    removed_components: int


@dataclass(frozen=True)
class FileFilterStats:
    """Aggregate component filtering counts for one NRRD file."""

    segment_count: int
    kept_components: int
    removed_components: int

    @property
    def modified(self) -> bool:
        return self.removed_components > 0


@dataclass(frozen=True)
class _SegmentRef:
    """Reference to a label value and layer in an input segmentation."""

    segment_key: str
    label_value: int
    layer: int
    segment_index: int | None
    segment_extent: tuple[slice, slice, slice] | None


@dataclass(frozen=True)
class GoogleDriveUploadResult:
    """Destination and create/update action for one Drive upload."""

    drive_path: str
    action: str


@dataclass(frozen=True)
class UploadedOverlapCase:
    """Case metadata needed to create a review-sheet row."""

    case_id: str
    case_dir: Path
    dataset_name: str
    medtronic_number: str
    annotator_name: str


@dataclass(frozen=True)
class ReviewSheetContext:
    """Resolved worksheet layout and current values."""

    worksheet_title: str
    worksheet_id: int
    header_index: dict[str, int]
    row_width: int
    values: list[list[str]]


@dataclass(frozen=True)
class PendingReviewRow:
    """A row awaiting insertion and its optional Drive-folder link."""

    values: list[str]
    case_folder_link: str | None


@dataclass
class OverlapBuildRunStats:
    """Mutable counters reported by a batch overlap-generation run."""

    requested_cases: int = 0
    blank_case_ids: int = 0
    missing_case_dirs: int = 0
    multiple_case_matches: int = 0
    invalid_annotator_file_count: int = 0
    existing_overlap_skipped: int = 0
    missing_ct: int = 0
    built: int = 0
    build_failed: int = 0
    uploaded: int = 0
    upload_failed: int = 0
    review_rows_prepared: int = 0
    review_rows_existing_skipped: int = 0
    review_rows_duplicate_skipped: int = 0
    review_rows_inserted: int = 0


__all__ = [
    "GOOGLE_DRIVE_FOLDER_ID",
    "GOOGLE_DRIVE_SERVICE_ACCOUNT_ENV",
    "GOOGLE_DRIVE_SCOPES",
    "GOOGLE_SHEETS_SCOPES",
    "GOOGLE_API_SCOPES",
    "SERVICE_ACCOUNT_FILE",
    "DATASET_ROOT_NAMES",
    "GOOGLE_SHEETS_SPREADSHEET_ID",
    "GOOGLE_SHEETS_REVIEW_WORKSHEET_ID",
    "GOOGLE_SHEETS_REVIEW_INSERT_ROW_NUMBER",
    "GOOGLE_SHEETS_REVIEW_ROW_COLOR_HEX",
    "GOOGLE_SHEETS_REVIEW_ROW_COLOR",
    "GOOGLE_SHEETS_REVIEW_VERIFY_ATTEMPTS",
    "GOOGLE_SHEETS_REVIEW_VERIFY_SLEEP_SECONDS",
    "GOOGLE_SHEETS_REVIEW_HEADERS",
    "ANNOTATOR_SOURCE_URL",
    "ANNOTATOR_SOURCE_CASE_HEADER",
    "ANNOTATOR_SOURCE_NAME_HEADER",
    "SEGMENTATION_TYPE",
    "DEFAULT_FILTER_MIN_MAJOR_AXIS_MM",
    "DEFAULT_FILTER_MIN_MINOR_AXIS_MM",
    "DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3",
    "DEFAULT_FILTER_CONNECTIVITY",
    "DEFAULT_OVERLAP_SEGMENT_CAP_THRESHOLD",
    "DEFAULT_OVERLAP_SEGMENT_CAP_KEEP_COUNT",
    "DEFAULT_NRRD_FILE_MODE",
    "FILTERED_COMPONENT_SEGMENT_NAME",
    "CAP_THRESHOLD_REMOVED_SEGMENT_NAME",
    "RADIOLOGIST_REVIEW_REMOVED_SEGMENT_NAME",
    "SMALL_LESION_NAME_SUFFIX",
    "SMALL_LESION_SUFFIX_MIN_MAJOR_AXIS_MM",
    "SMALL_LESION_SUFFIX_MAX_MAJOR_AXIS_MM",
    "_LABEL_LUT_MAX",
    "_SEGMENT_KEY_PATTERN",
    "_REFERENCE_IMAGE_GEOMETRY_NAME",
    "_REFERENCE_IMAGE_GEOMETRY_DESCRIPTION",
    "_CONVERSION_PARAMETER_SEPARATOR",
    "_CONVERSION_PARAMETER_INNER_SEPARATOR",
    "_GEOMETRY_SEPARATOR",
    "_SegmentMeta",
    "OverlapSegment",
    "OverlapBuildStages",
    "ComponentMeasurement",
    "SegmentFilterStats",
    "FileFilterStats",
    "_SegmentRef",
    "GoogleDriveUploadResult",
    "UploadedOverlapCase",
    "ReviewSheetContext",
    "PendingReviewRow",
    "OverlapBuildRunStats",
]
