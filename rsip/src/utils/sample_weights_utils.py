"""Utilities for handling per-case sample weight sheets."""

from pathlib import Path
from typing import Dict, List
import csv
import io
import logging
from rsip.src.utils.io import write_json
from rsip.src.utils.case_lists import normalize_case_id as _normalize_case_id

__all__ = [
    'parse_case_weight_csv',
    'build_weight_vector',
    'status_column_for_label',
    'status_to_weight',
    'normalize_header',
    'normalize_case_id',
    'default_case_weights',
    'is_zero_weight_vector',
    'write_case_weight_mapping',
]
def parse_case_weight_csv(csv_text: str,
                           segmentation_fnames: List[str],
                           min_weight: float) -> Dict[str, List[float]]:
    """Parse the downloaded sheet into per-case label weights."""
    stream = io.StringIO(csv_text)
    # Skip the first row (merged header row from Google Sheets)
    next(stream, None)
    reader = csv.DictReader(stream)
    mapping: Dict[str, List[float]] = {}

    for row in reader:
        normalized_row = {normalize_header(k): (v or '').strip() for k, v in row.items()}
        case_id = normalized_row.get('case')
        if not case_id:
            continue
        normalized_case_id = normalize_case_id(case_id)
        mapping[normalized_case_id] = build_weight_vector(normalized_row,
                                                           segmentation_fnames,
                                                           min_weight)

    return mapping


def build_weight_vector(row: Dict[str, str],
                         segmentation_fnames: List[str],
                         min_weight: float) -> List[float]:
    """Construct a `[background, label1, ...]` weight vector from one CSV row."""
    label_weights: List[float] = []

    for label_name in segmentation_fnames:
        status_key = status_column_for_label(label_name)
        if status_key not in row:
            logging.warning('Missing status column "%s" for label %s; using minimum weight.', status_key, label_name)
            status_value = ''
        else:
            status_value = row.get(status_key, '')
        label_weights.append(status_to_weight(status_value, min_weight))

    assert len(label_weights) == len(segmentation_fnames), 'Label weight vector size must match segmentation filenames count.'
    background = sum(label_weights) / len(label_weights)

    return [background, *label_weights]


def status_column_for_label(label_name: str) -> str:
    """Map each label filename to the NAS boolean column."""
    name = label_name.lower()
    if 'vessel' in name:
        return 'nas - vessels'
    if 'airway' in name:
        return 'nas - aw'
    if 'lesion' in name:
        return 'nas - nodules 3'
    return 'nas - pleura'


def status_to_weight(status_value: str, min_weight: float) -> float:
    """Convert a boolean cell (TRUE/FALSE) into a numeric class weight."""
    normalized = (status_value or '').strip().lower()
    if normalized == 'true':
        return 1.0
    return min_weight


def normalize_header(header: str) -> str:
    """Normalize CSV headers so DictReader keys can be matched reliably."""
    return (header or '').strip().lower().rstrip(':')


def normalize_case_id(case_id: str) -> str:
    """Backward-compatible re-export of the shared case-id normalizer."""
    return _normalize_case_id(case_id)


def default_case_weights(segmentation_fnames: List[str], fill_value: float) -> List[float]:
    """Provide a safe fallback vector when no explicit weights are available."""
    label_count = len(segmentation_fnames)
    if label_count == 0:
        return [fill_value]

    label_weights = [fill_value] * label_count
    background = sum(label_weights) / label_count
    return [background, *label_weights]


def is_zero_weight_vector(weights: List[float]) -> bool:
    """Check whether a weight vector contains only zero values."""
    return all(abs(weight) < 1e-8 for weight in weights)


def write_case_weight_mapping(dst_directory: Path,
                               filename: str,
                               mapping: Dict[str, List[float]]) -> None:
    """Persist the weight mapping next to the prepared dataset for training to consume."""
    if not filename:
        return

    path = dst_directory / filename
    write_json(path, mapping, indent=2)
    logging.info('Wrote %d case weight entries to %s', len(mapping), path)
