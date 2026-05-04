"""Helpers for reading and normalizing tracked case identifier lists."""

from pathlib import Path
from typing import Set
import csv

from useful_types import StrPath

from rsip.src.utils.io import read_lines


def normalize_case_id(case_id: str) -> str:
    """Return a case identifier in the normalized form used for set membership checks."""
    return (case_id or '').strip().lower()


def read_case_ids_txt(filename: StrPath) -> Set[str]:
    """Read a newline-delimited case list and return normalized non-empty case IDs."""
    return {
        normalized_case_id
        for case_id in read_lines(filename)
        if (normalized_case_id := normalize_case_id(case_id))
    }


def read_case_ids_csv(filename: StrPath, *, column_name: str = 'case_id') -> Set[str]:
    """Read normalized case IDs from a CSV file with a dedicated case-id column."""
    normalized_column_name = _normalize_header(column_name)

    with Path(filename).open('rt', newline='') as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            return set()

        header_lookup = {_normalize_header(header): header for header in reader.fieldnames}
        if normalized_column_name not in header_lookup:
            raise ValueError(
                f'CSV file {filename} must contain a "{column_name}" column. '
                f'Found columns: {reader.fieldnames}'
            )

        case_id_column = header_lookup[normalized_column_name]
        case_ids: Set[str] = set()
        for row in reader:
            normalized_case_id = normalize_case_id(row.get(case_id_column, ''))
            if normalized_case_id:
                case_ids.add(normalized_case_id)

        return case_ids


def _normalize_header(header: str) -> str:
    """Normalize CSV headers before matching them against expected column names."""
    return (header or '').strip().lower()