"""Utilities for interacting with Google Drive and Google Sheets."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
from pathlib import Path

from urllib import error, parse, request

__all__ = ['download_sheet_csv', 'normalize_sheet_url']

_DATA_DIRECTORY = Path(__file__).resolve().parents[2] / 'data'


def download_sheet_csv(url: str) -> str:
	"""Download the CSV export of a Google Sheet, persist it, and return sanitized text."""
	normalized_url = normalize_sheet_url(url)

	try:
		with request.urlopen(normalized_url) as response:
			payload = response.read()
	except error.URLError as exc:
		logging.warning('Failed downloading sample weight sheet from %s: %s', normalized_url, exc)
		return ''

	decoded = _decode_csv_payload(payload)
	sanitized = _collapse_multiline_cells(decoded)
	snapshot_path = _persist_csv_snapshot(normalized_url, sanitized)
	logging.info('Saved Google Sheet snapshot to %s', snapshot_path)

	return sanitized



def normalize_sheet_url(url: str) -> str:
	"""Convert any Google Sheet URL to the canonical CSV export form."""
	if 'export?format=csv' in url:
		return url

	parsed = parse.urlparse(url)
	if 'docs.google.com' not in parsed.netloc:
		return url

	sheet_id, gid = _extract_sheet_identifiers(parsed)
	if sheet_id is None:
		return url

	return f'https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}'



def _persist_csv_snapshot(url: str, csv_text: str) -> Path:
	"""Persist the sanitized CSV text in rsip/data using a deterministic filename."""
	_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
	sheet_id, gid = _extract_sheet_identifiers(parse.urlparse(url))
	encoded = csv_text.encode('utf-8')
	if sheet_id:
		filename = f'{sheet_id}-gid{gid}.csv'
	else:
		checksum = hashlib.sha1(encoded).hexdigest()[:8]
		filename = f'unknown-sheet-{checksum}.csv'
	path = _DATA_DIRECTORY / filename
	path.write_bytes(encoded)
	return path


def _decode_csv_payload(payload: bytes) -> str:
	"""Return UTF-8 text for the downloaded CSV, ignoring undecodable bytes if needed."""
	try:
		return payload.decode('utf-8')
	except UnicodeDecodeError:
		return payload.decode('utf-8', errors='ignore')


def _collapse_multiline_cells(csv_text: str) -> str:
	"""Ensure each logical row stays on a single line by flattening embedded newlines."""
	stream = io.StringIO(csv_text)
	reader = csv.reader(stream)
	output = io.StringIO()
	writer = csv.writer(output, lineterminator='\n')
	for row in reader:
		normalized_row = [_flatten_cell(cell) for cell in row]
		writer.writerow(normalized_row)
	return output.getvalue()


def _flatten_cell(cell: str) -> str:
	"""Replace embedded newlines in a single cell with spaces to keep records single-lined."""
	if '\n' not in cell and '\r' not in cell:
		return cell
	collapsed = cell.replace('\r\n', '\n').replace('\r', '\n')
	return collapsed.replace('\n', ' ')


def _extract_sheet_identifiers(parsed_url: parse.ParseResult) -> tuple[str | None, str]:
	"""Return the sheet ID and gid from the parsed URL (gid defaults to 0)."""
	path_parts = [part for part in parsed_url.path.split('/') if part]

	sheet_id = None
	for idx, part in enumerate(path_parts[:-1]):
		if part == 'd':
			sheet_id = path_parts[idx + 1]
			break

	query = parse.parse_qs(parsed_url.query)
	gid = query.get('gid', ['0'])[0]
	if parsed_url.fragment.startswith('gid='):
		gid = parsed_url.fragment.split('=', 1)[1]

	return sheet_id, gid
