from pathlib import Path

import pytest

from rsip.src.utils.case_lists import normalize_case_id, read_case_ids_csv, read_case_ids_txt


def test_normalize_case_id_strips_and_lowercases():
    assert normalize_case_id('  CASE_001 ') == 'case_001'


def test_read_case_ids_txt_normalizes_and_skips_blanks(tmp_path: Path):
    filename = tmp_path / 'cases.txt'
    filename.write_text(' CASE_001 \n\ncase_002\n')

    assert read_case_ids_txt(filename) == {'case_001', 'case_002'}


def test_read_case_ids_csv_reads_case_id_column_and_normalizes_values(tmp_path: Path):
    filename = tmp_path / 'cases.csv'
    filename.write_text('Case_ID\n CASE_001 \n\ncase_002\ncase_001\n')

    assert read_case_ids_csv(filename) == {'case_001', 'case_002'}


def test_read_case_ids_csv_returns_empty_set_for_empty_file(tmp_path: Path):
    filename = tmp_path / 'cases.csv'
    filename.write_text('')

    assert read_case_ids_csv(filename) == set()


def test_read_case_ids_csv_rejects_missing_case_id_column(tmp_path: Path):
    filename = tmp_path / 'cases.csv'
    filename.write_text('wrong_column\ncase_001\n')

    with pytest.raises(ValueError, match='must contain a "case_id" column'):
        read_case_ids_csv(filename)
