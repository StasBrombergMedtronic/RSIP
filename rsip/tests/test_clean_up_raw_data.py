import csv
import os
import stat
import tarfile
from pathlib import Path

import pytest

from dev_scripts import clean_up_raw_data as cleanup


@pytest.fixture(autouse=True)
def report_path(tmp_path, monkeypatch):
    path = tmp_path.with_name(tmp_path.name + "-report.csv")
    monkeypatch.setattr(cleanup, "DEFAULT_REPORT", path)
    return path


def _read_report(path):
    with path.open(newline="", encoding="utf-8") as report:
        return list(csv.DictReader(report))


def _series(root: Path, layout: str = "direct", name: str = "1.2.3") -> Path:
    if layout == "dicomweb":
        series = root / "dataset" / "dicomweb" / "studies" / "study" / "series" / name
        dicoms = series / "instances"
    else:
        series = root / "dataset" / "study" / name
        dicoms = series
    dicoms.mkdir(parents=True)
    (dicoms / "slice.dcm").write_bytes(b"first slice")
    (dicoms / "extensionless").write_bytes(b"second slice")
    (series / "metadata.json").write_text('{"series": true}')
    return series


def _snapshot(root: Path) -> dict[str, bytes | None]:
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.mark.parametrize("layout", ["direct", "dicomweb"])
def test_create_archive_preserves_contents_and_containers(tmp_path, layout):
    series = _series(tmp_path, layout)
    series.chmod(0o775)
    expected = _snapshot(series)
    metadata = tmp_path / "dataset" / "summary.csv"
    metadata.write_text("unrelated data")

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 0

    assert not series.exists()
    assert series.parent.is_dir()
    assert metadata.read_text() == "unrelated data"
    archive_path = series.with_name(series.name + ".tar")
    assert stat.S_IMODE(archive_path.stat().st_mode) == 0o664
    with tarfile.open(archive_path) as archive:
        actual = {
            member.name: archive.extractfile(member).read() if member.isfile() else None
            for member in archive
        }
    assert actual == expected
    after_first_run = _snapshot(tmp_path)
    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 0
    assert _snapshot(tmp_path) == after_first_run


@pytest.mark.parametrize("extension", cleanup.TAR_EXTENSIONS)
def test_existing_archive_is_trusted_by_name_only(tmp_path, extension):
    series = _series(tmp_path)
    archive = series.with_name(series.name + extension)
    archive.write_bytes(b"deliberately not a valid tar")

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 0

    assert not series.exists()
    assert archive.read_bytes() == b"deliberately not a valid tar"
    assert list(series.parent.iterdir()) == [archive]


@pytest.mark.parametrize("mode", [[], ["--dry-run"]])
def test_dry_run_changes_nothing_and_reports_both_actions(tmp_path, capsys, mode, report_path):
    missing = _series(tmp_path, name="missing")
    existing = _series(tmp_path, layout="dicomweb", name="existing")
    existing.with_name(existing.name + ".tar").write_bytes(b"existing archive")
    before = _snapshot(tmp_path)

    assert cleanup.main(["--root", str(tmp_path), *mode]) == 0

    assert _snapshot(tmp_path) == before
    captured = capsys.readouterr()
    output = captured.out
    rows = _read_report(report_path)
    assert {(row["action"], row["path"]) for row in rows} == {
        ("would_create_archive", str(missing)),
        ("would_remove_folder", str(missing)),
        ("keep_archive", str(existing)),
        ("would_remove_folder", str(existing)),
    }
    assert {row["mode"] for row in rows} == {"dry_run"}
    created = next(row for row in rows if row["action"] == "would_create_archive")
    assert created["archive_path"] == f"{missing}.tar"
    assert str(missing) not in output
    assert str(existing) not in output
    assert "Raw data" in captured.err
    assert "100%" in captured.err
    assert "2 series" in captured.err
    assert "existing_archives: 1" in output
    assert "new_archives: 1" in output
    assert "deletions: 2" in output


@pytest.mark.parametrize("failure_point", ["write", "flush", "publish"])
def test_archive_failure_keeps_source_and_cleans_temporary_files(
    tmp_path, monkeypatch, failure_point,
):
    series = _series(tmp_path)
    before = _snapshot(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("simulated archive failure")

    if failure_point == "write":
        monkeypatch.setattr(tarfile.TarFile, "add", fail)
    elif failure_point == "flush":
        monkeypatch.setattr(cleanup.os, "fsync", fail)
    else:
        monkeypatch.setattr(cleanup.os, "link", fail)

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 1
    assert _snapshot(tmp_path) == before
    assert series.is_dir()


def test_competing_archive_is_never_overwritten(tmp_path, monkeypatch):
    series = _series(tmp_path)
    archive = series.with_name(series.name + ".tar")
    real_link = os.link

    def competing_link(source, destination):
        Path(destination).write_bytes(b"created by another process")
        real_link(source, destination)

    monkeypatch.setattr(cleanup.os, "link", competing_link)
    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 1
    assert series.is_dir()
    assert archive.read_bytes() == b"created by another process"
    assert sorted(path.name for path in series.parent.iterdir()) == [series.name, archive.name]


def test_deletion_failure_keeps_archive_and_continues(tmp_path, monkeypatch, capsys, report_path):
    failing = _series(tmp_path, name="a_fails")
    successful = _series(tmp_path, name="b_succeeds")
    original_rmtree = cleanup.shutil.rmtree

    def remove(path):
        if path == failing:
            raise PermissionError("simulated deletion failure")
        original_rmtree(path)

    monkeypatch.setattr(cleanup.shutil, "rmtree", remove)
    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 1
    assert failing.is_dir()
    with tarfile.open(failing.with_name(failing.name + ".tar")) as archive:
        assert archive.extractfile("slice.dcm").read() == b"first slice"
    assert not successful.exists()
    assert successful.with_name(successful.name + ".tar").is_file()
    output = capsys.readouterr()
    rows = _read_report(report_path)
    error = next(row for row in rows if row["action"] == "error")
    assert error["details"] == "simulated deletion failure"
    assert error["path"] == str(failing)
    assert error["archive_path"] == f"{failing}.tar"
    assert {row["mode"] for row in rows} == {"apply"}
    assert any(row["action"] == "removed_folder" and row["path"] == str(successful) for row in rows)
    assert "simulated deletion failure" not in output.err
    assert "failures: 1" in output.out
    assert "deletions: 1" in output.out


def test_symlink_directories_are_not_traversed(tmp_path, capsys, report_path):
    root = tmp_path / "raw"
    root.mkdir()
    outside = _series(tmp_path / "outside")
    link = root / "linked_series"
    link.symlink_to(outside, target_is_directory=True)

    assert cleanup.main(["--root", str(root), "--apply"]) == 0
    assert outside.is_dir()
    assert link.is_symlink()
    assert not outside.with_name(outside.name + ".tar").exists()
    assert "skips: 1" in capsys.readouterr().out
    assert _read_report(report_path) == [{
        "mode": "apply", "action": "skipped", "path": str(link),
        "archive_path": "", "details": "Symbolic link",
    }]


def test_series_containing_symlink_is_preserved(tmp_path):
    series = _series(tmp_path)
    nested = series / "extra"
    nested.mkdir()
    (nested / "linked.dcm").symlink_to(series / "slice.dcm")
    archive = series.with_name(series.name + ".tar")
    archive.write_bytes(b"existing")

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 0
    assert series.is_dir()
    assert (nested / "linked.dcm").is_symlink()
    assert archive.read_bytes() == b"existing"


def test_archive_symlink_does_not_authorize_deletion(tmp_path):
    series = _series(tmp_path)
    target = tmp_path / "unrelated.tar"
    target.write_bytes(b"unrelated archive")
    archive = series.with_name(series.name + ".tar")
    archive.symlink_to(target)

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 1
    assert series.is_dir()
    assert archive.is_symlink()
    assert target.read_bytes() == b"unrelated archive"


def test_occupied_archive_path_is_preserved(tmp_path):
    series = _series(tmp_path)
    archive = series.with_name(series.name + ".tar")
    archive.mkdir()

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 1
    assert series.is_dir()
    assert archive.is_dir()


def test_unrelated_files_and_empty_directories_are_preserved(tmp_path):
    empty = tmp_path / "dataset" / "study" / "empty_series"
    empty.mkdir(parents=True)
    metadata = empty.parent / "metadata.json"
    metadata.write_text("{}")
    (empty / ".DS_Store").write_bytes(b"filesystem metadata")
    before = _snapshot(tmp_path)

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 0
    assert _snapshot(tmp_path) == before


def test_series_with_only_extensionless_dicoms_is_archived(tmp_path):
    series = _series(tmp_path)
    (series / "slice.dcm").unlink()

    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 0
    assert not series.exists()
    with tarfile.open(series.with_name(series.name + ".tar")) as archive:
        assert archive.extractfile("extensionless").read() == b"second slice"


def test_scan_failure_reports_error_and_processes_other_datasets(tmp_path, monkeypatch):
    failing = tmp_path / "a_unreadable"
    failing.mkdir()
    series = _series(tmp_path)
    real_entries = cleanup._entries

    def entries(directory):
        if directory == failing:
            raise PermissionError("simulated scan failure")
        return real_entries(directory)

    monkeypatch.setattr(cleanup, "_entries", entries)
    assert cleanup.main(["--root", str(tmp_path), "--apply"]) == 1
    assert failing.is_dir()
    assert not series.exists()


def test_missing_root_fails(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cleanup.main(["--root", str(tmp_path / "missing")])
    assert exc.value.code == 2


def test_custom_report_handles_quoted_paths_and_is_written_after_scan(tmp_path, monkeypatch):
    series = _series(tmp_path, name='series,"quoted"')
    report = tmp_path.parent / "reports" / (tmp_path.name + ".csv")
    original_process = cleanup.process_series

    def process(*args, **kwargs):
        assert not report.exists()
        return original_process(*args, **kwargs)

    monkeypatch.setattr(cleanup, "process_series", process)
    assert cleanup.main(["--root", str(tmp_path), "--report", str(report)]) == 0
    rows = _read_report(report)
    assert rows[0]["path"] == str(series)
    assert rows[0]["archive_path"] == f"{series}.tar"
    assert rows[0]["action"] == "would_create_archive"


def test_empty_scan_creates_report_header(tmp_path, report_path):
    assert cleanup.main(["--root", str(tmp_path)]) == 0
    assert _read_report(report_path) == []
    assert report_path.read_text().splitlines() == ["mode,action,path,archive_path,details"]


def test_report_write_failure_returns_error_without_source_changes(tmp_path, monkeypatch, capsys):
    _series(tmp_path)
    before = _snapshot(tmp_path)

    def fail(*args, **kwargs):
        raise PermissionError("simulated report failure")

    monkeypatch.setattr(cleanup, "write_report", fail)
    assert cleanup.main(["--root", str(tmp_path)]) == 1
    assert "simulated report failure" in capsys.readouterr().err
    assert _snapshot(tmp_path) == before
