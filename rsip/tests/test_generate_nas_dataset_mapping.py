import json
from pathlib import Path
import stat
import threading

import numpy as np
import pytest

from rsip.scripts.dataset_preparation import generate_NAS_dataset as dataset


@pytest.mark.parametrize("value", [
    "1.2.30",
    ["1.2.30"],
    "/raw/cohort/dicomweb/studies/1.2.3/series/1.2.30/instances",
    "/raw/cohort/dicomweb/studies/1.2.3/series/1.2.30",
    "/raw/cohort/1.2.3/1.2.30",
    "/raw/cohort/1.2.3/1.2.30/instances/",
    r"Y:\NAS\raw\cohort\1.2.3\1.2.30",
    Path("/raw/cohort/1.2.3/1.2.30"),
    ["1.2.30", "/raw/cohort/1.2.3/1.2.30"],
])
def test_clean_choices_accepts_supported_layouts(value):
    assert dataset.clean_case_series_choices({"1.2.3": value}) == ({"1.2.3": "1.2.30"}, {})


@pytest.mark.parametrize("value,reason", [
    ([], "empty choice"),
    (None, "empty choice"),
    ("", "empty choice"),
    ("instances", "invalid series UID"),
    (["1.2.30", "bad"], "invalid series UID"),
    (["1.2.30", "1.2.31"], "multiple distinct selected series"),
    ([None], "invalid series choice"),
    (123, "invalid series choice"),
    ("/raw/1.2.4/1.2.30", "series path does not match case UID"),
    ("/raw/studies/1.2.4/series/1.2.30/instances", "series path does not match case UID"),
])
def test_clean_choices_reports_unusable_entries(value, reason):
    assert dataset.clean_case_series_choices({"1.2.3": value}) == ({}, {"1.2.3": reason})


def test_clean_choices_rejects_invalid_case_uid():
    assert dataset.clean_case_series_choices({"bad": "1.2.3"}) == ({}, {"bad": "invalid case UID"})


def test_merge_preserves_entries_and_is_idempotent(tmp_path, capsys):
    path = tmp_path / "mapping.json"
    original = b'{"1.2.1": "1.2.10", "1.2.2": "1.2.20"}\n'
    path.write_bytes(original)
    path.chmod(0o664)
    incoming = {"1.2.1": "1.2.10", "1.2.2": "1.2.21",
                "1.2.3": ["/raw/1.2.3/1.2.30"], "1.2.4": [],
                "1.2.5": ["1.2.50", "1.2.51"]}
    report = dataset.merge_case_series_choices(incoming, path)
    assert {key: report[key] for key in ["added", "unchanged", "skipped", "conflicts"]} == {
        "added": 1, "unchanged": 1, "skipped": 2, "conflicts": 1,
    }
    assert json.loads(path.read_text()) == {"1.2.1": "1.2.10", "1.2.2": "1.2.20", "1.2.3": "1.2.30"}
    assert Path(report["backup_path"]).read_bytes() == original
    assert stat.S_IMODE(path.stat().st_mode) == 0o664
    assert report["conflicting_cases"]["1.2.2"] == {"existing": "1.2.20", "selected": "1.2.21"}
    output = capsys.readouterr().out
    assert "multiple distinct selected series" in output and "keeping 1.2.20" in output
    after = path.read_bytes(), path.stat().st_mtime_ns
    report = dataset.merge_case_series_choices(incoming, path)
    assert report["added"] == 0 and report["backup_path"] is None
    assert (path.read_bytes(), path.stat().st_mtime_ns) == after
    assert len(list(tmp_path.glob("*.bak.*"))) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_atomic_replace_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "mapping.json"
    original = b'{"1.2.1":"1.2.10"}'
    path.write_bytes(original)

    def fail_replace(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr(dataset.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        dataset.merge_case_series_choices({"1.2.2": "1.2.20"}, path)
    assert path.read_bytes() == original
    assert next(tmp_path.glob("*.bak.*")).read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("contents", ["[]", '{"1.2.1": []}', "invalid JSON"])
def test_invalid_destination_is_never_replaced(tmp_path, contents):
    path = tmp_path / "mapping.json"
    path.write_text(contents)
    with pytest.raises(ValueError):
        dataset.merge_case_series_choices({"1.2.2": "1.2.20"}, path)
    assert path.read_text() == contents
    assert not list(tmp_path.glob("*.bak.*"))


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("layout", ["gradient", "segmed"])
def test_conversion_updates_only_eligible_cases_once(tmp_path, monkeypatch, workers, layout, capsys):
    root = tmp_path / "raw"
    out = tmp_path / "output"
    mapping = tmp_path / "mapping.json"
    mapping.write_text("{}")

    def folder(case, series):
        if layout == "gradient":
            p = root / "cohort" / "dicomweb" / "studies" / case / "series" / series / "instances"
        else:
            p = root / "cohort" / case / series
        p.mkdir(parents=True)
        return p

    folders = [folder(f"1.2.{i}", f"1.2.{i}0") for i in range(1, 7)]
    # An extra, missing series for an existing-output case remains ambiguous.
    folders.append(folders[-1].parent / "1.2.61" if layout == "segmed" else
                   folders[-1].parent.parent / "1.2.61" / "instances")
    missing = folders[4]
    missing.rmdir()
    for case in ["1.2.2", "1.2.6"]:
        target = out / "cohort" / case / "CT.nii.gz"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing CT")

    read_cases = []

    def read_img(path):
        read_cases.append(str(path))
        if "1.2.3" in path.parts:
            raise RuntimeError("read failed")
        return np.zeros((2, 2, 2)), {}

    def save_img(path, *args):
        path.write_bytes(b"mock CT")
        if "1.2.4" in path.parts:
            raise RuntimeError("save failed")

    monkeypatch.setattr(dataset.medio, "read_img", read_img)
    monkeypatch.setattr(dataset.medio, "save_img", save_img)
    monkeypatch.setattr(dataset, "normalize_scan_array", lambda scan: scan)
    merge = dataset.merge_case_series_choices
    merges = []

    def tracked_merge(choices, path):
        merges.append(threading.get_ident())
        return merge(choices, path)

    monkeypatch.setattr(dataset, "merge_case_series_choices", tracked_merge)
    assert dataset.process_dicom_folders(
        root, out, folders, max_workers=workers, show_progress=False,
        case_series_mapping_path=mapping,
    ) is None
    assert merges == [threading.get_ident()]
    assert json.loads(mapping.read_text()) == {"1.2.1": "1.2.10", "1.2.2": "1.2.20"}
    assert not any("1.2.2" in Path(p).parts or "1.2.6" in Path(p).parts for p in read_cases)
    output = capsys.readouterr().out
    assert "read failed" in output and "save failed" in output
    assert "multiple distinct selected series" in output


def test_existing_callers_leave_mapping_updates_disabled(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    folder = root / "cohort" / "1.2.1" / "1.2.10"
    folder.mkdir(parents=True)
    out = tmp_path / "output"
    target = out / "cohort" / "1.2.1" / "CT.nii.gz"
    target.parent.mkdir(parents=True)
    target.touch()

    def reject_merge(*args):
        raise AssertionError("Mapping must not be updated when disabled")

    monkeypatch.setattr(dataset, "merge_case_series_choices", reject_merge)
    assert dataset.process_dicom_folders(root, out, [folder], show_progress=False) is None


def test_missing_destination_is_not_created(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        dataset.merge_case_series_choices({"1.2.1": "1.2.10"}, path)
    assert not path.exists()
