from pathlib import Path
import types

import numpy as np
import pytest
import torch

from rsip.src.utils import io


def test_get_available_disk_bytes_uses_closest_existing_ancestor(tmp_path, monkeypatch):
    queried = {}

    def fake_disk_usage(path):
        queried["path"] = Path(path)
        return types.SimpleNamespace(free=12345)

    monkeypatch.setattr(io.shutil, "disk_usage", fake_disk_usage)

    nested_path = tmp_path / "missing" / "deep" / "file.nii.gz"

    free_bytes = io._get_available_disk_bytes(nested_path)

    assert free_bytes == 12345
    assert queried["path"] == tmp_path


def test_get_available_disk_bytes_falls_back_to_cwd_for_rootless_path(monkeypatch):
    queried = {}

    class NeverExistsPath(type(Path())):
        def exists(self):
            return False

    def fake_disk_usage(path):
        queried["path"] = Path(path)
        return types.SimpleNamespace(free=6789)

    monkeypatch.setattr(io.Path, "cwd", lambda: Path("/workspace"))
    monkeypatch.setattr(io.shutil, "disk_usage", fake_disk_usage)

    free_bytes = io._get_available_disk_bytes(NeverExistsPath("/"))

    assert free_bytes == 6789
    assert queried["path"] == Path("/workspace")


def test_write_nparray_saves_numpy_payload(tmp_path):
    filename = tmp_path / "array.npy"
    image = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    affine = torch.eye(4, dtype=torch.float32)

    io.write_nparray(filename, image, affine)

    payload = np.load(filename, allow_pickle=True).item()
    assert np.array_equal(payload["image"], image.squeeze(0).numpy())
    assert np.array_equal(payload["affine"], affine.numpy())


def test_write_nparray_rejects_non_4d_tensor(tmp_path):
    with pytest.raises(ValueError, match="4 dimensions"):
        io.write_nparray(tmp_path / "array.npy", torch.ones(2, 2, 2), torch.eye(4))


def test_load_nifti_np_reorients_to_ial(tmp_path):
    path = tmp_path / "scan.nii.gz"
    data = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    io.save_nifti_np(data, affine, None, path)

    loaded, loaded_affine, header = io.load_nifti_np(path, IAL_orientation=True)

    assert loaded.shape == data.shape
    assert loaded_affine.shape == (4, 4)
    assert header is not None


def test_write_nifti_handles_5d_input_and_low_disk_warning(tmp_path, monkeypatch, capsys):
    captured = {}

    class DummyWriter:
        def __init__(self, output_dtype=None):
            captured["output_dtype"] = output_dtype

        def set_data_array(self, image, channel_dim=None):
            captured["image"] = image
            captured["channel_dim"] = channel_dim

        def set_metadata(self, metadata, resample=False):
            captured["metadata"] = metadata
            captured["resample"] = resample

        def write(self, filename):
            captured["filename"] = filename

    monkeypatch.setattr(io, "NibabelWriter", DummyWriter)
    monkeypatch.setattr(io, "_get_available_disk_bytes", lambda _path: io._MIN_FREE_BYTES - 1)

    filename = tmp_path / "nested" / "scan.nii.gz"
    image = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2)
    affine = torch.eye(4, dtype=torch.float32)

    io.write_nifti(filename, image, affine, dtype=torch.int16)

    out = capsys.readouterr().out
    assert "less than 1 GB free" in out
    assert captured["channel_dim"] == 0
    assert captured["image"].shape == (2, 2, 2)
    assert captured["image"].dtype == np.int16
    assert captured["metadata"][io.MetaKeys.AFFINE].shape == (4, 4)
    assert captured["metadata"][io.MetaKeys.SPACE] == io.SpaceKeys.RAS
    assert captured["resample"] is False
    assert captured["filename"] == str(filename)
    assert filename.parent.exists()


def test_write_nifti_rejects_invalid_tensor_shape(tmp_path):
    with pytest.raises(ValueError, match="4 dimensions"):
        io.write_nifti(tmp_path / "scan.nii.gz", torch.ones(2, 2, 2), torch.eye(4))


def test_read_nifti_unsqueezes_3d_image(monkeypatch):
    class DummyReader:
        def read(self, filename):
            assert filename == "scan.nii.gz"
            return "img_obj"

        def get_data(self, img_obj):
            assert img_obj == "img_obj"
            return np.arange(8).reshape(2, 2, 2), {io.MetaKeys.AFFINE: np.eye(4)}

    monkeypatch.setattr(io, "NibabelReader", DummyReader)

    image, affine = io.read_nifti("scan.nii.gz")

    assert tuple(image.shape) == (1, 2, 2, 2)
    assert torch.equal(affine, torch.eye(4, dtype=affine.dtype))


def test_read_nifti_rejects_non_3d_image(monkeypatch):
    class DummyReader:
        def read(self, _filename):
            return "img_obj"

        def get_data(self, _img_obj):
            return np.zeros((2, 2, 2, 2)), {io.MetaKeys.AFFINE: np.eye(4)}

    monkeypatch.setattr(io, "NibabelReader", DummyReader)

    with pytest.raises(ValueError, match="3 dimensions"):
        io.read_nifti("scan.nii.gz")


def test_convert_ctvolume_to_volume_and_affine_handles_big_endian_input():
    ctvol = types.SimpleNamespace(
        volume=np.array(np.arange(8).reshape(2, 2, 2), dtype=">i2"),
        voxel_size=(1.5, 2.0, 2.5),
        origin=(10.0, 20.0, 30.0),
    )

    volume, affine = io.convert_ctvolume_to_volume_and_affine(ctvol)

    expected_affine = torch.tensor(
        [
            [0.0, 0.0, -2.5, 10.0],
            [0.0, 2.0, 0.0, 20.0],
            [-1.5, 0.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=affine.dtype,
    )
    assert tuple(volume.shape) == (1, 2, 2, 2)
    assert volume.dtype == torch.int16
    assert torch.equal(affine, expected_affine)


def test_convert_ctvolume_to_volume_and_affine_rejects_non_3d_volume():
    ctvol = types.SimpleNamespace(
        volume=np.zeros((2, 2, 2, 2), dtype=np.int16),
        voxel_size=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError, match="3 dimensions"):
        io.convert_ctvolume_to_volume_and_affine(ctvol)


def test_read_ctvolume_delegates_to_loader_and_converter(monkeypatch):
    loaded = object()
    monkeypatch.setattr(io.CTVolumeDataLoader, "load", lambda filename: loaded)
    monkeypatch.setattr(io, "convert_ctvolume_to_volume_and_affine", lambda ctvol: ("volume", ctvol))

    assert io.read_ctvolume("case.ctvolume") == ("volume", loaded)


def test_write_ctvolume_requires_affine_or_spacing_origin(tmp_path):
    with pytest.raises(ValueError, match="either affine or voxel_size with origin"):
        io.write_ctvolume(tmp_path / "case.ctvolume", np.zeros((2, 2, 2), dtype=np.int16))


def test_write_ctvolume_rejects_torch_input_for_big_endian(tmp_path):
    with pytest.raises(ValueError, match="only supported for numpy arrays"):
        io.write_ctvolume(
            tmp_path / "case.ctvolume",
            torch.ones(1, 2, 2, 2),
            voxel_size=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            to_big_endian_u2=True,
        )


def test_write_ctvolume_rejects_non_4d_torch_image(tmp_path):
    with pytest.raises(ValueError, match="4 dimensions"):
        io.write_ctvolume(
            tmp_path / "case.ctvolume",
            torch.ones(2, 2, 2),
            voxel_size=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )


def test_write_ctvolume_uses_affine_and_big_endian_conversion(tmp_path, monkeypatch):
    captured = {}

    class DummyCTVolumeDataLoader:
        def __init__(self, volume, voxel_size, origin):
            captured["volume"] = volume
            captured["voxel_size"] = voxel_size
            captured["origin"] = origin

        def save(self, filename):
            captured["filename"] = filename

    monkeypatch.setattr(io, "CTVolumeDataLoader", DummyCTVolumeDataLoader)

    image = np.array([[[-5, 0], [5, 10]], [[15, 20], [25, 30]]], dtype=np.int16)
    affine = np.array(
        [
            [1.5, 0.0, 0.0, 11.0],
            [0.0, 2.0, 0.0, 12.0],
            [0.0, 0.0, 2.5, 13.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    filename = tmp_path / "case.ctvolume"

    io.write_ctvolume(filename, image, affine=affine, to_big_endian_u2=True)

    assert captured["volume"].dtype == np.dtype(">u2")
    assert captured["volume"].min() == 0
    assert captured["voxel_size"] == (1.5, 2.0, 2.5)
    assert captured["origin"] == (11.0, 12.0, 13.0)
    assert captured["filename"] == filename


def test_write_ctvolume_accepts_torch_image_and_affine(tmp_path, monkeypatch):
    captured = {}

    class DummyCTVolumeDataLoader:
        def __init__(self, volume, voxel_size, origin):
            captured["volume"] = volume
            captured["voxel_size"] = voxel_size
            captured["origin"] = origin

        def save(self, filename):
            captured["filename"] = filename

    monkeypatch.setattr(io, "CTVolumeDataLoader", DummyCTVolumeDataLoader)

    image = torch.ones(1, 2, 2, 2)
    affine = torch.diag(torch.tensor([2.0, 3.0, 4.0, 1.0]))

    io.write_ctvolume(tmp_path / "case.ctvolume", image, affine=affine)

    assert captured["volume"].shape == (2, 2, 2)
    assert captured["voxel_size"] == (2.0, 3.0, 4.0)


def test_write_json_and_lines_roundtrip(tmp_path):
    json_path = tmp_path / "nested" / "payload.json"
    txt_path = tmp_path / "nested" / "lines.txt"

    io.write_json(json_path, {"b": 1, "a": [1, 2]}, sort_keys=True)
    io.write_lines(txt_path, [3, 1, 2], sort=True)

    assert json_path.exists()
    assert io.read_lines(txt_path) == ["1", "2", "3"]
    assert json_path.read_text() == '{\n    "a": [\n        1,\n        2\n    ],\n    "b": 1\n}'


def test_read_scans_reads_volumes_and_affine(monkeypatch):
    affine = torch.eye(4)
    monkeypatch.setattr(io, "read_nifti", lambda filename: (torch.ones(1, 2, 2, 2), affine.clone()))
    monkeypatch.setattr(io, "read_ctvolume", lambda filename: (torch.zeros(1, 2, 2, 2), affine.clone()))

    sample = {"img": "scan.nii.gz", "mask": "ctvolume"}

    result = io.read_scans(sample, affine_key="affine")

    assert torch.equal(result["img"], torch.ones(1, 2, 2, 2))
    assert torch.equal(result["mask"], torch.zeros(1, 2, 2, 2))
    assert torch.equal(result["affine"], affine)
    assert result["filename"] == "ctvolume"


def test_read_scans_rejects_unsupported_suffix():
    with pytest.raises(ValueError, match="Unsupported file format"):
        io.read_scans({"img": "scan.mha"})


def test_read_scans_rejects_shape_mismatch(monkeypatch):
    volumes = {
        "a.nii.gz": torch.ones(1, 2, 2, 2),
        "b.nii": torch.ones(1, 3, 2, 2),
    }
    monkeypatch.setattr(io, "read_nifti", lambda filename: (volumes[filename], torch.eye(4)))

    with pytest.raises(RuntimeError, match="different shapes"):
        io.read_scans({"a": "a.nii.gz", "b": "b.nii"})


def test_read_scans_rejects_affine_mismatch(monkeypatch):
    affines = {
        "a.nii.gz": torch.eye(4),
        "b.nii.gz": torch.diag(torch.tensor([2.0, 1.0, 1.0, 1.0])),
    }
    monkeypatch.setattr(
        io,
        "read_nifti",
        lambda filename: (torch.ones(1, 2, 2, 2), affines[filename]),
    )

    with pytest.raises(RuntimeError, match="different affine matrices"):
        io.read_scans({"a": "a.nii.gz", "b": "b.nii.gz"}, affine_key="affine")


def test_write_nifties_and_np_arrays_delegate_per_key(monkeypatch):
    nifti_calls = []
    np_calls = []

    monkeypatch.setattr(
        io,
        "write_nifti",
        lambda filename, image, affine, dtype=torch.float32: nifti_calls.append((filename, image.shape, affine.shape, dtype)),
    )
    monkeypatch.setattr(
        io,
        "write_nparray",
        lambda filename, image, affine: np_calls.append((filename, image.shape, affine.shape)),
    )

    sample = {
        "img": torch.ones(1, 2, 2, 2),
        "mask": torch.zeros(1, 2, 2, 2),
        "affine": torch.eye(4),
    }
    filenames = {"img": "img.nii.gz", "mask": "mask.nii.gz"}

    io.write_nifties(filenames, sample, affine_key="affine", dtypes={"mask": torch.uint8})
    io.write_np_arrays(filenames, sample, affine_key="affine")

    assert nifti_calls == [
        ("img.nii.gz", torch.Size([1, 2, 2, 2]), torch.Size([4, 4]), torch.float32),
        ("mask.nii.gz", torch.Size([1, 2, 2, 2]), torch.Size([4, 4]), torch.uint8),
    ]
    assert np_calls == [
        ("img.nii.gz", torch.Size([1, 2, 2, 2]), torch.Size([4, 4])),
        ("mask.nii.gz", torch.Size([1, 2, 2, 2]), torch.Size([4, 4])),
    ]


def test_write_np_arrays_rejects_shape_mismatch():
    sample = {
        "img": torch.ones(1, 2, 2, 2),
        "mask": torch.ones(1, 3, 2, 2),
        "affine": torch.eye(4),
    }

    with pytest.raises(ValueError, match="different shapes"):
        io.write_np_arrays({"img": "img.npy", "mask": "mask.npy"}, sample, affine_key="affine")


def test_read_centerlines_parses_segments_and_skips_malformed(tmp_path, capsys):
    path = tmp_path / "centerlines.txt"
    path.write_text("{{1,2,3},{bad}},\n{{4,5,6}}")

    points = io.read_centerlines(path)

    assert np.array_equal(points, np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [4.0, 5.0, 6.0]]))
    assert "Skipping malformed coordinate" in capsys.readouterr().out


def test_write_nifties_rejects_shape_mismatch():
    sample = {
        "img": torch.ones(1, 2, 2, 2),
        "mask": torch.ones(1, 3, 2, 2),
        "affine": torch.eye(4),
    }

    with pytest.raises(ValueError, match="different shapes"):
        io.write_nifties({"img": "img.nii.gz", "mask": "mask.nii.gz"}, sample, affine_key="affine")


def test_load_pretrained_model_weights_filters_mismatched_shapes(monkeypatch, tmp_path, capsys):
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "state_dict": {
                "weight": torch.ones(2, 2),
                "bias": torch.ones(3),
                "extra": torch.ones(1),
            }
        },
        checkpoint_path,
    )

    model = torch.nn.Linear(2, 2)
    original_bias = model.bias.detach().clone()

    class DummyModel:
        def get_local_copy(self, raise_on_error=True, extract_archive=True):
            assert raise_on_error is True
            assert extract_archive is True
            return str(checkpoint_path)

    class DummyTask:
        def get_models(self):
            return {"output": [DummyModel()]}

    class DummyClearMLTask:
        @staticmethod
        def get_tasks(project_name, task_name, allow_archived):
            assert project_name == "Segmentation"
            assert task_name == "^exp-name$"
            assert allow_archived is False
            return [DummyTask()]

    monkeypatch.setitem(__import__("sys").modules, "clearml", types.SimpleNamespace(Task=DummyClearMLTask))

    io.load_pretrained_model_weights(model, "exp-name")

    out = capsys.readouterr().out
    assert "Excluded 2 parameter(s)" in out
    assert "Shape mismatches detected" in out
    assert "Successfully loaded pretrained weights" in out
    assert torch.equal(model.weight.detach(), torch.ones_like(model.weight))
    assert torch.equal(model.bias.detach(), original_bias)


def test_load_pretrained_model_weights_validates_task_and_model_counts(monkeypatch):
    class DummyClearMLTask:
        @staticmethod
        def get_tasks(project_name, task_name, allow_archived):
            return []

    monkeypatch.setitem(__import__("sys").modules, "clearml", types.SimpleNamespace(Task=DummyClearMLTask))

    with pytest.raises(ValueError, match='Found 0 tasks with name "missing-exp"'):
        io.load_pretrained_model_weights(torch.nn.Linear(2, 2), "missing-exp")

    class NoModelsTask:
        def get_models(self):
            return {"output": []}

    class MultiModelTask:
        def get_models(self):
            return {"output": [object(), object()]}

    class OneTaskClearML:
        task = NoModelsTask()

        @staticmethod
        def get_tasks(project_name, task_name, allow_archived):
            return [OneTaskClearML.task]

    monkeypatch.setitem(__import__("sys").modules, "clearml", types.SimpleNamespace(Task=OneTaskClearML))

    with pytest.raises(FileNotFoundError, match="No saved models"):
        io.load_pretrained_model_weights(torch.nn.Linear(2, 2), "no-models")

    OneTaskClearML.task = MultiModelTask()
    with pytest.raises(TypeError, match="Multiple models"):
        io.load_pretrained_model_weights(torch.nn.Linear(2, 2), "multi-models")


def test_load_pretrained_model_weights_reports_unexpected_keys(monkeypatch, tmp_path, capsys):
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({"weight": torch.ones(1)}, checkpoint_path)

    class DummyModel:
        def get_local_copy(self, raise_on_error=True, extract_archive=True):
            return str(checkpoint_path)

    class DummyTask:
        def get_models(self):
            return {"output": [DummyModel()]}

    class DummyClearMLTask:
        @staticmethod
        def get_tasks(project_name, task_name, allow_archived):
            return [DummyTask()]

    class DummyModule(torch.nn.Module):
        def state_dict(self):
            return {"weight": torch.zeros(1)}

        def load_state_dict(self, state_dict, strict=False):
            return ["missing"], ["unexpected"]

    monkeypatch.setitem(__import__("sys").modules, "clearml", types.SimpleNamespace(Task=DummyClearMLTask))

    io.load_pretrained_model_weights(DummyModule(), "exp-name")

    out = capsys.readouterr().out
    assert "Missing keys" in out
    assert "Unexpected keys" in out
