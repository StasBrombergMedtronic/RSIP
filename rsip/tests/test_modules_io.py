import importlib
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

from rsip.src.data import AFFINE, FILENAME, IMG, PRED_SEG_INDICES
from rsip.src.utils.io import read_nifti, save_nifti_np


def _import_io_components():
    try:
        module = importlib.import_module("rsip.src.modules.io")
        typings = importlib.import_module("rsip.src.modules.typings")
        return module.ReadVolumes, module.WriteResults, module.ConvertCtVolumeToSample, typings.PipelineSample, module
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if not (
            missing.startswith("vtk")
            or missing.startswith("evo")
            or missing == "rsip.src.utils.vtk_visualizer"
        ):
            raise

    vtk_module = types.ModuleType("vtk")
    vtk_module.vtkPolyData = object
    sys.modules.setdefault("vtk", vtk_module)

    evo_module = types.ModuleType("evo")
    skeleton_graph_module = types.ModuleType("evo.skeleton_graph")
    volume_tree_module = types.ModuleType("evo.skeleton_graph.volume_tree")
    common_module = types.ModuleType("evo.common")
    ct_volume_data_module = types.ModuleType("evo.common.ct_volume_data")

    class DummyVolumeTree:
        def write(self, *_args, **_kwargs):
            return None

    class DummyCTVolumeDataLoader:
        def __init__(self, *args, **kwargs):
            self.volume = kwargs.get("volume")
            self.voxel_size = kwargs.get("voxel_size")
            self.origin = kwargs.get("origin")

        @classmethod
        def load(cls, *_args, **_kwargs):
            raise NotImplementedError("CTVolume loading is not used in this test.")

        def save(self, *_args, **_kwargs):
            raise NotImplementedError("CTVolume saving is not used in this test.")

    volume_tree_module.VolumeTree = DummyVolumeTree
    ct_volume_data_module.CTVolumeDataLoader = DummyCTVolumeDataLoader

    sys.modules.setdefault("evo", evo_module)
    sys.modules.setdefault("evo.skeleton_graph", skeleton_graph_module)
    sys.modules.setdefault("evo.skeleton_graph.volume_tree", volume_tree_module)
    sys.modules.setdefault("evo.common", common_module)
    sys.modules.setdefault("evo.common.ct_volume_data", ct_volume_data_module)

    visualizer_module = types.ModuleType("rsip.src.utils.vtk_visualizer")

    class DummyVisualizer:
        def add_mesh(self, *_args, **_kwargs):
            return None

        def add_points(self, *_args, **_kwargs):
            return None

        def add_lines(self, *_args, **_kwargs):
            return None

        def show(self):
            return None

    visualizer_module.Visualizer = DummyVisualizer
    sys.modules.setdefault("rsip.src.utils.vtk_visualizer", visualizer_module)

    module = importlib.import_module("rsip.src.modules.io")
    typings = importlib.import_module("rsip.src.modules.typings")
    return module.ReadVolumes, module.WriteResults, module.ConvertCtVolumeToSample, typings.PipelineSample, module


ReadVolumes, WriteResults, ConvertCtVolumeToSample, PipelineSample, io_module = _import_io_components()


def test_read_volumes_and_write_results_roundtrip_nifti():
    test_root = Path(__file__).parent
    temp_dir = Path(tempfile.mkdtemp(prefix="test_modules_io_", dir=test_root))

    try:
        input_array = np.arange(27, dtype=np.int16).reshape(3, 3, 3)
        affine = np.array(
            [
                [1.5, 0.0, 0.0, 10.0],
                [0.0, 2.0, 0.0, -5.0],
                [0.0, 0.0, 2.5, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        input_path = temp_dir / "input_scan.nii.gz"
        save_nifti_np(input_array, affine, None, input_path)

        sample = PipelineSample(volumes={IMG: str(input_path)})
        ReadVolumes(save_input_as_nifti=True)(sample)

        assert isinstance(sample.affine, torch.Tensor)
        assert torch.equal(sample.volumes[IMG], torch.as_tensor(input_array).unsqueeze(0))
        assert sample.volumes[FILENAME] == str(input_path)

        debug_input_path = input_path.parent / "input_scan.nii.gz"
        debug_input_volume, debug_input_affine = read_nifti(debug_input_path)
        assert torch.equal(debug_input_volume, torch.as_tensor(input_array, dtype=torch.float32).unsqueeze(0))
        assert torch.allclose(debug_input_affine.to(torch.float32), torch.as_tensor(affine))

        sample.attributes = {"case_id": "roundtrip"}
        sample.volumes[PRED_SEG_INDICES] = sample.volumes[IMG].clone()

        output_template = temp_dir / "{case_id}_pred_seg.npy"
        WriteResults(
            volume_filename_templates={PRED_SEG_INDICES: str(output_template)},
            save_debug_nifti=True,
            save_npy_array=True,
        )(sample)

        npy_path = temp_dir / "roundtrip_pred_seg.npy"
        nifti_path = temp_dir / "roundtrip_pred_seg.nii.gz"
        assert npy_path.exists()
        assert nifti_path.exists()

        npy_payload = np.load(npy_path, allow_pickle=True).item()
        assert np.array_equal(npy_payload["image"], input_array)
        assert np.allclose(npy_payload["affine"], affine)

        roundtrip_volume, roundtrip_affine = read_nifti(nifti_path)
        assert torch.equal(roundtrip_volume, torch.as_tensor(input_array, dtype=torch.float32).unsqueeze(0))
        assert torch.allclose(roundtrip_affine.to(torch.float32), torch.as_tensor(affine))

        assert torch.equal(sample.volumes[PRED_SEG_INDICES], torch.as_tensor(input_array).unsqueeze(0))
        assert torch.allclose(sample.affine.to(torch.float32), torch.as_tensor(affine))
        assert AFFINE not in sample.volumes
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_convert_ct_volume_to_sample_uses_volume_converter(monkeypatch):
    volume = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    affine = torch.eye(4)

    monkeypatch.setattr(
        io_module,
        "convert_ctvolume_to_volume_and_affine",
        lambda ctvolume: (volume, affine),
    )

    sample = ConvertCtVolumeToSample()(object())

    assert isinstance(sample, PipelineSample)
    assert torch.equal(sample.volumes[IMG], volume)
    assert torch.equal(sample.affine, affine)


def test_convert_ct_volume_to_sample_restores_medtronic_hu(monkeypatch):
    volume = torch.tensor([0, 1023, 1623], dtype=torch.uint16).reshape(1, 1, 1, 3)
    affine = torch.eye(4)

    monkeypatch.setattr(
        io_module,
        "convert_ctvolume_to_volume_and_affine",
        lambda ctvolume: (volume, affine),
    )

    sample = ConvertCtVolumeToSample()(object())

    assert sample.volumes[IMG].dtype == torch.float32
    assert torch.equal(
        sample.volumes[IMG],
        torch.tensor([-1023.0, 0.0, 600.0]).reshape(1, 1, 1, 3),
    )


def test_sample_to_volume_tree_and_array_writes_debug_outputs(tmp_path, monkeypatch):
    writes = []

    class DummyTree:
        def write(self, filename):
            writes.append(filename)

    saved = {}
    monkeypatch.setattr(
        io_module,
        "save_nifti_np",
        lambda array, affine, header, path: saved.update(array=array.copy(), affine=affine, path=path),
    )

    sample = PipelineSample(
        volumes={PRED_SEG_INDICES: torch.ones(1, 2, 2, 2)},
        affine=torch.eye(4),
    )
    sample.vessel_volume_trees = DummyTree()

    tree, array = io_module.SampleToVolumeTreeAndArray(save_input_as_nifti_dir=tmp_path)(sample)

    assert tree is sample.vessel_volume_trees
    assert array.shape == (2, 2, 2)
    assert saved["path"] == tmp_path / "vessel_segmentation.nii.gz"
    assert writes == [tmp_path / "skeleton_graph_128.graph"]


def test_show_results_starts_and_stops_visualization_process(monkeypatch):
    started = []
    stopped = []

    class DummyProcess:
        def __init__(self, target, kwargs):
            self.target = target
            self.kwargs = kwargs

        def start(self):
            started.append((self.target, self.kwargs))

        def terminate(self):
            stopped.append("terminate")

        def kill(self):
            stopped.append("kill")

    monkeypatch.setattr(io_module, "Process", DummyProcess)

    sample = PipelineSample(
        volumes={
            PRED_SEG_INDICES: torch.ones(1, 2, 2, 2),
            io_module.LUNGS_SEG_INDICES: torch.ones(1, 2, 2, 2),
        },
        affine=torch.eye(4),
    )
    sample.centerlines = {io_module.RAW_CENTERLINES: {1: np.array([[0.0, 0.0, 0.0]])}, io_module.SMOOTH_CENTERLINES: {1: np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])}}

    viewer = io_module.ShowResults()
    viewer(sample)

    assert len(started) == 1
    viewer.close()
    assert stopped == ["terminate", "kill"]


def test_worker_and_volume_to_mesh_forward_to_visualizer(monkeypatch):
    calls = []

    class DummyVisualizer:
        def add_mesh(self, *args, **kwargs):
            calls.append(("mesh", args, kwargs))
            return "mesh-result"

        def add_points(self, *args, **kwargs):
            calls.append(("points", args, kwargs))

        def add_lines(self, *args, **kwargs):
            calls.append(("lines", args, kwargs))

        def show(self):
            calls.append(("show", (), {}))

    monkeypatch.setattr(io_module, "Visualizer", DummyVisualizer)

    io_module._worker(
        vessels=np.ones((2, 2, 2), dtype=np.uint8),
        head=np.ones((2, 2, 2), dtype=np.uint8),
        affine=np.eye(4),
        raw_centerlines={1: np.array([[0.0, 0.0, 0.0]])},
        smooth_centerlines={1: np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])},
    )

    mesh = io_module._volume_to_mesh(torch.ones(1, 2, 2, 2), torch.eye(4), (1.0, 0.0, 0.0), 0.5)

    assert any(call[0] == "mesh" for call in calls)
    assert any(call[0] == "points" for call in calls)
    assert any(call[0] == "lines" for call in calls)
    assert any(call[0] == "show" for call in calls)
    assert mesh == "mesh-result"
