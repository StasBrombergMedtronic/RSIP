from types import SimpleNamespace

import pytest
import torch

from rsip.src.data import AFFINE, IMG, PRED_SEG_INDICES, PRED_SEG_PROBS
from rsip.src.modules import segmentation as segmentation_module
from rsip.src.modules.segmentation import SegmentationPipeline
from rsip.src.modules.typings import PipelineSample


def _cfg(
    *,
    orientation="RAS",
    spacing=(1.0, 1.0, 1.0),
    names=("lung_tissue_seg.nii.gz", "vessel_seg.nii.gz"),
    binary_mode=False,
):
    return SimpleNamespace(
        data=SimpleNamespace(
            orientation=orientation,
            spacing=spacing,
            patch_size=(2, 2, 2),
            segmentation_fnames=tuple(names),
        ),
        infer=SimpleNamespace(
            min_blob_size_mmc=None,
            background_down_weight_factor=1.0,
        ),
        train=SimpleNamespace(binary_mode=binary_mode),
    )


def _identity_normalizers(monkeypatch):
    monkeypatch.setattr(
        segmentation_module,
        "normalize_orientation",
        lambda sample, _orientation: (sample, lambda tensor: tensor),
    )
    monkeypatch.setattr(
        segmentation_module,
        "normalize_spacing",
        lambda sample, _spacing: (sample, lambda tensor: tensor),
    )
    monkeypatch.setattr(segmentation_module, "standardize_HU_values", lambda tensor, device: tensor)


class DummyMemoryTracker:
    def __init__(self, _device):
        self.notes = 0

    def start_case(self):
        return None

    def note_gpu_process_memory(self):
        self.notes += 1

    def format_summary(self):
        return "Prediction process sampled peak memory | CPU RSS=0.00GiB | GPU=n/a"


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(()))
        self.moved_to = None

    def to(self, device):
        self.moved_to = torch.device(device)
        return self


def _patch_runtime(monkeypatch):
    _identity_normalizers(monkeypatch)
    monkeypatch.setattr(segmentation_module, "PredictionMemoryTracker", DummyMemoryTracker)
    monkeypatch.setattr(segmentation_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(segmentation_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(segmentation_module.torch.cuda, "mem_get_info", lambda: (2 * 1024**3, 4 * 1024**3))
    monkeypatch.setattr(segmentation_module.torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(segmentation_module.torch.cuda, "memory_reserved", lambda: 0)


def test_sync_postprocessing_flags_warns_when_lesion_split_is_ineffective(caplog):
    SegmentationPipeline(0, compute_centerlines=False, split_lesions_to_ccs=True, perform_postprocessing=False)

    assert "Lesions will not be split" in caplog.text


def test_predict_on_bbox_places_cropped_prediction_back_into_full_volume(monkeypatch):
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._device = "cpu"
    preprocessed = {IMG: torch.zeros((1, 4, 4, 4)), AFFINE: torch.eye(4)}

    def fake_predict(_model, cropped_sample, **kwargs):
        assert cropped_sample[IMG].shape == (1, 2, 2, 2)
        assert kwargs["device"] == "cpu"
        return torch.ones((1, 2, 2, 2), dtype=torch.uint8), torch.ones((2, 2, 2, 2), dtype=torch.float32)

    monkeypatch.setattr(segmentation_module, "predict_on_preprocessed_sample", fake_predict)

    pred_indices, pred_probs = pipeline._predict_on_bbox(
        object(),
        preprocessed,
        (slice(1, 3), slice(0, 2), slice(2, 4)),
        patch_size=(2, 2, 2),
        min_blob_size_mmc=None,
        background_down_weight_factor=1.0,
        binary_mode=False,
    )

    assert pred_indices.sum().item() == 8
    assert pred_indices[0, 1, 0, 2].item() == 1
    assert pred_probs[:, 1:3, 0:2, 2:4].sum().item() == 16
    assert pred_probs[:, 0, :, :].sum().item() == 0


def test_model_loading_guards_and_mismatch_errors(monkeypatch):
    pipeline = SegmentationPipeline(0)
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded()

    with pytest.raises(TypeError, match="without any model"):
        SegmentationPipeline(0)._ensure_models_loaded()

    mismatch_orientation = SegmentationPipeline(0)
    mismatch_orientation.set_main_model(_cfg(orientation="RAS"), object())
    mismatch_orientation.add_model(_cfg(orientation="LPS"), object(), name="extra")
    orientation_cfgs = iter([(object(), _cfg(orientation="RAS")), (object(), _cfg(orientation="LPS"))])
    mismatch_orientation._possibly_load_model_and_config = lambda *_args, **_kwargs: next(orientation_cfgs)
    with pytest.raises(ValueError, match="different orientations"):
        mismatch_orientation._ensure_models_loaded()

    mismatch_spacing = SegmentationPipeline(0)
    mismatch_spacing.set_main_model(_cfg(spacing=(1, 1, 1)), object())
    mismatch_spacing.add_model(_cfg(spacing=(2, 1, 1)), object(), name="extra")
    spacing_cfgs = iter([(object(), _cfg(spacing=(1, 1, 1))), (object(), _cfg(spacing=(2, 1, 1)))])
    mismatch_spacing._possibly_load_model_and_config = lambda *_args, **_kwargs: next(spacing_cfgs)
    with pytest.raises(ValueError, match="different spacing"):
        mismatch_spacing._ensure_models_loaded()

    loaded_model = object()
    loaded_cfg = _cfg()

    class FakeConfig:
        @classmethod
        def from_path(cls, path, **kwargs):
            assert path == "config.json"
            assert kwargs == {"data.orientation": "RAS"}
            return loaded_cfg

    class FakeSegmentationModule:
        @classmethod
        def load_from_checkpoint(cls, path, device):
            assert path == "model.ckpt"
            assert device == "cuda:0"
            return loaded_model

    monkeypatch.setattr(segmentation_module, "Config", FakeConfig)
    monkeypatch.setattr(segmentation_module, "SegmentationModule", FakeSegmentationModule)

    path_pipeline = SegmentationPipeline(0)
    assert path_pipeline._possibly_load_model_and_config(
        "config.json",
        "model.ckpt",
        **{"data.orientation": "RAS"},
    ) == (loaded_model, loaded_cfg)

    class ReplaceableConfig(FakeConfig):
        def replace(self, **kwargs):
            assert kwargs == {"infer.min_blob_size_mmc": 2.0}
            return loaded_cfg

    model_instance = FakeSegmentationModule()
    assert path_pipeline._possibly_load_model_and_config(
        ReplaceableConfig(),
        model_instance,
        **{"infer.min_blob_size_mmc": 2.0},
    ) == (model_instance, loaded_cfg)


def test_ensure_models_on_device_moves_models_with_cpu_parameters():
    model = DummyModel()
    pipeline = SegmentationPipeline(0)
    pipeline._model_entries = [(model, _cfg(), "main")]

    pipeline._ensure_models_on_device()

    assert model.moved_to == torch.device("cuda:0")


def test_pipeline_call_covers_bbox_postprocessing_and_centerlines(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(0, compute_centerlines=True, split_lesions_to_ccs=True, perform_postprocessing=True)
    pipeline._additional_model_specs.append((_cfg(), object(), "extra", {}))
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None

    pred_indices = torch.zeros((1, 3, 3, 3), dtype=torch.uint8)
    pred_indices[0, 1, 1, 1] = 1
    pred_indices[0, 1, 1, 2] = 2
    pred_probs = torch.zeros((3, 3, 3, 3), dtype=torch.float32)
    pred_probs[0] = 1.0
    pred_probs[1, 1, 1, 1] = 1.0
    pred_probs[2, 1, 1, 2] = 1.0
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (pred_indices.clone(), pred_probs.clone())
    pipeline._lung_bbox_planner = SimpleNamespace(
        derive_from_main=lambda *_args, **_kwargs: (
            (slice(1, 2), slice(1, 2), slice(1, 3)),
            torch.ones((1, 3, 3, 3), dtype=torch.uint8),
        )
    )

    postprocess_calls = []

    def fake_post_process(sample, names, split_lesions_to_ccs, binary_mode, *, precomputed_lung_mask, device):
        postprocess_calls.append((list(names), split_lesions_to_ccs, binary_mode, precomputed_lung_mask.shape, device))
        return sample

    class FakeLungPathsFinder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self, image, vessels_pred, affine, *, lung_seg):
            assert image.shape == (3, 3, 3)
            assert vessels_pred[1, 1, 2]
            assert lung_seg[1, 1, 1]
            assert affine.shape == (4, 4)
            return {"volume_tree": "fake-tree"}

    monkeypatch.setattr(segmentation_module, "post_process_segmentation", fake_post_process)
    monkeypatch.setattr(segmentation_module, "LungPathsFinder", FakeLungPathsFinder)

    sample = PipelineSample(volumes={IMG: torch.zeros((1, 3, 3, 3), dtype=torch.float32)}, affine=torch.eye(4))
    pipeline(sample)

    assert postprocess_calls == [
        (["lung_tissue_seg.nii.gz", "vessel_seg.nii.gz"], True, False, (1, 3, 3, 3), "cuda:0")
    ]
    assert sample.vessel_volume_trees == "fake-tree"


def test_pipeline_call_warns_when_bbox_cannot_be_derived(monkeypatch, caplog):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(0, compute_centerlines=False, perform_postprocessing=True)
    pipeline._additional_model_specs.append((_cfg(), object(), "extra", {}))
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
        torch.zeros((3, 2, 2, 2), dtype=torch.float32),
    )
    pipeline._lung_bbox_planner = SimpleNamespace(derive_from_main=lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(segmentation_module, "post_process_segmentation", lambda sample, *_args, **_kwargs: sample)

    pipeline(PipelineSample(volumes={IMG: torch.zeros((1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4)))

    assert "Unable to derive lung bounding box" in caplog.text


def test_pipeline_call_exposes_merged_segmentation_fnames(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(0, compute_centerlines=False, perform_postprocessing=False)
    pipeline._model_entries = [
        (object(), _cfg(names=("lung_tissue_seg.nii.gz", "vessels_seg.nii.gz")), "main"),
        (object(), _cfg(names=("lesions_seg.nii.gz",)), "lesions"),
    ]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None

    outputs = iter([
        (
            torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
            torch.zeros((3, 2, 2, 2), dtype=torch.float32),
        ),
        (
            torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
            torch.zeros((2, 2, 2, 2), dtype=torch.float32),
        ),
    ])

    main_indices, main_probs = next(outputs)
    main_indices[0, 0, 0, 0] = 2
    main_probs[0] = 1.0
    main_probs[2, 0, 0, 0] = 1.0
    main_probs[0, 0, 0, 0] = 0.0

    lesion_indices, lesion_probs = next(outputs)
    lesion_indices[0, 1, 1, 1] = 1
    lesion_probs[0] = 1.0
    lesion_probs[1, 1, 1, 1] = 1.0
    lesion_probs[0, 1, 1, 1] = 0.0

    outputs = iter([(main_indices, main_probs), (lesion_indices, lesion_probs)])
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: next(outputs)

    sample = PipelineSample(volumes={IMG: torch.zeros((1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4))
    pipeline(sample)

    assert sample.segmentation_fnames == (
        "lung_tissue_seg.nii.gz",
        "vessels_seg.nii.gz",
        "lesions_seg.nii.gz",
    )


def test_pipeline_call_raises_when_merger_produces_no_outputs(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
        torch.zeros((2, 2, 2, 2), dtype=torch.float32),
    )
    pipeline._output_merger = SimpleNamespace(merge=lambda *_args, **_kwargs: (None, None, []))

    with pytest.raises(RuntimeError, match="No model outputs"):
        pipeline(PipelineSample(volumes={IMG: torch.zeros((1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4)))


def test_pipeline_call_logs_gpu_cleanup_errors(monkeypatch, caplog):
    _patch_runtime(monkeypatch)
    monkeypatch.setattr(
        segmentation_module.torch.cuda,
        "empty_cache",
        lambda: (_ for _ in ()).throw(RuntimeError("cleanup failed")),
    )
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
        torch.zeros((2, 2, 2, 2), dtype=torch.float32),
    )

    pipeline(PipelineSample(volumes={IMG: torch.zeros((1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4)))

    assert "Error during GPU memory cleanup" in caplog.text
