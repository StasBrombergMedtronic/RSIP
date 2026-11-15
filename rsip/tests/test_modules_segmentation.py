from types import SimpleNamespace

import pytest
import torch

from rsip.src.data import AFFINE, IMG, PRED_SEG_INDICES, PRED_SEG_PROBS, PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP
from rsip.src.data.prepare import normalize_spacing as real_normalize_spacing
from rsip.src.modules import segmentation as segmentation_module
from rsip.src.modules.segmentation import SegmentationPipeline
from rsip.src.modules.typings import PipelineSample


def _cfg(
    *,
    orientation="RAS",
    spacing=(1.0, 1.0, 1.0),
    minimum_inference_spacing=None,
    names=("lung_tissue_seg.nii.gz", "vessel_seg.nii.gz"),
    binary_mode=False,
):
    num_segmentation_channels = 1 if binary_mode else len(names) + 1
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            orientation=orientation,
            spacing=spacing,
            patch_size=(2, 2, 2),
            segmentation_fnames=tuple(names),
            context_patch_scale=(1.0, 1.0, 1.0),
        ),
        infer=SimpleNamespace(
            min_blob_size_mmc=None,
            minimum_inference_spacing=minimum_inference_spacing,
            segmentation_weights=[1.0] * num_segmentation_channels,
        ),
        train=SimpleNamespace(
            lr=0.001,
            ignore_empty_channels=False,
            deep_supervision_weight_mode=None,
            weight_decay=0.0,
            smooth_gt_masks=False,
            binary_mode=binary_mode,
        ),
        net=SimpleNamespace(
            net_type="DynUNet",
            net_kwargs={"filters": [4, 8]},
            additional_input_channels=(),
            auxiliary_output_channels=0,
        ),
    )
    cfg.num_segmentation_channels = num_segmentation_channels
    cfg.num_output_channels = num_segmentation_channels + \
        cfg.net.auxiliary_output_channels
    return cfg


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
    monkeypatch.setattr(segmentation_module,
                        "standardize_HU_values", lambda tensor, device: tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CuPy/CUDA')
@pytest.mark.parametrize('orientation', ['RAS', 'LPS', 'IPL'])
@pytest.mark.parametrize('source_location', ['volumes', 'attributes'])
def test_airway_pipeline_filters_edges_with_sibling_lung_mask(
        tmp_path, monkeypatch, orientation, source_location):
    import nibabel as nib
    import numpy as np
    from rsip.src.data import FILENAME

    shape = (48, 48, 128)
    lung = np.zeros(shape, dtype=np.uint8)
    lung[8:18, 14:30, 10:118] = 1
    nib.save(nib.Nifti1Image(lung, np.eye(4)), tmp_path / 'lung_tissue_seg.nii.gz')
    airway = torch.zeros((1, *shape), dtype=torch.uint8)
    airway[0, 12, 20, 20:100] = 1
    airway[0, 0, 0, 20:100] = 1  # Tubular edge artifact passes shape filtering.
    sample = PipelineSample(volumes={IMG: torch.zeros((1, *shape))}, affine=torch.eye(4))
    sample.volumes[IMG][0, 0, 0, 0] = 1
    source = str(tmp_path / 'CT.nii.gz')
    if source_location == 'volumes':
        sample.volumes[FILENAME] = source
    else:
        sample.attributes = {'_source_image_filename': source}

    pipeline = SegmentationPipeline(0, compute_centerlines=False)
    pipeline._device = 'cpu'
    cfg = _cfg(orientation=orientation, names=('airway_seg.nii.gz',))
    cfg.uses_context_patch_input = False
    pipeline._model_entries = [(object(), cfg, 'main')]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._validate_reoriented_shape = lambda _image: None
    monkeypatch.setattr(segmentation_module.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(segmentation_module, 'standardize_HU_values', lambda image, **_: image)
    oriented, _ = segmentation_module.normalize_orientation(
        {IMG: airway, AFFINE: sample.affine}, orientation)
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (oriented[IMG].to(torch.uint8), None)

    pipeline(sample)

    result = sample.volumes[PRED_SEG_INDICES]
    assert int(result.sum()) == 80
    assert bool(result[0, 12, 20, 20:100].all())
    assert not bool(result[0, 0, 0].any())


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
    monkeypatch.setattr(segmentation_module,
                        "PredictionMemoryTracker", DummyMemoryTracker)
    monkeypatch.setattr(segmentation_module.torch.cuda,
                        "empty_cache", lambda: None)
    monkeypatch.setattr(segmentation_module.torch.cuda,
                        "is_available", lambda: True)
    monkeypatch.setattr(segmentation_module.torch.cuda,
                        "mem_get_info", lambda: (2 * 1024**3, 4 * 1024**3))
    monkeypatch.setattr(segmentation_module.torch.cuda,
                        "memory_allocated", lambda: 0)
    monkeypatch.setattr(segmentation_module.torch.cuda,
                        "memory_reserved", lambda: 0)


def test_sync_postprocessing_flags_warns_when_lesion_split_is_ineffective(caplog):
    SegmentationPipeline(0, compute_centerlines=False,
                         split_lesions_to_ccs=True, perform_postprocessing=False)

    assert "Lesions will not be split" in caplog.text


def test_input_validation_rejects_non_numeric_ct_dtype():
    sample = PipelineSample(
        volumes={IMG: torch.ones((1, 2, 2, 2), dtype=torch.bool)},
        affine=torch.eye(4),
    )

    with pytest.raises(TypeError, match='integer or floating-point dtype'):
        SegmentationPipeline._validate_input_sample(sample)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("with_auxiliary", [False, True])
def test_predict_on_bbox_reuses_full_volume_probabilities(monkeypatch, device, with_auxiliary):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required to check the output device")
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._device = device
    sample = {IMG: torch.zeros((1, 4, 4, 4), device=device), AFFINE: torch.eye(4)}
    indices = torch.arange(64).reshape(1, 4, 4, 4).remainder(2).to(torch.uint8)
    probs = torch.arange(128, dtype=torch.float32).reshape(2, 4, 4, 4) / 128
    auxiliary = torch.full((1, 4, 4, 4), -2.0)
    monkeypatch.setattr(
        segmentation_module, "predict_on_preprocessed_sample",
        lambda *args, **kwargs: (indices, probs, auxiliary) if with_auxiliary else (indices, probs),
    )
    result_indices, result_probs, edt_maps = pipeline._predict_on_bbox(
        object(), sample, (slice(None),) * 3, patch_size=(2, 2, 2),
        context_patch_scale=None, min_blob_size_mmc=None,
        segmentation_weights=[1.0, 1.0], binary_mode=False,
        num_segmentation_channels=2,
        signed_edt_output_specs=((2, PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP),) if with_auxiliary else (),
    )
    assert result_indices.device == sample[IMG].device
    assert torch.equal(result_indices.cpu(), indices)
    assert result_probs is probs
    if with_auxiliary:
        assert torch.equal(edt_maps[PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP], auxiliary)
    else:
        assert edt_maps == {}


def test_predict_on_bbox_places_cropped_prediction_back_into_full_volume(monkeypatch):
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._device = "cpu"
    preprocessed = {IMG: torch.zeros((1, 4, 4, 4)), AFFINE: torch.eye(4)}

    def fake_predict(_model, cropped_sample, **kwargs):
        assert cropped_sample[IMG].shape == (1, 2, 2, 2)
        assert kwargs["device"] == "cpu"
        return torch.ones((1, 2, 2, 2), dtype=torch.uint8), torch.ones((2, 2, 2, 2), dtype=torch.float32)

    monkeypatch.setattr(segmentation_module,
                        "predict_on_preprocessed_sample", fake_predict)

    pred_indices, pred_probs, pred_edt_maps = pipeline._predict_on_bbox(
        object(),
        preprocessed,
        (slice(1, 3), slice(0, 2), slice(2, 4)),
        patch_size=(2, 2, 2),
        min_blob_size_mmc=None,
        segmentation_weights=[1.0, 1.0],
        binary_mode=False,
        num_segmentation_channels=2,
        context_patch_scale=(1.0, 1.0, 1.0),
    )

    assert pred_edt_maps == {}
    assert pred_indices.sum().item() == 8
    assert pred_indices[0, 1, 0, 2].item() == 1
    assert pred_probs[:, 1:3, 0:2, 2:4].sum().item() == 16
    assert pred_probs[:, 0, :, :].sum().item() == 0


def test_predict_on_bbox_places_predicted_edt_outputs(monkeypatch):
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._device = "cpu"
    preprocessed = {IMG: torch.zeros((1, 4, 4, 4)), AFFINE: torch.eye(4)}

    def fake_predict(_model, _cropped_sample, **kwargs):
        assert kwargs["return_auxiliary_outputs"] is True
        aux_outputs = torch.stack([
            torch.full((2, 2, 2), 4.0),
            torch.full((2, 2, 2), 9.0),
        ])
        return (
            torch.ones((1, 2, 2, 2), dtype=torch.uint8),
            torch.ones((5, 2, 2, 2), dtype=torch.float32),
            aux_outputs,
        )

    monkeypatch.setattr(segmentation_module,
                        "predict_on_preprocessed_sample", fake_predict)

    _pred_indices, _pred_probs, pred_edt_maps = pipeline._predict_on_bbox(
        object(),
        preprocessed,
        (slice(1, 3), slice(0, 2), slice(2, 4)),
        patch_size=(2, 2, 2),
        min_blob_size_mmc=None,
        segmentation_weights=[1.0] * 5,
        binary_mode=False,
        num_segmentation_channels=5,
        signed_edt_output_specs=((6, PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP),),
        context_patch_scale=(1.0, 1.0, 1.0),
    )

    pred_edt = pred_edt_maps[PRED_PLEURA_SIGNED_EDT_DISTANCE_MAP]
    assert pred_edt.shape == (1, 4, 4, 4)
    assert pred_edt[0, 1:3, 0:2, 2:4].eq(9.0).all()
    assert pred_edt[0, 0, :, :].sum().item() == 0


def test_model_loading_guards_and_mismatch_errors(monkeypatch):
    pipeline = SegmentationPipeline(0)
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded()

    with pytest.raises(TypeError, match="without any model"):
        SegmentationPipeline(0)._ensure_models_loaded()

    mismatch_orientation = SegmentationPipeline(0)
    mismatch_orientation.set_main_model(_cfg(orientation="RAS"), object())
    mismatch_orientation.add_model(
        _cfg(orientation="LPS"), object(), name="extra")
    orientation_cfgs = iter(
        [(object(), _cfg(orientation="RAS")), (object(), _cfg(orientation="LPS"))])
    mismatch_orientation._possibly_load_model_and_config = lambda *_args, **_kwargs: next(
        orientation_cfgs)
    with pytest.raises(ValueError, match="different orientations"):
        mismatch_orientation._ensure_models_loaded()

    mismatch_spacing = SegmentationPipeline(0)
    mismatch_spacing.set_main_model(_cfg(spacing=(1, 1, 1)), object())
    mismatch_spacing.add_model(_cfg(spacing=(2, 1, 1)), object(), name="extra")
    spacing_cfgs = iter([(object(), _cfg(spacing=(1, 1, 1))),
                        (object(), _cfg(spacing=(2, 1, 1)))])
    mismatch_spacing._possibly_load_model_and_config = lambda *_args, **_kwargs: next(
        spacing_cfgs)
    with pytest.raises(ValueError, match="different spacing"):
        mismatch_spacing._ensure_models_loaded()

    mismatch_minimum_spacing = SegmentationPipeline(0)
    mismatch_minimum_spacing.set_main_model(
        _cfg(spacing=None, minimum_inference_spacing=(0.8, 0.8, 0.8)), object())
    mismatch_minimum_spacing.add_model(
        _cfg(spacing=None, minimum_inference_spacing=(1.0, 1.0, 1.0)), object(), name="extra")
    minimum_spacing_cfgs = iter([
        (object(), _cfg(spacing=None, minimum_inference_spacing=(0.8, 0.8, 0.8))),
        (object(), _cfg(spacing=None, minimum_inference_spacing=(1.0, 1.0, 1.0))),
    ])
    mismatch_minimum_spacing._possibly_load_model_and_config = lambda *_args, **_kwargs: next(
        minimum_spacing_cfgs)
    with pytest.raises(ValueError, match="minimum inference spacing"):
        mismatch_minimum_spacing._ensure_models_loaded()

    loaded_model = object()
    loaded_cfg = _cfg()

    class FakeConfig:
        @classmethod
        def from_path(cls, path, **kwargs):
            assert path == "config.json"
            assert kwargs == {"data.orientation": "RAS", "validation_context": {
                "validate_prepared_training_data": False}}
            return loaded_cfg

    loaded_kwargs = {}

    class FakeSegmentationModule:
        @classmethod
        def load_from_checkpoint(cls, path, map_location, **kwargs):
            assert path == "model.ckpt"
            assert map_location == "cuda:0"
            loaded_kwargs.update(kwargs)
            return loaded_model

    monkeypatch.setattr(segmentation_module, "Config", FakeConfig)
    monkeypatch.setattr(segmentation_module,
                        "SegmentationModule", FakeSegmentationModule)

    path_pipeline = SegmentationPipeline(0)
    assert path_pipeline._possibly_load_model_and_config(
        "config.json",
        "model.ckpt",
        **{"data.orientation": "RAS"},
    ) == (loaded_model, loaded_cfg)
    assert loaded_kwargs == {}

    class ReplaceableConfig(FakeConfig):
        def replace(self, **kwargs):
            assert kwargs == {"infer.min_blob_size_mmc": 2.0, "validation_context": {
                "validate_prepared_training_data": False}}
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


def test_preprocessing_spacing_uses_minimum_floor_only_when_needed():
    affine = torch.diag(torch.tensor([0.6, 1.2, 0.7, 1.0]))

    assert SegmentationPipeline._preprocessing_spacing(
        affine,
        model_spacing=(1.0, 1.0, 1.0),
        minimum_inference_spacing=(0.8, 0.8, 0.8),
    ) == (1.0, 1.0, 1.0)
    assert SegmentationPipeline._preprocessing_spacing(
        torch.eye(4),
        model_spacing=(1.0, 1.0, 1.0),
        minimum_inference_spacing=None,
    ) is None
    assert SegmentationPipeline._preprocessing_spacing(
        affine,
        model_spacing=None,
        minimum_inference_spacing=0.8,
    ) == pytest.approx((0.6, 1.2, 0.8))
    assert SegmentationPipeline._preprocessing_spacing(
        affine,
        model_spacing=None,
        minimum_inference_spacing=(0.8, 0.8, 0.8),
    ) == pytest.approx((0.8, 1.2, 0.8))
    assert SegmentationPipeline._preprocessing_spacing(
        torch.diag(torch.tensor([0.9, 1.2, 1.0, 1.0])),
        model_spacing=None,
        minimum_inference_spacing=(0.8, 0.8, 0.8),
    ) is None


def test_preprocessing_spacing_warns_when_model_spacing_overrides_floor(caplog):
    affine = torch.diag(torch.tensor([0.6, 1.2, 0.7, 1.0]))

    assert SegmentationPipeline._preprocessing_spacing(
        affine,
        model_spacing=(1.0, 1.0, 1.0),
        minimum_inference_spacing=(0.8, 0.8, 0.8),
    ) == (1.0, 1.0, 1.0)
    assert 'Ignoring infer.minimum_inference_spacing' in caplog.text


def test_prediction_indices_from_one_hot_restores_discrete_labels():
    pred_one_hot = torch.tensor([
        [[[0.2, 0.1], [0.0, 0.7]], [[0.0, 0.0], [0.0, 0.0]]],
        [[[0.7, 0.8], [0.4, 0.2]], [[0.1, 0.2], [0.3, 0.4]]],
        [[[0.1, 0.1], [0.6, 0.1]], [[0.9, 0.8], [0.7, 0.6]]],
    ], dtype=torch.float32)

    pred_indices = SegmentationPipeline._prediction_indices_from_one_hot(
        pred_one_hot,
        binary_mode=False,
        dtype=torch.uint8,
    )

    assert pred_indices.dtype == torch.uint8
    assert tuple(pred_indices.shape) == (1, 2, 2, 2)
    assert set(torch.unique(pred_indices).tolist()) == {0, 1, 2}


def test_restore_binary_mask_thresholds_fractional_values():
    restored_mask = SegmentationPipeline._restore_binary_mask(
        torch.tensor([[[[0.0, 0.49], [0.5, 0.51]]]], dtype=torch.float32),
        dtype=torch.uint8,
    )

    assert restored_mask.dtype == torch.uint8
    assert restored_mask.tolist() == [[[[0, 0], [0, 1]]]]


def test_cap_nodule_count_keeps_at_most_125_components_and_warns(caplog):
    # A zero voxel separates each lesion voxel under 26-connectivity.
    indices = torch.zeros((1, 1, 1, 252), dtype=torch.uint8)
    indices[0, 0, 0, ::2] = 1
    sample = PipelineSample(
        volumes={PRED_SEG_INDICES: indices},
        affine=torch.eye(4),
    )

    SegmentationPipeline._cap_nodule_count(
        sample,
        labels=("lesion_seg.nii.gz",),
    )

    assert int((sample.volumes[PRED_SEG_INDICES] == 1).sum()) == 125
    assert 'Detected 126 nodules; retaining the 125 largest and removing 1.' in caplog.text


def test_pipeline_call_skips_spacing_normalization_and_index_rebuild_when_spacing_is_unchanged(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._model_entries = [(object(), _cfg(spacing=None), "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None

    pred_indices = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
    pred_indices[:, 1] = 2
    pred_probs = torch.zeros((3, 2, 2, 2), dtype=torch.float32)
    pred_probs[0] = 1.0
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        pred_indices.clone(), pred_probs.clone())

    def fail_if_rebuilt(*_args, **_kwargs):
        raise AssertionError(
            "indices should not be rebuilt when spacing is unchanged")

    def fail_if_spacing_normalized(*_args, **_kwargs):
        raise AssertionError(
            "spacing normalization should not run when spacing is unchanged")

    monkeypatch.setattr(
        SegmentationPipeline, "_prediction_one_hot_from_indices", staticmethod(fail_if_rebuilt))
    monkeypatch.setattr(segmentation_module, "normalize_spacing",
                        fail_if_spacing_normalized)

    sample = PipelineSample(
        volumes={IMG: torch.zeros((1, 2, 2, 2), dtype=torch.float32)},
        affine=torch.eye(4),
    )
    pipeline(sample)

    assert torch.equal(sample.volumes[PRED_SEG_INDICES], pred_indices)


def test_pipeline_call_applies_minimum_inference_spacing(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._model_entries = [(
        object(),
        _cfg(spacing=None, minimum_inference_spacing=0.8),
        "main",
    )]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
        torch.zeros((3, 2, 2, 2), dtype=torch.float32),
    )

    spacing_calls = []

    def fake_normalize_spacing(sample, spacing):
        spacing_calls.append(spacing)
        return sample, lambda tensor: tensor

    monkeypatch.setattr(segmentation_module,
                        "normalize_spacing", fake_normalize_spacing)

    sample = PipelineSample(
        volumes={IMG: torch.zeros((1, 2, 2, 2), dtype=torch.float32)},
        affine=torch.diag(torch.tensor([0.5, 1.0, 0.7, 1.0])),
    )
    pipeline(sample)

    assert spacing_calls == [(0.5, 1.0, 0.8)]


def test_pipeline_call_resamples_small_spacing_volume_and_restores_original_shape(monkeypatch):
    _patch_runtime(monkeypatch)
    monkeypatch.setattr(segmentation_module,
                        "normalize_spacing", real_normalize_spacing)

    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._model_entries = [(
        object(),
        _cfg(spacing=None, minimum_inference_spacing=0.8),
        "main",
    )]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None

    original_spatial_shape = (8, 6, 10)
    inference_shapes = []

    def fake_predict(_model, cropped_sample, **kwargs):
        inference_shape = tuple(cropped_sample[IMG].shape)
        inference_shapes.append(inference_shape)
        spatial_shape = inference_shape[1:]
        pred_indices = torch.ones((1,) + spatial_shape, dtype=torch.uint8)
        pred_probs = torch.zeros((3,) + spatial_shape, dtype=torch.float32)
        pred_probs[1] = 1.0
        return pred_indices, pred_probs

    monkeypatch.setattr(segmentation_module,
                        "predict_on_preprocessed_sample", fake_predict)

    sample = PipelineSample(
        volumes={IMG: torch.zeros((1,) + original_spatial_shape, dtype=torch.float32)},
        affine=torch.diag(torch.tensor([0.5, 1.0, 0.5, 1.0])),
    )

    pipeline(sample)

    assert len(inference_shapes) == 1
    inference_spatial_shape = inference_shapes[0][1:]
    assert inference_spatial_shape[0] == original_spatial_shape[0]
    assert inference_spatial_shape[1] == original_spatial_shape[1]
    assert inference_spatial_shape[2] < original_spatial_shape[2]
    assert tuple(sample.volumes[PRED_SEG_INDICES].shape) == (
        1,) + original_spatial_shape
    assert tuple(sample.volumes[PRED_SEG_PROBS].shape) == (
        3,) + original_spatial_shape
    assert tuple(sample.volumes[IMG].shape) == (1,) + original_spatial_shape


def test_pipeline_call_restores_multiclass_indices_without_fractional_labels(monkeypatch):
    _patch_runtime(monkeypatch)
    monkeypatch.setattr(segmentation_module,
                        "normalize_spacing", real_normalize_spacing)

    pipeline = SegmentationPipeline(0, perform_postprocessing=False)
    pipeline._model_entries = [(
        object(),
        _cfg(spacing=None, minimum_inference_spacing=(0.8, 0.8, 0.8)),
        "main",
    )]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None

    def fake_predict(_model, cropped_sample, **kwargs):
        spatial_shape = tuple(cropped_sample[IMG].shape[1:])
        pred_indices = torch.zeros((1,) + spatial_shape, dtype=torch.uint8)
        split = spatial_shape[0] // 2
        pred_indices[:, :split] = 1
        pred_indices[:, split:] = 2
        pred_probs = torch.nn.functional.one_hot(
            pred_indices.squeeze(0).to(torch.int64),
            num_classes=3,
        ).permute(3, 0, 1, 2).to(torch.float32)
        return pred_indices, pred_probs

    monkeypatch.setattr(segmentation_module,
                        "predict_on_preprocessed_sample", fake_predict)

    sample = PipelineSample(
        volumes={IMG: torch.zeros((1, 8, 6, 10), dtype=torch.float32)},
        affine=torch.diag(torch.tensor([0.5, 1.0, 0.5, 1.0])),
    )

    pipeline(sample)

    restored_indices = sample.volumes[PRED_SEG_INDICES]
    assert restored_indices.dtype == torch.uint8
    assert tuple(restored_indices.shape) == (1, 8, 6, 10)
    assert set(torch.unique(restored_indices).tolist()) == {1, 2}


def test_pipeline_call_covers_bbox_postprocessing_and_centerlines(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(
        0, compute_centerlines=True, split_lesions_to_ccs=True, perform_postprocessing=True)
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
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        pred_indices.clone(), pred_probs.clone())
    pipeline._lung_bbox_planner = SimpleNamespace(
        derive_from_main=lambda *_args, **_kwargs: (
            (slice(1, 2), slice(1, 2), slice(1, 3)),
            torch.ones((1, 3, 3, 3), dtype=torch.uint8),
        )
    )

    postprocess_calls = []

    def fake_post_process(sample, names, split_lesions_to_ccs, binary_mode, *, precomputed_lung_mask, device):
        postprocess_calls.append(
            (list(names), split_lesions_to_ccs, binary_mode, precomputed_lung_mask.shape, device))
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

    monkeypatch.setattr(segmentation_module,
                        "post_process_segmentation", fake_post_process)
    monkeypatch.setattr(segmentation_module,
                        "LungPathsFinder", FakeLungPathsFinder)

    sample = PipelineSample(volumes={IMG: torch.zeros(
        (1, 3, 3, 3), dtype=torch.float32)}, affine=torch.eye(4))
    pipeline(sample)

    assert postprocess_calls == [
        (["lung_tissue_seg.nii.gz", "vessel_seg.nii.gz"],
         True, False, (1, 3, 3, 3), "cuda:0")
    ]
    assert sample.vessel_volume_trees == "fake-tree"


def test_pipeline_call_warns_when_bbox_cannot_be_derived(monkeypatch, caplog):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(
        0, compute_centerlines=False, perform_postprocessing=True)
    pipeline._additional_model_specs.append((_cfg(), object(), "extra", {}))
    pipeline._model_entries = [(object(), _cfg(), "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: (
        torch.zeros((1, 2, 2, 2), dtype=torch.uint8),
        torch.zeros((3, 2, 2, 2), dtype=torch.float32),
    )
    pipeline._lung_bbox_planner = SimpleNamespace(
        derive_from_main=lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(segmentation_module, "post_process_segmentation",
                        lambda sample, *_args, **_kwargs: sample)

    pipeline(PipelineSample(volumes={IMG: torch.zeros(
        (1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4)))

    assert "Unable to derive lung bounding box" in caplog.text


def test_pipeline_call_exposes_merged_segmentation_fnames(monkeypatch):
    _patch_runtime(monkeypatch)
    pipeline = SegmentationPipeline(
        0, compute_centerlines=False, perform_postprocessing=False)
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

    outputs = iter([(main_indices, main_probs),
                   (lesion_indices, lesion_probs)])
    pipeline._predict_on_bbox = lambda *_args, **_kwargs: next(outputs)

    sample = PipelineSample(volumes={IMG: torch.zeros(
        (1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4))
    pipeline(sample)

    assert sample.segmentation_fnames == (
        "lung_tissue_seg.nii.gz",
        "vessels_seg.nii.gz",
        "lesions_seg.nii.gz",
    )


def test_pipeline_forwards_full_scan_attributes_to_detector(monkeypatch):
    _patch_runtime(monkeypatch)
    monkeypatch.setattr(segmentation_module.torch.cuda,
                        "reset_peak_memory_stats", lambda _device: None)
    pipeline = SegmentationPipeline(0, compute_centerlines=False,
                                    perform_postprocessing=False)
    cfg = _cfg(names=("lesions_seg.nii.gz",))
    cfg.data.pipeline_kind = "detection-based"
    pipeline._model_entries = [(object(), cfg, "main")]
    pipeline._ensure_models_loaded = lambda: None
    pipeline._ensure_models_on_device = lambda: None
    pipeline._validate_reoriented_shape = lambda _image: None

    received_attributes = []

    class FakeDetectorPredictor:
        def predict(self, _model, _cfg, detector_sample, **_kwargs):
            received_attributes.append(detector_sample.attributes)
            shape = detector_sample.volumes[IMG].shape
            return (torch.zeros(shape, dtype=torch.uint8),
                    torch.ones(shape, dtype=torch.bool), [])

    pipeline._detector_predictor = FakeDetectorPredictor()
    image = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
    image[0, 0, 0, 0] = 1.0
    pipeline(PipelineSample(
        volumes={IMG: image}, affine=torch.eye(4),
        attributes={"_source_image_filename": "/tmp/case/ct.nii.gz"},
    ))

    assert received_attributes == [
        {"_source_image_filename": "/tmp/case/ct.nii.gz"}
    ]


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
    pipeline._output_merger = SimpleNamespace(
        merge=lambda *_args, **_kwargs: (None, None, []))

    with pytest.raises(RuntimeError, match="No model outputs"):
        pipeline(PipelineSample(volumes={IMG: torch.zeros(
            (1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4)))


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

    pipeline(PipelineSample(volumes={IMG: torch.zeros(
        (1, 2, 2, 2), dtype=torch.float32)}, affine=torch.eye(4)))

    assert "Error during GPU memory cleanup" in caplog.text
