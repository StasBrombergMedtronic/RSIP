from rsip.src.modules.typings import PipelineSample
from rsip.src.modules.postprocessing_vessels import (
    VesselCCReconnectConfig,
    close_lung_mask,
    filter_small_connected_components,
    reduce_and_reconnect_vessel_mask,
)
from rsip.src.modules.postprocessing import extract_processed_lung_mask, post_process_segmentation
from rsip.src.data import IMG, PRED_SEG_INDICES, PRED_SEG_PROBS
from rsip.src.modules.postprocessing import (
    SegmentationPostProcessor,
    _filter_ccs_by_overlap,
    _filter_lesion_components,
    _filter_tubular_branchy_ccs,
    _resolve_cupy_device,
    _torch_to_cupy,
    _cupy_to_torch,
    extract_processed_lung_mask,
    post_process_segmentation,
)
from rsip.src.modules import postprocessing as postprocessing_module
from rsip.src.data import FILENAME, IMG, PRED_SEG_INDICES, PRED_SEG_PROBS
import numpy as np
import nibabel as nib
import numpy as np
import pytest
import scipy.ndimage as ndi
import torch

cp = pytest.importorskip("cupy")


SEGMENTATION_FNAMES = [
    "lung_tissue_seg.nii.gz",
    "lesions_seg.nii.gz",
]

VESSEL_SEGMENTATION_FNAMES = [
    "lung_tissue_seg.nii.gz",
    "vessels_seg.nii.gz",
]


def _make_sample() -> PipelineSample:
    shape = (8, 8, 8)
    pred_indices = torch.zeros((1,) + shape, dtype=torch.uint8)
    pred_probs = torch.zeros((3,) + shape, dtype=torch.float32)
    pred_probs[0, ...] = 1.0

    lung_region = (slice(2, 6), slice(2, 6), slice(2, 6))
    pred_indices[(0,) + lung_region] = 1
    pred_probs[0][lung_region] = 0.0
    pred_probs[1][lung_region] = 1.0

    inside_lesion = (slice(3, 6), slice(3, 5), slice(3, 5))
    inside_lesion = (slice(2, 5), slice(2, 4), slice(2, 4))
    pred_indices[(0,) + inside_lesion] = 2
    pred_probs[0][inside_lesion] = 0.0
    pred_probs[1][inside_lesion] = 0.0
    pred_probs[2][inside_lesion] = 1.0

    outside_lesion = (slice(0, 2), slice(0, 2), slice(0, 1))
    pred_indices[(0,) + outside_lesion] = 2
    pred_probs[0][outside_lesion] = 0.0
    pred_probs[2][outside_lesion] = 1.0

    return PipelineSample(
        volumes={
            IMG: torch.zeros((1,) + shape, dtype=torch.float32),
            PRED_SEG_INDICES: pred_indices,
            PRED_SEG_PROBS: pred_probs,
        },
        affine=torch.eye(4),
    )


def _make_vessel_sample() -> PipelineSample:
    shape = (40, 40, 40)
    pred_indices = torch.zeros((1,) + shape, dtype=torch.uint8)
    pred_probs = torch.zeros((3,) + shape, dtype=torch.float32)
    pred_probs[0, ...] = 1.0

    lung_region = (slice(2, 38), slice(2, 38), slice(2, 38))
    pred_indices[(0,) + lung_region] = 1
    pred_probs[0][lung_region] = 0.0
    pred_probs[1][lung_region] = 1.0

    vessel_regions = [
        (20, 20, slice(6, 16)),
        (20, 20, slice(19, 29)),
    ]
    for vessel_region in vessel_regions:
        pred_indices[(0,) + vessel_region] = 2
        pred_probs[1][vessel_region] = 0.0
        pred_probs[2][vessel_region] = 1.0

    ct = torch.full((1,) + shape, -1000.0, dtype=torch.float32)
    ct[0, 20, 20, 15:20] = 200.0

    return PipelineSample(
        volumes={
            IMG: ct,
            PRED_SEG_INDICES: pred_indices,
            PRED_SEG_PROBS: pred_probs,
        },
        affine=torch.eye(4),
    )


def _test_reconnect_config(min_cc_size: int = 1) -> VesselCCReconnectConfig:
    return VesselCCReconnectConfig(
        min_cc_size=min_cc_size,
        lung_closing_iterations=0,
        adaptive_block_size=3,
        adaptive_c_value=50.0,
        adaptive_window_percentiles=(0.0, 100.0),
        adaptive_min_hu=-500.0,
        max_bridge_voxels=6.0,
        inflation_shrink=1,
        max_inflation_radius=1,
    )


def test_post_process_segmentation_filters_lesions_outside_lung():
    sample = _make_sample()

    processed = post_process_segmentation(
        sample,
        SEGMENTATION_FNAMES,
        split_lesions_to_ccs=False,
        device=None,
    )

    pred = processed.volumes[PRED_SEG_INDICES]
    probs = processed.volumes[PRED_SEG_PROBS]

    assert pred[0, 3, 3, 3].item() == 2
    assert pred[0, 0, 0, 0].item() == 0
    assert probs[0, 0, 0, 0].item() == pytest.approx(1.0)
    assert probs[2, 0, 0, 0].item() == pytest.approx(0.0)


def test_extract_processed_lung_mask_returns_refined_lung_component():
    sample = _make_sample()

    lung_mask = extract_processed_lung_mask(
        sample, SEGMENTATION_FNAMES, device=None)

    assert lung_mask is not None
    assert lung_mask.shape == (1, 8, 8, 8)
    assert lung_mask[0, 5, 5, 5].item() == 1
    assert lung_mask[0, 0, 0, 0].item() == 0


def test_post_process_segmentation_binary_mode_uses_precomputed_lung_mask_and_preserves_probs():
    pred_indices = torch.zeros((1, 5, 5, 5), dtype=torch.uint8)
    pred_indices[0, 1:4, 1:4, 1:4] = 1
    pred_probs = torch.rand((1, 5, 5, 5), dtype=torch.float32)
    precomputed_lung = torch.zeros_like(pred_indices)
    precomputed_lung[0, 2:4, 2:4, 2:4] = 1
    sample = PipelineSample(
        volumes={
            IMG: torch.zeros((1, 5, 5, 5), dtype=torch.float32),
            PRED_SEG_INDICES: pred_indices,
            PRED_SEG_PROBS: pred_probs.clone(),
        },
        affine=torch.eye(4),
    )

    processed = post_process_segmentation(
        sample,
        ["lung_tissue_seg.nii.gz"],
        split_lesions_to_ccs=False,
        binary_mode=True,
        precomputed_lung_mask=precomputed_lung,
        device=None,
    )

    assert processed.volumes[PRED_SEG_INDICES].shape == pred_indices.shape
    assert torch.equal(processed.volumes[PRED_SEG_PROBS], pred_probs)


def test_post_process_segmentation_keeps_empty_detector_output_as_background():
    """A two-class detector with no boxes must not become foreground class 1."""
    pred_indices = torch.zeros((1, 5, 5, 5), dtype=torch.uint8)
    pred_probs = torch.zeros((3, 5, 5, 5), dtype=torch.float32)
    pred_probs[0] = 1.0
    sample = PipelineSample(
        volumes={
            IMG: torch.zeros((1, 5, 5, 5), dtype=torch.float32),
            PRED_SEG_INDICES: pred_indices,
            PRED_SEG_PROBS: pred_probs,
        },
        affine=torch.eye(4),
    )

    processed = post_process_segmentation(
        sample,
        ['nodule_seg.nii.gz', 'not_nodule_seg.nii.gz'],
        split_lesions_to_ccs=False,
        device=None,
    )

    assert torch.equal(processed.volumes[PRED_SEG_INDICES], pred_indices)
    assert torch.equal(processed.volumes[PRED_SEG_PROBS], pred_probs)


def test_lung_mask_fallback_loads_nifti_and_final_fallbacks(tmp_path, monkeypatch):
    sample = PipelineSample(
        volumes={
            IMG: torch.zeros((1, 5, 5, 5), dtype=torch.float32),
            PRED_SEG_INDICES: torch.zeros((1, 5, 5, 5), dtype=torch.uint8),
            PRED_SEG_PROBS: torch.zeros((2, 5, 5, 5), dtype=torch.float32),
            FILENAME: str(tmp_path / "scan.nii.gz"),
        },
        affine=torch.eye(4),
    )
    lung_np = np.zeros((5, 5, 5), dtype=np.uint8)
    lung_np[2, 2, 2] = 1
    nib.save(nib.Nifti1Image(lung_np, np.eye(4)),
             tmp_path / "lung_tissue_seg.nii.gz")
    processor = SegmentationPostProcessor(
        sample, ["lesions_seg.nii.gz"], split_lesions_to_ccs=False)

    loaded = processor._load_fallback_lung_mask()
    assert bool(cp.asnumpy(loaded).any())

    monkeypatch.setattr(postprocessing_module.nib, "load", lambda _path: (
        _ for _ in ()).throw(RuntimeError("bad nifti")))
    failed_load = processor._load_fallback_lung_mask()
    assert bool(cp.asnumpy(failed_load).all())

    sample.volumes.pop(FILENAME)
    no_filename = processor._load_fallback_lung_mask()
    assert bool(cp.asnumpy(no_filename).all())

    extracted = processor._extract_lung_mask()
    assert bool(cp.asnumpy(extracted).all())


def test_lung_mask_fallback_resamples_to_prediction_spacing(tmp_path):
    lung = np.zeros((24, 24, 24), dtype=np.uint8)
    lung[7:17, 7:17, 7:17] = 1
    nib.save(nib.Nifti1Image(lung, np.diag([2., 2., 2., 1.])),
             tmp_path / 'lung_tissue_seg.nii.gz')
    sample = PipelineSample(
        volumes={
            PRED_SEG_INDICES: torch.zeros((1, 48, 48, 48), dtype=torch.uint8),
            FILENAME: str(tmp_path / 'CT.nii.gz'),
        },
        affine=torch.eye(4),
    )
    processor = SegmentationPostProcessor(sample, ['airway_seg.nii.gz'], False)
    mask = cp.asnumpy(processor._load_fallback_lung_mask())
    assert mask.shape == (48, 48, 48)
    assert mask[30, 30, 30]
    assert not mask[10, 10, 10]
    assert not mask[40, 40, 40]


def test_largest_central_lung_components_cover_empty_size_and_boundary_fallbacks():
    processor = SegmentationPostProcessor(
        _make_sample(), SEGMENTATION_FNAMES, split_lesions_to_ccs=False)

    empty = cp.zeros((5, 5, 5), dtype=cp.bool_)
    assert not bool(cp.asnumpy(
        processor._get_largest_central_lung_ccs(empty)).any())

    tiny = cp.zeros((5, 5, 5), dtype=cp.bool_)
    tiny[1, 1, 1] = True
    tiny[3, 3, 3] = True
    largest = processor._get_largest_central_lung_ccs(tiny, min_voxels=100)
    assert int(cp.asnumpy(largest).sum()) == 1

    boundary_touching = cp.zeros((8, 8, 8), dtype=cp.bool_)
    boundary_touching[1:3, 1:3, 1:3] = True
    boundary_touching[4:6, 4:6, 4:6] = True
    selected = processor._get_largest_central_lung_ccs(
        boundary_touching,
        max_components=1,
        min_voxels=1,
        axial_boundary_margin=3,
        max_axial_boundary_fraction=-1.0,
        boundary_fraction_fallback_tol=0.0,
    )
    assert int(cp.asnumpy(selected).sum()) == 8

    central = cp.zeros((8, 8, 8), dtype=cp.bool_)
    central[3:5, 3:5, 3:5] = True
    central_selected = processor._get_largest_central_lung_ccs(
        central,
        max_components=1,
        min_voxels=1,
        axial_boundary_margin=1,
        max_axial_boundary_fraction=0.0,
    )
    assert int(cp.asnumpy(central_selected).sum()) == 8


def test_postprocessing_helper_empty_and_no_overlap_branches():
    empty = cp.zeros((5, 5, 5), dtype=cp.bool_)
    reference = cp.zeros_like(empty)
    assert not bool(cp.asnumpy(_filter_ccs_by_overlap(empty, reference)).any())

    mask = cp.zeros((5, 5, 5), dtype=cp.bool_)
    mask[2, 2, 2] = True
    assert not bool(cp.asnumpy(_filter_ccs_by_overlap(mask, reference)).any())

    assert not bool(cp.asnumpy(_filter_lesion_components(empty)).any())
    assert not bool(cp.asnumpy(_filter_lesion_components(
        mask, spacing=(1.0, 1.0, 1.0))).any())

    assert not bool(cp.asnumpy(_filter_tubular_branchy_ccs(empty)).any())
    assert not bool(cp.asnumpy(
        _filter_tubular_branchy_ccs(mask, min_size=2)).any())

    compact = cp.zeros((5, 5, 5), dtype=cp.bool_)
    compact[1:3, 1:3, 1:3] = True
    assert not bool(
        cp.asnumpy(
            _filter_tubular_branchy_ccs(
                compact, min_size=2, tubular_thresh=2.0, branchy_thresh=2.0)
        ).any()
    )

    line = cp.zeros((8, 8, 8), dtype=cp.bool_)
    line[1:7, 4, 4] = True
    tubular = _filter_tubular_branchy_ccs(
        line, min_size=3, tubular_thresh=0.1, branchy_thresh=2.0)
    assert int(cp.asnumpy(tubular).sum()) == 6

    sparse = cp.zeros((8, 8, 8), dtype=cp.bool_)
    for coord in ((1, 1, 1), (1, 1, 2), (1, 1, 3), (1, 2, 3), (1, 3, 3), (2, 3, 3), (3, 3, 3)):
        sparse[coord] = True
    branchy = _filter_tubular_branchy_ccs(
        sparse, min_size=3, tubular_thresh=2.0, branchy_thresh=0.1)
    assert int(cp.asnumpy(branchy).sum()) == 7


@pytest.mark.parametrize('spacing', [(1.0, 1.0, 1.0), (0.7, 1.3, 2.0)])
def test_component_shape_filters_preserve_disjoint_components(spacing):
    mask = cp.zeros((20, 20, 20), dtype=cp.bool_)
    mask[2, 2, 2:13] = True  # Tubular component.
    mask[7:10, 7:10, 7:10] = True  # Compact component.
    mask[15, 15, 15] = True  # Too small to retain.
    expected = mask.copy()
    expected[15, 15, 15] = False

    assert bool(cp.array_equal(_filter_lesion_components(mask, spacing), expected))

    expected[7:10, 7:10, 7:10] = False
    tubular = _filter_tubular_branchy_ccs(
        mask, spacing, min_size=5, tubular_thresh=0.9, branchy_thresh=0.9)
    assert bool(cp.array_equal(tubular, expected))


def test_anatomical_structure_processing_covers_vessels_airways_and_split_lesions(monkeypatch):
    names = [
        "lung_tissue_seg.nii.gz",
        "vessel_seg.nii.gz",
        "airway_seg.nii.gz",
        "lesions_seg.nii.gz",
    ]
    pred_indices = torch.zeros((1, 6, 6, 6), dtype=torch.uint8)
    pred_indices[0, 1:5, 1:5, 1:5] = 1
    pred_indices[0, 1:5, 2, 2] = 2
    pred_indices[0, 2, 1:5, 3] = 3
    pred_indices[0, 3:6, 3:5, 3:5] = 4
    pred_probs = torch.zeros((5, 6, 6, 6), dtype=torch.float32)
    pred_probs[0] = 1.0
    sample = PipelineSample(
        volumes={
            IMG: torch.zeros((1, 6, 6, 6), dtype=torch.float32),
            PRED_SEG_INDICES: pred_indices,
            PRED_SEG_PROBS: pred_probs,
        },
        affine=torch.eye(4),
    )
    processor = SegmentationPostProcessor(
        sample, names, split_lesions_to_ccs=True)
    monkeypatch.setattr(postprocessing_module, "_filter_tubular_branchy_ccs",
                        lambda mask, **_kwargs: mask.astype(cp.uint8))
    monkeypatch.setattr(postprocessing_module, "_filter_lesion_components",
                        lambda mask, **_kwargs: mask.astype(cp.uint8))

    lung_mask = cp.ones((6, 6, 6), dtype=cp.bool_)
    vessel_mask = processor._process_vessels(lung_mask)
    airway_mask = processor._process_airways(lung_mask)
    lesion_ccs = processor._process_lesions(lung_mask)

    assert int(cp.asnumpy(vessel_mask).sum()) > 0
    assert int(cp.asnumpy(airway_mask).sum()) > 0
    assert lesion_ccs is not None

    routed_lesion_ccs = processor._process_anatomical_structures(lung_mask)
    assert routed_lesion_ccs is not None

    processor._finalize_segmentation(lesion_ccs)
    assert processor.sample.volumes[PRED_SEG_INDICES].max(
    ).item() >= processor.lesions_label


def test_postprocess_and_extract_lung_mask_cpu_device_branches(monkeypatch):
    monkeypatch.setattr(postprocessing_module.torch.cuda,
                        "is_available", lambda: False)
    sample = _make_sample()

    processed = post_process_segmentation(
        sample, SEGMENTATION_FNAMES, split_lesions_to_ccs=False, device=None)
    assert PRED_SEG_INDICES in processed.volumes

    lung_mask = extract_processed_lung_mask(
        _make_sample(), SEGMENTATION_FNAMES, device=None)
    assert lung_mask is not None
    assert lung_mask.device.type == "cpu"


def test_wrappers_cover_oom_and_extract_no_lung_paths(monkeypatch, caplog):
    sample = _make_sample()

    class RaisingProcessor:
        def __init__(self, *_args, **_kwargs):
            return None

        def process(self):
            raise cp.cuda.memory.OutOfMemoryError(1, 2, 3)

    monkeypatch.setattr(postprocessing_module,
                        "SegmentationPostProcessor", RaisingProcessor)
    assert post_process_segmentation(
        sample, SEGMENTATION_FNAMES, split_lesions_to_ccs=False, device=None) is sample
    assert "CuPy postprocessing OOM" in caplog.text
    monkeypatch.setattr(postprocessing_module,
                        "SegmentationPostProcessor", SegmentationPostProcessor)

    no_lung_sample = PipelineSample(
        volumes={
            IMG: torch.zeros((1, 4, 4, 4), dtype=torch.float32),
            PRED_SEG_INDICES: torch.zeros((1, 4, 4, 4), dtype=torch.uint8),
            PRED_SEG_PROBS: torch.zeros((2, 4, 4, 4), dtype=torch.float32),
        },
        affine=torch.eye(4),
    )
    assert extract_processed_lung_mask(
        no_lung_sample, ["lesions_seg.nii.gz"], device=None) is None


def test_resolve_cupy_device_covers_explicit_device_forms(monkeypatch):
    sample = _make_sample()
    monkeypatch.setattr(postprocessing_module.torch.cuda,
                        "is_available", lambda: True)
    monkeypatch.setattr(postprocessing_module.torch.cuda,
                        "current_device", lambda: 2)

    assert _resolve_cupy_device(sample, 1) == 1
    assert _resolve_cupy_device(sample, "cuda:3") == 3
    assert _resolve_cupy_device(sample, "cuda") == 2
    assert _resolve_cupy_device(sample, "cpu") is None
    assert _resolve_cupy_device(sample, torch.device("cpu")) is None
    assert _resolve_cupy_device(sample, torch.device("cuda")) == 2
    assert _resolve_cupy_device(sample, torch.device("cuda:4")) == 4
    assert _resolve_cupy_device(sample, None) == 2

    monkeypatch.setattr(postprocessing_module.torch.cuda,
                        "is_available", lambda: False)
    assert _resolve_cupy_device(sample, "cuda:0") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-specific CuPy conversion paths require a GPU")
def test_cuda_postprocessing_device_and_conversion_paths():
    sample = _make_sample()
    sample.volumes[PRED_SEG_INDICES] = sample.volumes[PRED_SEG_INDICES].to(
        "cuda:0")
    assert _resolve_cupy_device(sample, None) == 0

    cp_array = _torch_to_cupy(sample.volumes[PRED_SEG_INDICES])
    assert isinstance(cp_array, cp.ndarray)
    torch_tensor = _cupy_to_torch(cp_array[0], torch.device("cuda:0"))
    assert torch_tensor.device.type == "cuda"

    cpu_sample = _make_sample()
    processed = post_process_segmentation(
        cpu_sample, SEGMENTATION_FNAMES, split_lesions_to_ccs=False, device="cuda:0")
    assert PRED_SEG_INDICES in processed.volumes

    lung_mask = extract_processed_lung_mask(
        _make_sample(), SEGMENTATION_FNAMES, device="cuda:0")
    assert lung_mask is not None


def test_postprocessing_defensive_empty_coordinate_branches(monkeypatch):
    processor = object.__new__(SegmentationPostProcessor)
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[2, 2, 2] = True

    monkeypatch.setattr(postprocessing_module, "cp", np)
    monkeypatch.setattr(postprocessing_module, "cndi", ndi)
    monkeypatch.setattr(postprocessing_module.cp, "argwhere",
                        lambda _array: np.empty((0, 3), dtype=np.int64))

    largest = SegmentationPostProcessor._get_largest_central_lung_ccs(
        processor, mask, min_voxels=1)
    filtered_lesions = _filter_lesion_components(mask, spacing=(1.0, 1.0, 1.0))
    tubular = _filter_tubular_branchy_ccs(mask, min_size=1)

    assert int(np.asarray(largest).sum()) == 1
    assert not bool(np.asarray(filtered_lesions).any())
    assert not bool(np.asarray(tubular).any())


def test_filter_small_connected_components_removes_tiny_islands():
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    mask[6, 6, 6] = True

    filtered, count = filter_small_connected_components(mask, min_cc_size=2)

    assert count == 1
    assert filtered[1, 1, 1]
    assert not filtered[6, 6, 6]


def test_close_lung_mask_preserves_boundary_slices():
    mask = np.ones((8, 8, 8), dtype=bool)

    closed = close_lung_mask(mask, iterations=2)

    assert closed.all()
    assert closed[0].all()
    assert closed[-1].all()


def test_reduce_and_reconnect_vessel_mask_adds_ct_gated_bridge():
    shape = (32, 32, 32)
    vessel = np.zeros(shape, dtype=bool)
    vessel[16, 16, 12] = True
    vessel[16, 16, 18] = True
    lung = np.zeros(shape, dtype=bool)
    lung[2:30, 2:30, 2:30] = True
    ct = np.full(shape, -1000.0, dtype=np.float32)
    ct[16, 16, 12:19] = 200.0

    result = reduce_and_reconnect_vessel_mask(
        vessel,
        lung,
        ct,
        np.eye(4),
        _test_reconnect_config(),
    )

    assert result.stats["accepted_connections"] == 1
    assert result.stats["vessel_cc_after_reconnection"] == 1
    assert result.final_mask[16, 16, 13:18].all()


def test_reduce_and_reconnect_vessel_mask_blocks_when_ct_gate_is_empty():
    shape = (32, 32, 32)
    vessel = np.zeros(shape, dtype=bool)
    vessel[16, 16, 12] = True
    vessel[16, 16, 18] = True
    lung = np.zeros(shape, dtype=bool)
    lung[2:30, 2:30, 2:30] = True
    ct = np.full(shape, -1000.0, dtype=np.float32)

    result = reduce_and_reconnect_vessel_mask(
        vessel,
        lung,
        ct,
        np.eye(4),
        _test_reconnect_config(),
    )

    assert result.stats["accepted_connections"] == 0
    assert result.stats["vessel_cc_after_reconnection"] == 2
    assert not result.final_mask[16, 16, 13:18].any()


def test_post_process_segmentation_runs_final_vessel_reconnection_step(monkeypatch):
    sample = _make_vessel_sample()

    def fail_unused_dilation(*_args, **_kwargs):
        raise AssertionError('pre-reconnect vessel dilation should not run')

    monkeypatch.setattr(
        postprocessing_module.cndi, "binary_dilation", fail_unused_dilation)

    processed = post_process_segmentation(
        sample,
        VESSEL_SEGMENTATION_FNAMES,
        split_lesions_to_ccs=False,
        device=None,
        vessel_cc_reconnect_config=_test_reconnect_config(min_cc_size=1),
    )

    pred = processed.volumes[PRED_SEG_INDICES]
    probs = processed.volumes[PRED_SEG_PROBS]

    assert pred[0, 20, 20, 16].item() == 2
    assert pred[0, 20, 20, 17].item() == 2
    assert pred[0, 20, 20, 18].item() == 2
    assert probs[2, 20, 20, 17].item() == pytest.approx(1.0)
    assert probs[1, 20, 20, 17].item() == pytest.approx(0.0)
