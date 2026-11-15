import numpy as np
import pytest
import torch
import scipy.ndimage as ndi

cp = pytest.importorskip("cupy")

from rsip.src.utils.volumes import mask_ops


def test_spacing_from_affine_handles_none_numpy_and_small_matrix():
    assert mask_ops.spacing_from_affine(None) == (1.0, 1.0, 1.0)

    affine_np = np.diag([2.0, 3.0, 4.0, 1.0])
    assert mask_ops.spacing_from_affine(affine_np) == (2.0, 3.0, 4.0)

    small = np.eye(2)
    assert mask_ops.spacing_from_affine(small) == (1.0, 1.0, 1.0)


def test_convex_hull_3d_handles_small_and_cupy_inputs():
    small = np.zeros((3, 3, 3), dtype=bool)
    small[0, 0, 0] = True
    result_small = mask_ops.convex_hull_3d(small)
    assert np.array_equal(result_small, small)

    cube_corners = np.zeros((3, 3, 3), dtype=bool)
    cube_corners[0, 0, 0] = True
    cube_corners[0, 0, 2] = True
    cube_corners[0, 2, 0] = True
    cube_corners[2, 0, 0] = True
    hull = mask_ops.convex_hull_3d(cp.asarray(cube_corners))
    assert isinstance(hull, cp.ndarray)
    assert bool(cp.asnumpy(hull).any())

    hull_np = mask_ops.convex_hull_3d(cube_corners)
    assert isinstance(hull_np, np.ndarray)
    assert hull_np.shape == cube_corners.shape
    assert hull_np.any()


def test_remove_small_ccs_cp_returns_empty_for_no_components_and_no_kept_components():
    class FakeScalar(int):
        def get(self):
            return int(self)

    class FakeCP:
        bool_ = np.bool_
        int32 = np.int32

        @staticmethod
        def asarray(x, dtype=None):
            return np.asarray(x, dtype=dtype)

        @staticmethod
        def max(x):
            return FakeScalar(np.max(x))

        @staticmethod
        def zeros_like(x, dtype=bool):
            return np.zeros_like(x, dtype=dtype)

        @staticmethod
        def bincount(x):
            return np.bincount(x)

        @staticmethod
        def where(x):
            return np.where(x)

        @staticmethod
        def isin(a, b):
            return np.isin(a, b)

    class FakeCNDI:
        @staticmethod
        def label(mask_arr, structure=None):
            return ndi.label(mask_arr, structure=structure)

    original_cp = mask_ops.cp
    original_cndi = mask_ops.cndi
    mask_ops.cp = FakeCP
    mask_ops.cndi = FakeCNDI
    try:
        empty = np.zeros((3, 3, 3), dtype=bool)
        result_empty = mask_ops.remove_small_ccs_cp(empty)
        assert not bool(np.asarray(result_empty).any())

        single = np.zeros((3, 3, 3), dtype=bool)
        single[1, 1, 1] = True
        result_filtered = mask_ops.remove_small_ccs_cp(single, min_voxels=2)
        assert not bool(np.asarray(result_filtered).any())

        result_kept = mask_ops.remove_small_ccs_cp(single, min_voxels=1)
        assert bool(np.asarray(result_kept).any())
    finally:
        mask_ops.cp = original_cp
        mask_ops.cndi = original_cndi


def test_remove_small_cc_keeps_only_components_at_or_above_min_size():
    seg = np.zeros((5, 5, 5), dtype=np.uint8)
    seg[0, 0, 0] = 1
    seg[2:4, 2:4, 2:4] = 1

    filtered = mask_ops.remove_small_cc(seg, min_size=2)

    assert filtered[0, 0, 0] == 0
    assert filtered[2:4, 2:4, 2:4].sum() == 8


def test_binary_erosion_torch_handles_zero_radius_and_erodes_volume():
    mask = torch.zeros((1, 5, 5, 5), dtype=torch.bool)
    mask[:, 1:4, 1:4, 1:4] = True

    unchanged = mask_ops.binary_erosion_torch(mask, radius=0)
    eroded = mask_ops.binary_erosion_torch(mask, radius=1)

    assert torch.equal(unchanged, mask)
    assert eroded.dtype == mask.dtype
    assert eroded.sum().item() < mask.sum().item()
    assert eroded[:, 2, 2, 2].item() is True


def test_erode_mask_mm_erodes_using_affine_spacing():
    mask = torch.zeros((1, 5, 5, 5), dtype=torch.float32)
    mask[:, 1:4, 1:4, 1:4] = 1
    affine = torch.eye(4, dtype=torch.float32)

    eroded = mask_ops.erode_mask_mm(mask, affine, size_mm=2.0)

    assert eroded.shape == mask.shape
    assert eroded[:, 2, 2, 2].item() == 1.0
    assert eroded.sum().item() < mask.sum().item()


def test_binary_morphology_2d_wrappers_cover_2d_and_3d_cases():
    kernel = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32)
    mask_2d = torch.zeros((5, 5), dtype=torch.bool)
    mask_2d[2, 2] = True

    dilated = mask_ops.binary_dilation_torch_2d(mask_2d, kernel)
    assert dilated.shape == mask_2d.shape
    assert dilated[2, 2].item() is True
    assert dilated.sum().item() > 1

    mask_3d = torch.zeros((2, 5, 5), dtype=torch.bool)
    mask_3d[:, 1:4, 1:4] = True
    eroded = mask_ops.binary_erosion_torch_2d(mask_3d, kernel)
    assert eroded.shape == mask_3d.shape
    assert eroded.sum().item() < mask_3d.sum().item()


def test_morphological_closing_2d_rejects_cpu_tensors():
    kernel = torch.ones((3, 3), dtype=torch.bool)
    mask_2d = torch.zeros((5, 5), dtype=torch.bool)

    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        mask_ops.morphological_closing_2d(mask_2d, kernel)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-specific CuPy morphology requires a GPU")
def test_morphological_closing_2d_handles_2d_3d_and_invalid_dim_on_cuda():
    kernel = torch.ones((3, 3), dtype=torch.bool, device="cuda:0")
    mask_2d = torch.zeros((5, 5), dtype=torch.bool, device="cuda:0")
    mask_2d[1:4, 1:4] = True
    mask_2d[2, 2] = False

    closed_2d = mask_ops.morphological_closing_2d(mask_2d, kernel)
    assert closed_2d.shape == mask_2d.shape
    assert closed_2d[2, 2].item() is True

    mask_3d = torch.zeros((2, 5, 5), dtype=torch.bool, device="cuda:0")
    mask_3d[:, 1:4, 1:4] = True
    mask_3d[:, 2, 2] = False
    closed_3d = mask_ops.morphological_closing_2d(mask_3d, kernel)
    assert closed_3d.shape == mask_3d.shape
    assert closed_3d[:, 2, 2].all().item() is True

    with pytest.raises(ValueError, match="Expected 2D or 3D mask"):
        mask_ops.morphological_closing_2d(torch.zeros((1, 2, 3, 4), dtype=torch.bool, device="cuda:0"), kernel)


def test_numpy_binary_morphology_helpers_and_spherical_closing():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[2, 2, 2] = True

    dilated = mask_ops.binary_dilation_np(mask)
    eroded = mask_ops.binary_erosion_np(dilated)
    closed = mask_ops.binary_closing_np(mask, np.ones((3, 3, 3), dtype=bool))
    sphere = mask_ops._create_spherical_structuring_element(1)
    closed_sphere = mask_ops.binary_closing_sphere_np(mask, radius=1)

    assert dilated.any()
    assert eroded.shape == mask.shape
    assert closed.shape == mask.shape
    assert sphere.shape == (3, 3, 3)
    assert sphere.dtype == np.bool_
    assert closed_sphere.shape == mask.shape


def _filled_lung_mask_test_segmentation() -> np.ndarray:
    segmentation = np.zeros((25, 25, 25), dtype=np.uint8)
    segmentation[4:21, 4:21, 4:21] = 1
    segmentation[9:16, 9:16, 9:16] = 0
    segmentation[12, 12, 12] = 2
    segmentation[2, 2, 2] = 1
    return segmentation


@pytest.mark.parametrize("backend", ["cpu", "numpy_gpu", "cupy"])
@pytest.mark.parametrize("touches_boundary", [False, True])
def test_filled_lung_crop_matches_full_volume(backend, touches_boundary, monkeypatch):
    segmentation = np.zeros((54, 50, 46), dtype=np.uint8)
    start = 0 if touches_boundary else 18
    segmentation[start:start + 16, 17:33, 15:31] = 1
    segmentation[start + 5:start + 10, 22:27, 20:25] = 0
    segmentation[start + 7, 24, 22] = 2
    # Include labels outside the lung when computing the crop bounds.
    segmentation[start + 18, 35, 33] = 2
    expected = mask_ops._create_filled_lung_mask_cpu(
        segmentation, lung_label=1, preserved_labels=(1, 2), closing_radius=2)
    monkeypatch.setattr(mask_ops, "_MIN_CUPY_FILLED_LUNG_MASK_VOXELS",
                        segmentation.size + 1 if backend == "cpu" else 0)
    source = cp.asarray(segmentation) if backend == "cupy" else segmentation
    actual = mask_ops.create_filled_lung_mask(
        source, lung_label=1, preserved_labels=(1, 2), closing_radius=2)
    assert isinstance(actual, cp.ndarray if backend == "cupy" else np.ndarray)
    if backend == "cupy":
        actual = cp.asnumpy(actual)
    assert actual.shape == segmentation.shape
    assert actual.dtype == np.uint8
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("use_cupy", [False, True])
def test_filled_lung_crop_empty_input(use_cupy):
    segmentation = np.zeros((30, 32, 34), dtype=np.uint8)
    source = cp.asarray(segmentation) if use_cupy else segmentation
    actual = mask_ops.create_filled_lung_mask(source)
    assert isinstance(actual, cp.ndarray if use_cupy else np.ndarray)
    assert actual.shape == segmentation.shape
    assert actual.dtype == np.uint8
    assert not bool(actual.any())


def test_create_filled_lung_mask_numpy_uses_gpu_fast_path_for_large_inputs(monkeypatch):
    segmentation = _filled_lung_mask_test_segmentation()
    calls = {"count": 0}

    def counted_cupy_impl(*args, **kwargs):
        calls["count"] += 1
        return cp.ones_like(args[0], dtype=cp.uint8)

    monkeypatch.setattr(mask_ops, "_MIN_CUPY_FILLED_LUNG_MASK_VOXELS", 0)
    monkeypatch.setattr(mask_ops, "_create_filled_lung_mask_cupy", counted_cupy_impl)

    actual = mask_ops.create_filled_lung_mask(
        segmentation,
        lung_label=1,
        preserved_labels=(1, 2),
        closing_radius=2,
    )

    assert calls["count"] == 1
    assert np.array_equal(actual, np.ones_like(segmentation, dtype=np.uint8))


@pytest.mark.parametrize("force_gpu_failure", [False, True])
def test_create_filled_lung_mask_numpy_falls_back_to_cpu_when_gpu_skipped_or_fails(
    monkeypatch,
    caplog,
    force_gpu_failure,
):
    segmentation = _filled_lung_mask_test_segmentation()
    expected = mask_ops._create_filled_lung_mask_cpu(
        segmentation,
        lung_label=1,
        preserved_labels=(1, 2),
        closing_radius=2,
    )

    if force_gpu_failure:
        def fail_cupy_impl(*args, **kwargs):
            raise RuntimeError("forced GPU failure")

        monkeypatch.setattr(mask_ops, "_MIN_CUPY_FILLED_LUNG_MASK_VOXELS", 0)
        monkeypatch.setattr(mask_ops, "_create_filled_lung_mask_cupy", fail_cupy_impl)

    actual = mask_ops.create_filled_lung_mask(
        segmentation,
        lung_label=1,
        preserved_labels=(1, 2),
        closing_radius=2,
    )

    assert np.array_equal(actual, expected)
    if force_gpu_failure:
        assert "Falling back to CPU filled lung mask" in caplog.text
    else:
        assert "Falling back to CPU filled lung mask" not in caplog.text


def test_create_filled_lung_mask_cupy_input_returns_cupy():
    segmentation = _filled_lung_mask_test_segmentation()
    expected = mask_ops._create_filled_lung_mask_cpu(
        segmentation,
        lung_label=1,
        preserved_labels=(1, 2),
        closing_radius=2,
    )
    segmentation_cp = cp.asarray(segmentation)
    actual_cp = mask_ops.create_filled_lung_mask(
        segmentation_cp,
        lung_label=1,
        preserved_labels=(1, 2),
        closing_radius=2,
    )

    assert isinstance(actual_cp, cp.ndarray)
    assert actual_cp.dtype == cp.uint8
    assert np.array_equal(cp.asnumpy(actual_cp), expected)


def test_cupy_binary_helpers_cover_structure_sphere_fill_and_gray_dilation():
    volume = np.zeros((5, 5, 5), dtype=np.uint8)
    volume[1:4, 1:4, 1:4] = 1
    volume[2, 2, 2] = 0
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    segmentation = volume.copy()

    class FakeCP:
        bool_ = np.bool_
        uint8 = np.uint8
        ndarray = np.ndarray
        ogrid = np.ogrid

        @staticmethod
        def asarray(x, dtype=None):
            return np.asarray(x, dtype=dtype)

        @staticmethod
        def asnumpy(x):
            return np.asarray(x)

        @staticmethod
        def ones(shape, dtype=None):
            return np.ones(shape, dtype=dtype)

        @staticmethod
        def sqrt(x):
            return np.sqrt(x)

    class FakeCNDI:
        @staticmethod
        def binary_closing(arr, structure=None, border_value=0):
            return ndi.binary_closing(arr, structure=structure, border_value=border_value)

        @staticmethod
        def binary_fill_holes(arr, structure=None):
            return ndi.binary_fill_holes(arr, structure=structure)

        @staticmethod
        def grey_dilation(arr, footprint=None, mode="nearest"):
            return ndi.grey_dilation(arr, footprint=footprint, mode=mode)

    original_cp = mask_ops.cp
    original_cndi = mask_ops.cndi
    mask_ops.cp = FakeCP
    mask_ops.cndi = FakeCNDI
    try:
        closed = mask_ops.binary_closing_cupy_with_structure(volume, structure)
        sphere = mask_ops._create_spherical_structuring_element_cupy(1)
        closed_sphere = mask_ops.binary_closing_sphere_cupy(volume, radius=1)
        closed_cube = mask_ops.binary_closing_cupy(volume, size=3)
        filled_default = mask_ops.binary_fill_holes_cupy(volume)
        filled_struct = mask_ops.binary_fill_holes_cupy(volume, structure=structure)
        filled_lung = mask_ops.create_filled_lung_mask(segmentation, closing_radius=1)
        gray = mask_ops.gray_dilation_cupy(volume.astype(np.float32), size=3)
    finally:
        mask_ops.cp = original_cp
        mask_ops.cndi = original_cndi

    assert closed.shape == volume.shape
    assert sphere.shape == (3, 3, 3)
    assert closed_sphere.shape == volume.shape
    assert closed_cube.shape == volume.shape
    assert filled_default[2, 2, 2] == 1
    assert filled_struct[2, 2, 2] == 1
    assert filled_lung[2, 2, 2] == 1
    assert gray.shape == volume.shape


def test_distance_transform_edt_gpu_covers_gpu_and_cpu_fallback(monkeypatch):
    volume = np.zeros((3, 3, 3), dtype=np.uint8)
    volume[1, 1, 1] = 1

    mask_ops._EDT_GPU_AVAILABLE = None
    gpu_result = mask_ops.distance_transform_edt_gpu(volume, sampling=(1.0, 2.0, 3.0))
    assert isinstance(gpu_result, np.ndarray)
    assert gpu_result.shape == volume.shape

    mask_ops._EDT_GPU_AVAILABLE = None
    gpu_result_no_sampling = mask_ops.distance_transform_edt_gpu(volume)
    assert isinstance(gpu_result_no_sampling, np.ndarray)
    assert gpu_result_no_sampling.shape == volume.shape

    def fail_gpu(*args, **kwargs):
        raise RuntimeError("forced fallback")

    monkeypatch.setattr(mask_ops.cndi, "distance_transform_edt", fail_gpu)
    mask_ops._EDT_GPU_AVAILABLE = None

    cp_volume = cp.asarray(volume)
    cp_sampling = cp.asarray([1.0, 1.0, 1.0])
    fallback_result = mask_ops.distance_transform_edt_gpu(cp_volume, sampling=cp_sampling)

    assert isinstance(fallback_result, cp.ndarray)
    assert fallback_result.shape == cp_volume.shape
    assert mask_ops._EDT_GPU_AVAILABLE is False

    cpu_fallback = mask_ops.distance_transform_edt_gpu(volume)
    assert isinstance(cpu_fallback, np.ndarray)
    assert cpu_fallback.shape == volume.shape
