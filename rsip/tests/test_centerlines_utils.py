import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("cupyx")

from rsip.src.centerlines.utils import (
    affine_to_voxel_sizes,
    circularity_score,
    circularity_score_area,
    circle_fit_on_slice,
    farthest_point_from_boundary,
    fast_binary_closing_gpu,
    fast_distance_transform_edt,
    fast_gray_dilation,
    fill_small_holes_multilabel,
    find_circle_in_image,
    fit_circle_geometric,
    get_central_component,
    hausdorff_scipy,
    int_to_rgb,
    keep_large_connected_component_binary,
    keep_large_connected_component_for_label,
    point_cloud_metrics,
    reslice_plane,
)


def test_int_to_rgb_returns_valid_and_distinct_colors():
    color0 = int_to_rgb(0)
    color1 = int_to_rgb(1)

    assert len(color0) == 3
    assert len(color1) == 3
    assert all(0 <= channel <= 255 for channel in color0)
    assert all(0 <= channel <= 255 for channel in color1)
    assert color0 != color1


def test_affine_to_voxel_sizes_returns_column_norms():
    affine = np.array(
        [
            [2.0, 0.0, 0.0, 10.0],
            [0.0, -3.0, 4.0, 20.0],
            [0.0, 4.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    result = affine_to_voxel_sizes(affine)

    assert np.allclose(result, [2.0, 5.0, 4.0])


def test_get_central_component_keeps_only_component_containing_center():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    mask[3:6, 3:6] = 1

    result = get_central_component(mask)

    expected = np.zeros_like(mask, dtype=np.uint8)
    expected[3:6, 3:6] = 1
    assert np.array_equal(result, expected)


def test_get_central_component_supports_cupy_arrays():
    mask = cp.zeros((7, 7), dtype=cp.uint8)
    mask[1:3, 1:3] = 1
    mask[3:6, 3:6] = 1

    result = get_central_component(mask)

    assert isinstance(result, cp.ndarray)
    assert int(result.sum().item()) == 9
    assert int(result[4, 4].item()) == 1
    assert int(result[1, 1].item()) == 0


def test_circularity_score_returns_zero_for_empty_mask():
    result = circularity_score(np.zeros((9, 9), dtype=np.uint8))

    assert result == 0.0


def test_circularity_score_area_raises_due_to_missing_cv2_maxen():
    mask = np.zeros((21, 21), dtype=np.uint8)
    mask[8:13, 8:13] = 1

    with pytest.raises(AttributeError, match="maxen"):
        circularity_score_area(mask)


def test_circularity_score_area_empty_and_monkeypatched_circle_fit(monkeypatch):
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[3:6, 3:6] = 1
    monkeypatch.setattr(
        "rsip.src.centerlines.utils.cv2.maxen",
        lambda points: ((2.0, 2.0), 2.0),
        raising=False,
    )

    assert circularity_score_area(mask) >= 0.0

    monkeypatch.setattr("rsip.src.centerlines.utils.measure.find_contours", lambda *args, **kwargs: [])
    assert circularity_score_area(mask) == 0.0


def test_circularity_score_area_returns_zero_when_center_component_is_missing():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[1:3, 1:3] = 1

    assert circularity_score_area(mask) == 0.0


def test_circularity_score_returns_high_value_for_central_disk():
    import cv2

    mask = np.zeros((21, 21), dtype=np.uint8)
    cv2.circle(mask, (10, 10), 5, 1, -1)

    result = circularity_score(mask)

    assert 0.8 < result <= 1.0


def test_fit_circle_geometric_recovers_circle_parameters():
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    points = np.column_stack((5.0 + 3.0 * np.cos(angles), 7.0 + 3.0 * np.sin(angles)))

    cx, cy, radius, score, rmse = fit_circle_geometric(points, np.zeros((16, 16), dtype=np.uint8))

    assert cx == pytest.approx(7.0, abs=1e-3)
    assert cy == pytest.approx(5.0, abs=1e-3)
    assert radius == pytest.approx(3.0, abs=1e-3)
    assert score == pytest.approx(1.0, abs=1e-6)
    assert rmse == pytest.approx(0.0, abs=1e-6)


def test_farthest_point_from_boundary_returns_center_and_distance_map():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1

    coord, distance_mm, dist_map = farthest_point_from_boundary(mask, pixel_spacing=(1.0, 1.0))

    assert coord == (3, 3)
    assert distance_mm == pytest.approx(3.0)
    assert dist_map.shape == mask.shape
    assert dist_map[coord] == pytest.approx(distance_mm)


def test_farthest_point_from_boundary_supports_cupy_inputs():
    mask = cp.asarray(np.pad(np.ones((3, 3), dtype=np.uint8), 1))

    coord, distance_mm, dist_map = farthest_point_from_boundary(mask, pixel_spacing=(1.0, 1.0))

    assert coord == (2, 2)
    assert distance_mm == pytest.approx(2.0)
    assert isinstance(dist_map, cp.ndarray)


def test_circle_fit_on_slice_returns_center_distance_and_mask_for_bright_object():
    slice_img = np.zeros((21, 21), dtype=np.float32)
    slice_img[8:13, 8:13] = 10.0
    seg = (slice_img > 0).astype(np.uint8)

    coord, distance_mm, thr_img = circle_fit_on_slice(slice_img, seg, dark_circles=False)

    assert coord == (10, 10)
    assert distance_mm == pytest.approx(3.0)
    assert thr_img.shape == slice_img.shape
    assert thr_img[10, 10] == 255


def test_circle_fit_on_slice_supports_dark_circle_mode():
    slice_img = np.ones((21, 21), dtype=np.float32)
    slice_img[8:13, 8:13] = 0.0
    seg = np.zeros_like(slice_img, dtype=np.uint8)
    seg[8:13, 8:13] = 1

    coord, distance_mm, thr_img = circle_fit_on_slice(slice_img, seg, dark_circles=True)

    assert coord == (0, 0)
    assert distance_mm == pytest.approx(0.0)
    assert not thr_img.any()


def test_reslice_plane_returns_expected_cpu_slice():
    volume = np.arange(125, dtype=np.float32).reshape(5, 5, 5)

    result = reslice_plane(
        volume=volume,
        center=np.array([2.0, 2.0, 2.0]),
        x_vec=np.array([0.0, 0.0, 1.0]),
        y_vec=np.array([0.0, 1.0, 0.0]),
        slice_size=(2, 2),
        spacing=1.0,
    )

    expected = np.array([[56.0, 57.0], [61.0, 62.0]], dtype=np.float32)
    assert result.shape == (2, 2)
    assert np.allclose(result, expected)


def test_reslice_plane_handles_gpu_detection_failure(monkeypatch):
    monkeypatch.setattr(
        "rsip.src.centerlines.utils.cp.cuda.runtime.getDeviceCount",
        lambda: (_ for _ in ()).throw(RuntimeError("no runtime")),
    )
    volume = np.arange(27, dtype=np.float32).reshape(3, 3, 3)

    result = reslice_plane(
        volume=volume,
        center=np.array([1.0, 1.0, 1.0]),
        x_vec=np.array([0.0, 0.0, 1.0]),
        y_vec=np.array([0.0, 1.0, 0.0]),
        slice_size=(1, 1),
    )

    assert result.shape == (1, 1)


def test_reslice_plane_returns_cupy_output_for_cupy_input_and_tuple_spacing():
    volume = cp.asarray(np.arange(27, dtype=np.float32).reshape(3, 3, 3))

    result = reslice_plane(
        volume=volume,
        center=cp.array([1.0, 1.0, 1.0], dtype=cp.float32),
        x_vec=cp.array([0.0, 0.0, 1.0], dtype=cp.float32),
        y_vec=cp.array([0.0, 1.0, 0.0], dtype=cp.float32),
        slice_size=(2, 2),
        spacing=(1.0, 1.0),
    )

    assert isinstance(result, cp.ndarray)
    assert result.shape == (2, 2)
    assert cp.asnumpy(result).dtype == np.float32


def test_find_circle_in_image_returns_none_for_blank_image():
    image = np.zeros((32, 32), dtype=np.float32)

    assert find_circle_in_image(image) == (None, None, None)


def test_find_circle_in_image_detects_simple_circle():
    import cv2

    image = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(image, (32, 32), 10, 255, 2)

    x, y, r = find_circle_in_image(
        image,
        min_dist=5,
        param1=50,
        param2=10,
        min_radius=5,
        max_radius=20,
    )

    assert int(x) == pytest.approx(32, abs=2)
    assert int(y) == pytest.approx(32, abs=2)
    assert int(r) == pytest.approx(10, abs=2)


def test_find_circle_in_image_returns_none_for_nonblank_without_circle():
    image = np.zeros((32, 32), dtype=np.uint8)
    image[5:10, 5:20] = 255

    assert find_circle_in_image(
        image,
        min_dist=5,
        param1=100,
        param2=80,
        min_radius=8,
        max_radius=10,
    ) == (None, None, None)


def test_fill_small_holes_multilabel_fills_binary_hole_with_neighboring_label():
    segmentation = np.zeros((5, 5, 5), dtype=np.int32)
    segmentation[1:4, 1:4, 1:4] = 2
    segmentation[2, 2, 2] = 0

    result = fill_small_holes_multilabel(segmentation)

    assert result[2, 2, 2] == 2
    assert np.array_equal(result[segmentation > 0], segmentation[segmentation > 0])


def test_keep_large_connected_component_binary_discards_smaller_components():
    segmentation = np.zeros((5, 5, 5), dtype=np.int32)
    segmentation[0, 0, 0] = 1
    segmentation[2:4, 2:4, 2:4] = 1

    result = keep_large_connected_component_binary(segmentation, closing_size=1)

    expected = np.zeros_like(segmentation)
    expected[2:4, 2:4, 2:4] = 1
    assert np.array_equal(result, expected)


def test_fast_wrapper_functions_return_arrays_with_expected_shapes():
    volume = np.zeros((5, 5, 5), dtype=np.uint8)
    volume[2, 2, 2] = 1

    closed = fast_binary_closing_gpu(volume, size=1)
    dilated = fast_gray_dilation(volume.astype(np.float32), size=3)
    dist = fast_distance_transform_edt(volume)

    assert closed.shape == volume.shape
    assert dilated.shape == volume.shape
    assert dist.shape == volume.shape


def test_keep_large_connected_component_for_label_matches_current_binary_closed_behavior():
    segmentation = np.zeros((5, 5, 5), dtype=np.int32)
    segmentation[0, 0, 0] = 1
    segmentation[2:4, 2:4, 2:4] = 1
    segmentation[1, 1, 1] = 2
    segmentation[3:5, 0:2, 0:2] = 2

    result = keep_large_connected_component_for_label(segmentation, closing_size=1)

    expected = np.zeros_like(segmentation)
    expected[3:5, 0:2, 0:2] = 1
    assert np.array_equal(result, expected)


def test_hausdorff_scipy_returns_symmetric_max_distance():
    points_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    points_b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

    result = hausdorff_scipy(points_a, points_b)

    assert result == pytest.approx(1.0)


def test_point_cloud_metrics_returns_expected_statistics_and_validates_shape():
    points_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    points_b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])

    result = point_cloud_metrics(points_a, points_b)

    assert result["mean_distance"] == pytest.approx(0.5)
    assert result["rmse"] == pytest.approx(np.sqrt(0.5))
    assert result["max_distance"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Point clouds must have shape Nx3 and Mx3"):
        point_cloud_metrics(np.zeros((2, 2)), points_b)
