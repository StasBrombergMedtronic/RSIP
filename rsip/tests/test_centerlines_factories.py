import numpy as np
import pytest
from rsip.src.centerlines.enums_and_configs import EndpointMethod, TargetMethod, VelocityInSeg
from rsip.src.centerlines.factories import EndpointMapFactory, TargetMapFactory, VelocityMapFactory


def test_target_map_factory_thick_tubes_converts_mm_distance_to_voxels(monkeypatch):
    factory = TargetMapFactory(
        method=TargetMethod.THICK_TUBES,
        target_map_boundary_dist=6.0,
        is_distance_in_voxels=False,
    )
    seg = np.ones((2, 2, 2), dtype=np.uint8)
    affine = np.eye(4)
    captured = {}

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.affine_to_voxel_sizes",
        lambda matrix: np.array([1.0, 2.0, 3.0], dtype=np.float32),
    )

    def fake_distance_transform(mask):
        captured["mask"] = mask.copy()
        return np.array(
            [[[1.0, 2.0], [3.0, 4.0]], [[2.0, 3.0], [4.0, 5.0]]],
            dtype=np.float32,
        )

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_distance_transform_edt",
        fake_distance_transform,
    )

    result = factory.make_target_map(seg, lung_lung=None, affine=affine)

    assert np.array_equal(captured["mask"], seg > 0)
    assert np.array_equal(
        result,
        np.array(
            [[[False, False], [True, True]], [[False, True], [True, True]]],
            dtype=bool,
        ),
    )


def test_target_map_factory_thick_tubes_uses_voxel_distance_directly(monkeypatch):
    factory = TargetMapFactory(
        method=TargetMethod.THICK_TUBES,
        target_map_boundary_dist=3.0,
        is_distance_in_voxels=True,
    )
    seg = np.ones((2, 2, 2), dtype=np.uint8)

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_distance_transform_edt",
        lambda mask: np.array(
            [[[2.0, 3.0], [4.0, 1.0]], [[3.0, 2.0], [5.0, 3.0]]],
            dtype=np.float32,
        ),
    )

    result = factory.make_target_map(seg, lung_lung=None, affine=np.eye(4))

    assert np.array_equal(
        result,
        np.array(
            [[[False, True], [True, False]], [[True, False], [True, True]]],
            dtype=bool,
        ),
    )


def test_target_map_factory_routes_methods_and_validates_lung_segmentation(monkeypatch):
    seg = np.ones((2, 2, 2), dtype=np.uint8)
    lung = np.ones_like(seg)
    affine = np.eye(4)

    lung_seg_factory = TargetMapFactory(method=TargetMethod.LUNG_SEG)
    lung_seg_result = np.ones_like(seg, dtype=bool)
    monkeypatch.setattr(
        lung_seg_factory,
        "_make_target_map_from_lung_segmentation",
        lambda tube_seg, lung_lung: lung_seg_result,
    )
    assert lung_seg_factory.make_target_map(seg, lung, affine) is lung_seg_result

    lung_dist_factory = TargetMapFactory(method=TargetMethod.LUNG_AND_DIST)
    lung_dist_result = np.zeros_like(seg, dtype=bool)
    monkeypatch.setattr(
        lung_dist_factory,
        "_make_target_map_from_lung_and_dist",
        lambda tube_seg, lung_lung: lung_dist_result,
    )
    assert lung_dist_factory.make_target_map(seg, lung, affine) is lung_dist_result

    with pytest.raises(ValueError, match="lung_lung segmentation must be provided"):
        lung_seg_factory.make_target_map(seg, None, affine)

    with pytest.raises(ValueError, match="lung_lung segmentation must be provided"):
        lung_dist_factory.make_target_map(seg, None, affine)


def test_target_map_factory_rejects_unknown_method():
    factory = TargetMapFactory(method="invalid-method")

    with pytest.raises(ValueError, match="Unknown method"):
        factory.make_target_map(np.ones((2, 2, 2)), None, np.eye(4))


def test_target_map_factory_lung_segmentation_grows_large_connected_component(monkeypatch):
    factory = TargetMapFactory(method=TargetMethod.LUNG_SEG)
    tube_seg = np.ones((4, 4, 4), dtype=np.uint8)
    lung_lung = np.ones_like(tube_seg)
    recorded = {}

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_binary_closing_gpu",
        lambda volume, size: volume.astype(np.uint8),
    )

    def fake_binary_erosion(volume, iterations):
        eroded = np.zeros_like(volume, dtype=bool)
        eroded[0, 0, 0] = True
        return eroded

    monkeypatch.setattr("rsip.src.centerlines.factories.binary_erosion", fake_binary_erosion)
    monkeypatch.setattr("rsip.src.centerlines.factories.remove_small_cc", lambda seg, min_size: seg)
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.label",
        lambda seg, structure: (np.ones_like(seg, dtype=np.int32), 1),
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_distance_transform_edt",
        lambda seg: np.zeros_like(seg, dtype=np.float32),
    )

    def fake_binary_dilation(volume, iterations, mask):
        recorded["volume"] = volume.copy()
        recorded["iterations"] = iterations
        recorded["mask"] = mask.copy()
        return volume

    monkeypatch.setattr("rsip.src.centerlines.factories.binary_dilation", fake_binary_dilation)

    result = factory._make_target_map_from_lung_segmentation(tube_seg, lung_lung)

    assert result.dtype == bool
    assert result.all()
    assert recorded["iterations"] == 4
    assert np.array_equal(recorded["mask"], tube_seg)
    assert recorded["volume"].dtype == bool


def test_target_map_factory_lung_segmentation_skips_components_with_empty_distance_samples(monkeypatch):
    factory = TargetMapFactory(method=TargetMethod.LUNG_SEG)
    tube_seg = np.ones((4, 4, 4), dtype=np.uint8)
    lung_lung = np.ones_like(tube_seg)

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_binary_closing_gpu",
        lambda volume, size: volume.astype(np.uint8),
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.binary_erosion",
        lambda volume, iterations: np.zeros_like(volume, dtype=bool),
    )
    monkeypatch.setattr("rsip.src.centerlines.factories.remove_small_cc", lambda seg, min_size: seg)
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.label",
        lambda seg, structure: (np.ones_like(seg, dtype=np.int32), 1),
    )

    class EmptyDistanceMap:
        def __getitem__(self, _key):
            return np.array([], dtype=np.float32)

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_distance_transform_edt",
        lambda seg: EmptyDistanceMap(),
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.binary_dilation",
        lambda volume, iterations, mask: volume,
    )

    result = factory._make_target_map_from_lung_segmentation(tube_seg, lung_lung)

    assert result.dtype == bool
    assert result.all()


def test_target_map_factory_lung_and_dist_returns_empty_map_when_lung_target_is_empty(monkeypatch):
    factory = TargetMapFactory(method=TargetMethod.LUNG_AND_DIST)
    tube_seg = np.ones((3, 3, 3), dtype=np.uint8)

    monkeypatch.setattr(
        factory,
        "_make_target_map_from_lung_segmentation",
        lambda tube_seg, lung_lung: np.zeros_like(tube_seg, dtype=bool),
    )

    result = factory._make_target_map_from_lung_and_dist(tube_seg, np.ones_like(tube_seg))

    assert np.array_equal(result, np.zeros_like(tube_seg, dtype=bool))


def test_target_map_factory_lung_and_dist_crops_and_trims_lower_region(monkeypatch):
    factory = TargetMapFactory(method=TargetMethod.LUNG_AND_DIST)
    tube_seg = np.zeros((12, 4, 4), dtype=np.uint8)
    tube_seg[1:9, 1:3, 1:3] = 1
    lung_target = np.zeros_like(tube_seg, dtype=bool)
    lung_target[1:9, 1:3, 1:3] = True

    monkeypatch.setattr(
        factory,
        "_make_target_map_from_lung_segmentation",
        lambda tube_seg, lung_lung: lung_target,
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_distance_transform_edt",
        lambda seg: np.where(seg, 10.0, 0.0).astype(np.float32),
    )

    result = factory._make_target_map_from_lung_and_dist(tube_seg, np.ones_like(tube_seg))

    expected = np.zeros_like(tube_seg, dtype=bool)
    expected[1:6, 1:3, 1:3] = True
    assert np.array_equal(result, expected)


def test_endpoint_map_factory_skeleton_method_filters_target_and_boundaries():
    factory = EndpointMapFactory(method=EndpointMethod.SKEL)
    seg = np.zeros((5, 5, 5), dtype=np.uint8)
    target_map = np.zeros_like(seg, dtype=bool)
    target_map[2, 3, 2] = True

    seg[2, 1, 2] = 1
    seg[2, 2, 2] = 1
    seg[2, 3, 2] = 1
    seg[0, 2, 4] = 1
    seg[1, 2, 4] = 1

    result = factory.make_endpoint_map(seg, target_map, None, None)

    expected = np.zeros_like(seg, dtype=bool)
    expected[2, 1, 2] = True
    assert np.array_equal(result, expected)


def test_endpoint_map_factory_local_max_dist_drops_thick_tubes_and_boundaries(monkeypatch):
    factory = EndpointMapFactory(method=EndpointMethod.LOCAL_MAX_DIST)
    seg = np.ones((5, 5, 5), dtype=np.uint8)
    travel_time = np.zeros_like(seg, dtype=np.float32)
    dist_from_boundary = np.zeros_like(seg, dtype=np.float32)

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.peak_local_max",
        lambda arr, min_distance: np.array([[0, 2, 2], [2, 2, 2], [3, 3, 3]], dtype=int),
    )

    thick_regions = np.zeros_like(seg, dtype=np.float32)
    thick_regions[2, 2, 2] = 6.0
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_gray_dilation",
        lambda arr, size: thick_regions,
    )

    result = factory.make_endpoint_map(seg, np.zeros_like(seg), travel_time, dist_from_boundary)

    expected = np.zeros_like(seg, dtype=bool)
    expected[3, 3, 3] = True
    assert np.array_equal(result, expected)


def test_endpoint_map_factory_rejects_unknown_method():
    factory = EndpointMapFactory(method="invalid-method")

    with pytest.raises(ValueError, match="Unknown endpoints_method"):
        factory.make_endpoint_map(np.ones((2, 2, 2)), None, None, None)


def test_velocity_map_factory_returns_zero_map_for_constant_scan():
    factory = VelocityMapFactory()
    scan = np.ones((3, 3, 3), dtype=np.float32)
    seg = np.ones_like(scan, dtype=np.uint8)

    result = factory.make_velocity_map(scan, seg)

    assert result.shape == scan.shape
    assert result.dtype == np.float32
    assert not result.any()


def test_velocity_map_factory_returns_flat_vector_for_uniform_seg_intensity(monkeypatch):
    scan = np.zeros((3, 3, 3), dtype=np.float32)
    scan[1, 1, 1] = 5.0
    scan[1, 1, 2] = 5.0
    scan[0, 0, 0] = 9.0
    seg = np.zeros_like(scan, dtype=np.uint8)
    seg[1, 1, 1] = 1
    seg[1, 1, 2] = 1

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_gray_dilation",
        lambda arr, size: arr > 0,
    )

    result = VelocityMapFactory().make_velocity_map(scan, seg)

    assert np.array_equal(result, np.array([0.1, 0.1], dtype=np.float32))


def test_velocity_map_factory_hu_mode_adds_expanded_region_target_boost_and_proba(monkeypatch):
    scan = np.arange(125, dtype=np.float32).reshape(5, 5, 5)
    seg = np.zeros_like(scan, dtype=np.uint8)
    seg[2, 2, 2] = 1
    seg[2, 2, 3] = 1
    target_map = np.zeros_like(seg, dtype=bool)
    target_map[2, 1, 2] = True
    proba = np.full(scan.shape, 2.0, dtype=np.float32)

    dilation_mask = np.zeros_like(seg, dtype=bool)
    dilation_mask[2, 2, 1] = True
    dilation_mask[2, 2, 2] = True
    dilation_mask[2, 2, 3] = True
    dilation_mask[2, 2, 4] = True

    neighborhood = np.zeros_like(seg, dtype=bool)
    neighborhood[2, 1, 1] = True

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_gray_dilation",
        lambda arr, size: dilation_mask,
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.binary_dilation",
        lambda arr, structure, iterations, mask=None: neighborhood if mask is None else arr,
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.skeletonize",
        lambda arr: np.zeros_like(arr, dtype=bool),
    )

    factory = VelocityMapFactory(
        velocity_in_seg=VelocityInSeg.HU,
        possible_locations_mask=None,
        target_map_neighborhood_radius=1,
        target_map_neighborhood_velocity=10.0,
    )

    result = factory.make_velocity_map(scan, seg, target_map=target_map, proba_mat=proba)

    assert factory.possible_locations_mask is dilation_mask
    assert result.shape == scan.shape
    assert np.issubdtype(result.dtype, np.floating)
    assert result[2, 2, 1] == pytest.approx(1.80001, rel=1e-5)
    assert result[2, 1, 1] == pytest.approx(2.8, rel=1e-5)
    assert result[2, 2, 2] > result[2, 2, 1]
    assert np.all(result[0] == pytest.approx(1.8, rel=1e-5))
    assert np.all(result[:, 0, :] == pytest.approx(1.8, rel=1e-5))
    assert np.all(result[:, :, 0] == pytest.approx(1.8, rel=1e-5))


def test_velocity_map_factory_distance_mode_uses_distance_and_skeleton_priority(monkeypatch):
    scan = np.arange(125, dtype=np.float32).reshape(5, 5, 5)
    seg = np.zeros_like(scan, dtype=np.uint8)
    seg[2, 2, 2] = 1
    seg[2, 2, 3] = 1

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_gray_dilation",
        lambda arr, size: seg > 0,
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_distance_transform_edt",
        lambda arr: np.where(arr, 2.0, 0.0).astype(np.float32),
    )

    skeleton = np.zeros_like(seg, dtype=bool)
    skeleton[2, 2, 2] = True
    monkeypatch.setattr("rsip.src.centerlines.factories.skeletonize", lambda arr: skeleton)
    monkeypatch.setattr("rsip.src.centerlines.factories.np.random.randn", lambda n: np.zeros(n, dtype=np.float32))

    factory = VelocityMapFactory(velocity_in_seg=VelocityInSeg.DIST_FROM_BOUNDARY)
    result = factory.make_velocity_map(scan, seg)

    assert result.shape == scan.shape
    assert result[2, 2, 2] > 1000.0
    assert result[2, 2, 3] > 7.0
    assert not result[2, 2, 1]


def test_velocity_map_factory_empty_segmentation_returns_zero_map(monkeypatch):
    scan = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    seg = np.zeros_like(scan, dtype=np.uint8)

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_gray_dilation",
        lambda arr, size: np.zeros_like(arr, dtype=bool),
    )

    result = VelocityMapFactory().make_velocity_map(scan, seg)

    assert np.array_equal(result, np.zeros_like(scan, dtype=np.float32))


def test_velocity_map_factory_closing_shell_receives_target_neighborhood_velocity(monkeypatch):
    scan = np.zeros((5, 5, 5), dtype=np.float32)
    scan[2, 2, 2] = 10.0
    scan[2, 2, 3] = 20.0
    scan[0, 0, 0] = 1.0
    seg = np.zeros_like(scan, dtype=np.uint8)
    seg[2, 2, 2] = 1
    seg[2, 2, 3] = 1
    possible_locations_mask = seg > 0

    closed = seg > 0
    closed[2, 2, 1] = True

    monkeypatch.setattr(
        "rsip.src.centerlines.factories.fast_binary_closing_gpu",
        lambda volume, size: closed.astype(np.uint8),
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.factories.skeletonize",
        lambda arr: np.zeros_like(arr, dtype=bool),
    )

    factory = VelocityMapFactory(
        velocity_in_seg=VelocityInSeg.HU,
        possible_locations_mask=possible_locations_mask,
        target_map_neighborhood_velocity=7.0,
        seg_closing_size=2,
    )

    result = factory.make_velocity_map(scan, seg)

    assert result[2, 2, 1] == pytest.approx(7.0)


def test_velocity_map_factory_rejects_unknown_velocity_mode():
    scan = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    seg = np.zeros_like(scan, dtype=np.uint8)
    seg[1, 1, 1] = 1
    seg[1, 1, 2] = 1

    factory = VelocityMapFactory(velocity_in_seg="invalid-mode")

    with pytest.raises(ValueError, match="Unknown velocity_in_seg"):
        factory.make_velocity_map(scan, seg)


if __name__ == "__main__":
    test_endpoint_map_factory_skeleton_method_filters_target_and_boundaries()
    test_velocity_map_factory_rejects_unknown_velocity_mode()
