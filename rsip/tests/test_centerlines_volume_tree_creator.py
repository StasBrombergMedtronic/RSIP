import numpy as np
import pytest

from evo.skeleton_graph.volume_tree import VolumeTree
from evo.skeleton_graph.volume_tree_node import VolumeTreeNode

from rsip.src.centerlines.enums_and_configs import SliceCenteringIntensity, SliceCenteringMethod
from rsip.src.centerlines import volume_tree_creator as vtc_module
from rsip.src.centerlines.volume_tree_creator import VolumeTreeCreator


def _creator(
    method=SliceCenteringMethod.ALL_COMPONENTS,
    intensity=SliceCenteringIntensity.BRIGHT,
    split=True,
) -> VolumeTreeCreator:
    creator = VolumeTreeCreator(method, split, intensity, min_path_len_for_target=1, max_target_gap=2)
    creator._gpu_enabled = False
    return creator


def _chain_tree(length=6):
    nodes = [VolumeTreeNode(0, (2, 2, 2), 1.0)]
    for idx in range(1, length):
        nodes.append(VolumeTreeNode(idx, (2, 2, 2 + idx), 1.0 + idx, parent=nodes[-1]))
    return VolumeTree(nodes, np.array([8, 8, 12]), np.array([1.0, 1.0, 1.0]))


def _star_tree(child_count=8):
    root = VolumeTreeNode(0, (3, 3, 3), 2.0)
    nodes = [root]
    for idx in range(child_count):
        coord = (3, 3, 4 + idx)
        nodes.append(VolumeTreeNode(idx + 1, coord, 1.0 + idx, parent=root))
    return VolumeTree(nodes, np.array([8, 8, 16]), np.array([1.0, 1.0, 1.0]))


def test_constructor_handles_cuda_probe_failure(monkeypatch):
    monkeypatch.setattr(
        vtc_module.cp.cuda.runtime,
        "getDeviceCount",
        lambda: (_ for _ in ()).throw(RuntimeError("no cuda")),
    )

    creator = VolumeTreeCreator(
        SliceCenteringMethod.ALL_COMPONENTS,
        split_tree_to_ccs=True,
        slice_centering_intensity=SliceCenteringIntensity.BRIGHT,
    )

    assert creator._gpu_enabled is False


def test_parabolic_recenter_guard_and_continue_paths(monkeypatch):
    creator = _creator()
    image = np.ones((5, 5), dtype=np.float32)

    assert creator._parabolic_recenter_slice_xy_iterative(np.ones((1, 1, 1)), 2, 2, 1, 1) == (2.0, 2.0, False)
    assert creator._parabolic_recenter_slice_xy_iterative(np.ones((1, 5)), 2, 0, 1, 1) == (2.0, 0.0, False)
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 0, 1) == (2.0, 2.0, False)

    creator._parabolic_line_extent_factor = -1.0
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)
    creator._parabolic_line_extent_factor = 1.1

    creator._parabolic_max_line_samples = 2
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)

    creator._parabolic_max_line_samples = 201
    creator._parabolic_subiters = 1
    monkeypatch.setattr(vtc_module.ndi, "map_coordinates", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError))
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)

    monkeypatch.setattr(vtc_module.ndi, "map_coordinates", lambda *args, **kwargs: np.ones(2))
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)

    monkeypatch.setattr(vtc_module.ndi, "map_coordinates", lambda *args, **kwargs: np.ones(9))
    monkeypatch.setattr(vtc_module.np, "polyfit", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError))
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)

    monkeypatch.setattr(vtc_module.np, "polyfit", lambda *args, **kwargs: (1.0, 0.0, 0.0))
    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)


def test_parabolic_recenter_skips_nonfinite_vertex(monkeypatch):
    creator = _creator()
    image = np.ones((5, 5), dtype=np.float32)

    monkeypatch.setattr(vtc_module.ndi, "map_coordinates", lambda *args, **kwargs: np.ones(9))
    monkeypatch.setattr(vtc_module.np, "polyfit", lambda *args, **kwargs: (-1.0, np.inf, 0.0))

    assert creator._parabolic_recenter_slice_xy_iterative(image, 2, 2, 1, 1) == (2.0, 2.0, False)


def test_apply_parabolic_recentering_paths(monkeypatch):
    creator = _creator(intensity=SliceCenteringIntensity.DARK)
    scan = np.zeros((3, 3, 3), dtype=np.float32)
    seg = np.ones_like(scan)

    coord, resliced_scan, resliced_seg = creator._apply_parabolic_recentering_pre_step(
        (1.0, 1.0, 1.0),
        r=1.0,
        scan=scan,
        tube_seg=seg,
        ortho1=np.array([1.0, 0.0, 0.0]),
        ortho2=np.array([0.0, 1.0, 0.0]),
        scale_factor=2.0,
        resolution_factor=1.0,
        resliced_scan=np.zeros((4, 4)),
        reslices_seg=np.ones((4, 4)),
    )
    assert coord == (1.0, 1.0, 1.0)
    assert resliced_scan.shape == (4, 4)
    assert resliced_seg.shape == (4, 4)

    creator.slice_centering_intensity = SliceCenteringIntensity.BRIGHT
    monkeypatch.setattr(
        creator,
        "_parabolic_recenter_slice_xy_iterative",
        lambda *args, **kwargs: (3.0, 1.0, False),
    )
    coord, _, _ = creator._apply_parabolic_recentering_pre_step(
        (1.0, 1.0, 1.0),
        1.0,
        scan,
        seg,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        2.0,
        1.0,
        np.zeros((4, 4)),
        np.ones((4, 4)),
    )
    assert coord == (1.0, 1.0, 1.0)

    monkeypatch.setattr(
        creator,
        "_parabolic_recenter_slice_xy_iterative",
        lambda *args, **kwargs: (4.0, 2.0, True),
    )
    monkeypatch.setattr(
        creator,
        "_reslice_scan_and_seg",
        lambda shifted, *args: (np.full((2, 2), 5), np.full((2, 2), 1)),
    )
    coord, shifted_scan, shifted_seg = creator._apply_parabolic_recentering_pre_step(
        (1.0, 1.0, 1.0),
        1.0,
        scan,
        seg,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        2.0,
        1.0,
        np.zeros((4, 4)),
        np.ones((4, 4)),
    )
    assert coord == pytest.approx((2.0, 1.0, 1.0))
    assert shifted_scan[0, 0] == 5
    assert shifted_seg[0, 0] == 1


def test_trace_paths_boundary_and_stalled_target_promotion(monkeypatch):
    creator = _creator()
    travel_time = np.ones((4, 4, 4), dtype=np.float32)
    target = np.zeros_like(travel_time, dtype=bool)
    target[1, 1, 1] = True
    endpoints = np.zeros_like(target)
    endpoints[2, 2, 2] = True

    monkeypatch.setattr(vtc_module, "fast_distance_transform_edt", lambda mask: np.ones_like(mask, dtype=np.float32))

    path, parent = creator._trace_paths(travel_time, endpoints, target)

    assert path[2, 2, 2] == 1
    assert target[2, 2, 2]
    assert parent.shape == travel_time.shape + (3,)

    boundary_endpoint = np.zeros_like(target)
    boundary_endpoint[3, 2, 2] = True
    travel_time = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    path, _ = creator._trace_paths(travel_time, boundary_endpoint, np.zeros_like(target))
    assert path[3, 2, 2] == 1

    endpoints = np.zeros_like(target)
    endpoints[3, 2, 1] = True
    endpoints[3, 2, 2] = True
    travel_time = np.full((4, 4, 4), 5.0, dtype=np.float32)
    travel_time[3, 2, 1] = 1.0
    travel_time[3, 2, 2] = 2.0
    path, _ = creator._trace_paths(travel_time, endpoints, np.zeros_like(target))
    assert path[3, 2, 1] == 1
    assert path[3, 2, 2] == 1


def test_trace_paths_handles_nonfinite_start_and_existing_target(monkeypatch):
    creator = _creator()
    monkeypatch.setattr(vtc_module, "fast_distance_transform_edt", lambda mask: np.ones_like(mask, dtype=np.float32))

    travel_time = np.ones((4, 4, 4), dtype=np.float32)
    endpoints = np.zeros((4, 4, 4), dtype=bool)
    endpoints[2, 2, 2] = True
    travel_time[2, 2, 2] = np.inf

    path, _ = creator._trace_paths(travel_time, endpoints, np.zeros_like(endpoints))
    assert path[2, 2, 2] == 0

    travel_time[2, 2, 2] = 1.0
    target = np.zeros_like(endpoints)
    target[2, 2, 2] = True

    path, _ = creator._trace_paths(travel_time, endpoints, target)
    assert path[2, 2, 2] == 1


def test_refine_pos_and_radius_branches(monkeypatch):
    creator = _creator(method=SliceCenteringMethod.ONLY_CENTRAL_COMPONENT)
    scan = np.ones((5, 5, 5), dtype=np.float32)
    seg = np.ones_like(scan)
    affine = np.eye(4)

    assert creator._refine_pos_and_radius((1, 1, 1), 6.0, (0, 1, 1), seg, scan, affine) == ((1, 1, 1), 6.0)

    monkeypatch.setattr(creator, "_reslice_scan_and_seg", lambda *args: (np.ones((20, 20)), np.ones((20, 20))))
    monkeypatch.setattr(creator, "_apply_parabolic_recentering_pre_step", lambda coord, **kwargs: (coord, kwargs["resliced_scan"], kwargs["reslices_seg"]))
    monkeypatch.setattr(vtc_module, "circle_fit_on_slice", lambda *args, **kwargs: ((10, 10), 15.0, np.ones((20, 20), dtype=np.uint8)))
    monkeypatch.setattr(vtc_module, "get_central_component", lambda array: array)

    refined = creator._refine_pos_and_radius((1, 2, 3), 1.0, (1, 1, 1), seg, scan, affine)
    assert refined[1] == pytest.approx(0.5)

    monkeypatch.setattr(vtc_module, "circle_fit_on_slice", lambda *args, **kwargs: ((1000, 1000), 1000.0, np.zeros((20, 20), dtype=np.uint8)))
    monkeypatch.setattr(vtc_module, "farthest_point_from_boundary", lambda *args, **kwargs: ((1000, 1000), 1000.0, np.ones((20, 20))))

    reset_refined = creator._refine_pos_and_radius((2, 1, 3), 1.0, (1, 1, 1), seg, scan, affine)
    assert reset_refined[1] == pytest.approx(1.0)

    tiny_refined = creator._refine_pos_and_radius((2, 3, 1), 0.1, (1, 1, 1), seg, scan, affine)
    assert tiny_refined[1] >= 0.5

    monkeypatch.setattr(vtc_module, "circle_fit_on_slice", lambda *args, **kwargs: (None, None, np.zeros((20, 20), dtype=np.uint8)))
    fallback_refined = creator._refine_pos_and_radius((3, 2, 1), 1.0, (1, 1, 1), seg, scan, affine)
    assert fallback_refined == ((3, 2, 1), 1.0)


def test_dfs_and_to_volume_tree_edge_paths(capsys):
    creator = _creator(split=False)
    endpoints = np.zeros((5, 5, 5), dtype=bool)
    radii = np.ones((5, 5, 5), dtype=np.float32)
    radii[2, 2, 2] = -1.0
    creator.vtn_list = [VolumeTreeNode(0, (1, 1, 1), 1.0)]
    creator.refined_path_img = np.zeros_like(radii)

    endpoints[1, 1, 1] = True
    creator._dfs(creator.vtn_list[0], (1, 1, 1), {}, radii, endpoints, 5, 5)
    assert len(creator.vtn_list) == 1

    endpoints[1, 1, 1] = False
    creator._dfs(creator.vtn_list[0], (1, 1, 1), {}, radii, endpoints, 5, 5)
    assert len(creator.vtn_list) == 1

    children = {((2 * 5 + 2) * 5 + 2): [(2, 2, 3)]}
    creator._dfs(creator.vtn_list[0], (2, 2, 2), children, radii, endpoints, 5, 5)
    assert "negative radius" in capsys.readouterr().out

    path = np.zeros((5, 5, 5), dtype=np.uint8)
    origins = np.zeros_like(path)
    endpoint_map = np.zeros_like(path, dtype=bool)
    parent = np.zeros(path.shape + (3,), dtype=np.int16)
    for z in range(1, 7):
        pass
    coords = [(2, 2, 1), (2, 2, 2), (2, 2, 3), (2, 2, 4)]
    origins[coords[0]] = 1
    endpoint_map[coords[-1]] = True
    for prev, curr in zip(coords[:-1], coords[1:]):
        path[curr] = 1
        parent[curr] = prev
    path[coords[0]] = 1

    trees = creator._to_volume_tree(path, parent, origins, endpoint_map, np.ones_like(path, dtype=np.float32), np.eye(4))
    assert isinstance(trees, list)

    parent[1, 1, 1] = [4, 4, 4]
    path[1, 1, 1] = 1
    with pytest.raises(ValueError, match="not in routes_map"):
        creator._to_volume_tree(path, parent, origins, endpoint_map, np.ones_like(path, dtype=np.float32), np.eye(4))


def test_to_volume_tree_parent_guards_and_split_components():
    creator = _creator(split=True)
    path = np.zeros((4, 4, 4), dtype=np.uint8)
    origins = np.zeros_like(path)
    endpoints = np.zeros_like(path, dtype=bool)
    parent = np.zeros(path.shape + (3,), dtype=np.int16)
    radii = np.ones_like(path, dtype=np.float32)

    guarded = [(1, 1, 1), (1, 1, 2), (1, 2, 1)]
    path[guarded[0]] = 1
    parent[guarded[0]] = [-1, 0, 0]
    path[guarded[1]] = 1
    parent[guarded[1]] = guarded[1]
    path[guarded[2]] = 1
    parent[guarded[2]] = [2, 2, 2]
    endpoints[2, 2, 2] = True

    origins[1, 1, 1] = 1

    trees = creator._to_volume_tree(path, parent, origins, endpoints, radii, np.eye(4))

    assert trees == []


def test_to_volume_tree_skips_empty_origin_components(monkeypatch):
    creator = _creator(split=True)
    path = np.zeros((4, 4, 4), dtype=np.uint8)
    origins = np.zeros_like(path)
    endpoints = np.zeros_like(path, dtype=bool)
    parent = np.zeros(path.shape + (3,), dtype=np.int16)
    radii = np.ones_like(path, dtype=np.float32)

    origins[1, 1, 1] = 1
    path[1, 1, 1] = 1

    monkeypatch.setattr(vtc_module.ndi, "label", lambda volume, structure=None: (np.zeros_like(volume, dtype=np.int32), 1))

    trees = creator._to_volume_tree(path, parent, origins, endpoints, radii, np.eye(4))

    assert trees == []


def test_smoothing_pruning_splitting_and_create_tree(monkeypatch):
    creator = _creator()
    tree = _chain_tree(7)

    creator._smooth_branch_with_splines(tree.branches[0].nodes[:2])
    before = [node.zyx_vox for node in tree.nodes]
    creator._smooth_branch_with_splines(tree.branches[0].nodes, smooth_factor=0.0)
    assert len(before) == len(tree.nodes)

    monkeypatch.setattr(vtc_module, "splprep", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError))
    creator._smooth_branch_with_splines(tree.branches[0].nodes)

    pruned = creator._prune_single_tree(tree, skip_rate=2)
    assert pruned.node_count <= tree.node_count

    pruned_short = creator._prune_single_tree(_chain_tree(4), skip_rate=4)
    assert pruned_short.node_count >= 1

    root = VolumeTreeNode(0, (0, 0, 0), 1.0)
    a = VolumeTreeNode(1, (1, 1, 1), 1.0)
    b = VolumeTreeNode(2, (1, 1, 2), 1.0, parent=a)
    c = VolumeTreeNode(3, (1, 1, 3), 1.0, parent=b)
    leaf_child = VolumeTreeNode(4, (1, 1, 4), 1.0, parent=c)
    fake_tree = type(
        "FakeTree",
        (),
        {
            "root": root,
            "branches": [type("Branch", (), {"nodes": [a, b, c]})()],
            "shape": np.array([5, 5, 5]),
            "voxel_size": np.array([1.0, 1.0, 1.0]),
        },
    )()
    assert creator._prune_single_tree(fake_tree).node_count >= 1

    monkeypatch.setattr(creator, "_smooth_single_tree", lambda tree, tube_seg, scan, affine: tree)
    smoothed = creator._smooth_trees_branches([_chain_tree(3)], np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), np.eye(4))
    assert len(smoothed) == 1

    deeper = _chain_tree(4)
    subtree = creator._build_subtree_with_new_root(
        deeper,
        deeper.nodes[1],
        new_root_coord=(1, 1, 1),
        new_root_radius=2.5,
        use_new_root=True,
    )
    assert tuple(subtree.root.zyx_vox) == (1, 1, 1)

    split_none = creator.split_hub_roots([], np.zeros((4, 4, 4)), hub_degree_threshold=0)
    assert split_none == []

    star = _star_tree(8)
    assert creator.split_hub_roots([star], np.ones((8, 8, 16)), hub_degree_threshold=99, use_edt_root=False) == [star]

    split_without_edt = creator.split_hub_roots([star], np.ones((8, 8, 16)), hub_degree_threshold=3, use_edt_root=False)
    assert len(split_without_edt) == 8

    star = _star_tree(8)
    monkeypatch.setattr(vtc_module, "fast_distance_transform_edt", lambda mask, sampling=None: np.full_like(mask, 0.1, dtype=np.float32))
    monkeypatch.setattr(vtc_module, "bresenham_line_3d", lambda start, end: [start, end])
    split_with_edt = creator.split_hub_roots([star], np.ones((8, 8, 16)), hub_degree_threshold=3, use_edt_root=True)
    assert len(split_with_edt) == 8

    bounded_star = _star_tree(4)
    monkeypatch.setattr(vtc_module, "bresenham_line_3d", lambda start, end: [])
    split_empty_line = creator.split_hub_roots([bounded_star], np.ones((8, 8, 16)), hub_degree_threshold=3, use_edt_root=True)
    assert len(split_empty_line) == 4

    zero_radius_star = _star_tree(4)
    monkeypatch.setattr(vtc_module, "fast_distance_transform_edt", lambda mask, sampling=None: np.zeros_like(mask, dtype=np.float32))
    monkeypatch.setattr(vtc_module, "bresenham_line_3d", lambda start, end: [start, end])
    split_zero_radius = creator.split_hub_roots([zero_radius_star], np.ones((8, 8, 16)), hub_degree_threshold=3, use_edt_root=True)
    assert len(split_zero_radius) == 4

    out_root = VolumeTreeNode(0, (3, 3, 3), 1.0)
    out_nodes = [out_root]
    for idx, coord in enumerate([(99, 99, 99), (98, 98, 98), (97, 97, 97), (96, 96, 96)], start=1):
        out_nodes.append(VolumeTreeNode(idx, coord, 1.0 + idx, parent=out_root))
    out_tree = VolumeTree(out_nodes, np.array([8, 8, 8]), np.array([1.0, 1.0, 1.0]))
    monkeypatch.setattr(vtc_module, "bresenham_line_3d", lambda start, end: [])
    split_out = creator.split_hub_roots([out_tree], np.ones((8, 8, 8)), hub_degree_threshold=3, use_edt_root=True)
    assert len(split_out) == 4

    captured = []
    monkeypatch.setattr(
        creator,
        "_build_subtree_with_new_root",
        lambda tree, child, new_root_coord, new_root_radius, use_new_root: captured.append((tuple(new_root_coord), use_new_root)) or child,
    )
    monkeypatch.setattr(vtc_module, "fast_distance_transform_edt", lambda mask, sampling=None: np.ones_like(mask, dtype=np.float32))
    monkeypatch.setattr(vtc_module, "bresenham_line_3d", lambda start, end: [start, (4, 4, 4), end])
    creator.split_hub_roots([_star_tree(4)], np.ones((8, 8, 16)), hub_degree_threshold=1, use_edt_root=True)

    assert len(captured) == 4
    assert all(use_new_root is False for _coord, use_new_root in captured)

    pushed = creator._push_up_junctions([_chain_tree(7)])
    assert isinstance(pushed, list)

    monkeypatch.setattr(creator, "_trace_paths", lambda *args: (np.zeros((2, 2, 2), dtype=np.uint8), np.zeros((2, 2, 2, 3), dtype=np.int16)))
    monkeypatch.setattr(creator, "_to_volume_tree", lambda *args: [])
    monkeypatch.setattr(creator, "split_hub_roots", lambda trees, *args, **kwargs: trees)
    monkeypatch.setattr(creator, "_push_up_junctions", lambda trees: trees)
    monkeypatch.setattr(creator, "_prune_trees_nodes", lambda trees: trees)
    monkeypatch.setattr(creator, "_smooth_trees_branches", lambda trees, *args: trees)

    trees, path, parent = creator.create_tree(
        np.zeros((2, 2, 2)),
        np.zeros((2, 2, 2)),
        np.zeros((2, 2, 2)),
        np.zeros((2, 2, 2), dtype=bool),
        np.zeros((2, 2, 2), dtype=bool),
        np.zeros((2, 2, 2)),
        np.eye(4),
    )
    assert trees == []
    assert path.shape == (2, 2, 2)
    assert parent.shape == (2, 2, 2, 3)
