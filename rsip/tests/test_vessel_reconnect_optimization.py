import numpy as np
import pytest

from rsip.src.modules import postprocessing_vessels as vessels


def test_no_bridges_reuses_original_components(monkeypatch):
    mask = np.zeros((24, 24, 24), dtype=bool)
    mask[8, 8, 8] = mask[8, 8, 14] = True

    def unexpected_relabel(*args, **kwargs):
        raise AssertionError('An unchanged mask does not need final relabeling')

    monkeypatch.setattr(vessels, '_keep_components_touching_original', unexpected_relabel)
    monkeypatch.setattr(vessels, '_count_connected_components', unexpected_relabel)
    result = vessels.reduce_and_reconnect_vessel_mask(
        mask, np.ones_like(mask), np.full(mask.shape, -1000, dtype=np.float32),
        np.eye(4), vessels.VesselCCReconnectConfig(
            min_cc_size=1, lung_closing_iterations=0, adaptive_block_size=3),
    )
    np.testing.assert_array_equal(result.final_mask, mask)
    assert not result.added_bridge_mask.any()
    assert result.stats['vessel_cc_after_reconnection'] == 2
    assert result.stats['bridge_island_voxels_removed'] == 0


@pytest.mark.parametrize('method', ['grid_dijkstra', 'straight_line'])
def test_reconnect_preserves_first_surface_pair_on_distance_ties(monkeypatch, method):
    mask = np.zeros((12, 12, 12), dtype=bool)
    points = np.array([[2, 2, 2], [2, 2, 6], [2, 6, 2]])
    mask[tuple(points.T)] = True

    class OrderedTree:
        def __init__(self, coords):
            np.testing.assert_array_equal(coords, points)

        def query_pairs(self, **kwargs):
            # Label 1 first encounters label 3, then equally distant label 2.
            return np.array([[0, 2], [0, 1], [1, 2]])

    monkeypatch.setattr(vessels, 'cKDTree', OrderedTree)
    result, debug = vessels.reconnect_cc_gaps_ckdtree_3d(
        mask, np.ones_like(mask), np.ones_like(mask), np.eye(4),
        max_bridge_voxels=6, max_inflation_radius=0,
        connection_method=method,
    )
    connections = debug['accepted_connections']
    assert [(c['label_i'], c['label_j']) for c in connections] == [(1, 3), (2, 1)]
    assert [(c['p0'], c['p1']) for c in connections] == [
        ((2, 2, 2), (2, 6, 2)), ((2, 2, 6), (2, 2, 2))]
    expected = mask.copy()
    expected[2, 2:7, 2] = True
    expected[2, 2, 2:7] = True
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('origin', [(0, 0, 0), (20, 25, 30), (44, 44, 44)])
def test_reconnect_cropped_search_matches_full_volume(monkeypatch, origin):
    mask = np.zeros((50, 50, 50), dtype=bool)
    p0 = np.array(origin)
    p1 = p0 + [0, 0, 5]
    mask[tuple(p0)] = mask[tuple(p1)] = True
    gate = np.zeros_like(mask)
    # A bent route exercises local coordinates and a non-straight path.
    gate[p0[0], p0[1] + 1, p0[2]:p1[2] + 1] = True
    source = np.zeros_like(mask)
    target = np.zeros_like(mask)
    source[tuple(p0)] = target[tuple(p1)] = True
    search = vessels.dijkstra_grid_path_between_masks
    expected = search(gate | mask, source, target, p0, p1, 6)
    calls = []

    def checked_search(**kwargs):
        assert all(size <= 18 for size in kwargs['passable_mask'].shape)
        local_path = search(**kwargs)
        offset = p0 - kwargs['p0']
        np.testing.assert_array_equal(local_path + offset, expected)
        calls.append(True)
        return local_path

    monkeypatch.setattr(vessels, 'dijkstra_grid_path_between_masks', checked_search)
    result, debug = vessels.reconnect_cc_gaps_ckdtree_3d(
        mask, np.ones_like(mask), gate, np.eye(4),
        max_bridge_voxels=6, max_inflation_radius=0,
    )
    assert calls == [True]
    assert debug['stats']['accepted_connections'] == 1
    expected_mask = mask.copy()
    expected_mask[tuple(expected.T)] = True
    np.testing.assert_array_equal(result, expected_mask)
