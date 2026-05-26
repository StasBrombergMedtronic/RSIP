import torch

from rsip.src.data.prepare import compute_pleura_edge_distance_map


def test_compute_pleura_edge_distance_map_empty_pleura_returns_zero_map():
    true_seg = torch.zeros(1, 4, 4, 4, dtype=torch.int16)

    result = compute_pleura_edge_distance_map(true_seg)

    assert result.shape == true_seg.shape
    assert result.dtype == torch.float32
    assert torch.count_nonzero(result) == 0


def test_compute_pleura_edge_distance_map_tracks_curved_gt_edge_distance():
    true_seg = torch.zeros(1, 7, 7, 7, dtype=torch.int16)
    true_seg[:, 1:6, 1:6, 1:6] = 1
    true_seg[:, 3, 3, 3] = 1

    result = compute_pleura_edge_distance_map(true_seg)

    assert result[0, 0, 0, 0].item() == 0.0
    assert result[0, 1, 3, 3].item() == 0.0
    assert result[0, 2, 3, 3].item() == 1.0
    assert result[0, 3, 3, 3].item() == 2.0
