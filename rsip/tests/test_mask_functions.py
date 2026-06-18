import builtins
import importlib
import sys

import torch
import pytest
import numpy as np

import rsip.src.data.mask_functions as mask_functions
from rsip.src.data.mask_functions import (
    _binary_opening_sphere_np,
    _create_spherical_structuring_element_np,
    keep_all_but_large_structures,
    keep_small_structures,
)


def test_keep_small_structures_requires_positive_radius():
    with pytest.raises(ValueError, match="radius must be positive"):
        keep_small_structures(torch.ones(3, 3, 3), radius=0)


def test_keep_all_but_large_structures_requires_positive_radius():
    with pytest.raises(ValueError, match="radius must be positive"):
        keep_all_but_large_structures(torch.ones(3, 3, 3), radius=0)


def test_mask_functions_importerror_branch_sets_cupy_symbols_to_none(monkeypatch):
    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cupy" or name.startswith("cupyx"):
            raise ImportError("forced for test")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    sys.modules.pop("rsip.src.data.mask_functions", None)
    reloaded = importlib.import_module("rsip.src.data.mask_functions")

    assert reloaded.HAS_CUPY is False
    assert reloaded.cp is None
    assert reloaded.cndi is None

    monkeypatch.setattr(builtins, "__import__", original_import)
    sys.modules["rsip.src.data.mask_functions"] = mask_functions
    importlib.reload(mask_functions)


def test_create_spherical_structuring_element_np_returns_expected_ball():
    sphere = _create_spherical_structuring_element_np(1)

    assert sphere.shape == (3, 3, 3)
    assert sphere.dtype == np.bool_
    assert sphere[1, 1, 1]
    assert sphere[0, 1, 1]
    assert sphere[1, 0, 1]
    assert sphere[1, 1, 0]
    assert not sphere[0, 0, 0]


def test_binary_opening_sphere_np_removes_single_voxel_component():
    mask = np.zeros((5, 5, 5), dtype=np.bool_)
    mask[2, 2, 2] = True

    opened = _binary_opening_sphere_np(mask, radius=1)

    assert opened.shape == mask.shape
    assert opened.dtype == np.bool_
    assert not opened.any()


def test_keep_small_structures_rejects_multi_channel_input():
    seg = torch.ones(2, 3, 3, 3)

    with pytest.raises(ValueError, match="expects a single-channel segmentation"):
        keep_small_structures(seg, radius=1)


def test_keep_all_but_large_structures_rejects_multi_channel_input():
    seg = torch.ones(2, 3, 3, 3)

    with pytest.raises(ValueError, match="expects a single-channel segmentation"):
        keep_all_but_large_structures(seg, radius=1)


def test_keep_small_structures_preserves_single_channel_shape_and_filters_small_components():
    seg = torch.zeros(1, 7, 7, 7)
    seg[0, 3, 3, 3] = 1
    seg[0, 1:3, 1:3, 1:3] = 1

    result = keep_small_structures(seg, radius=1, min_component_size=2)

    assert result.shape == seg.shape
    assert result.dtype == torch.float32
    assert result[0, 3, 3, 3].item() == 0.0
    assert result[0, 1:3, 1:3, 1:3].sum().item() == 8.0


def test_keep_small_structures_uses_numpy_fallback_when_cupy_fails(monkeypatch, caplog):
    seg = torch.zeros(5, 5, 5)
    seg[2, 2, 2] = 1

    monkeypatch.setattr(mask_functions, "HAS_CUPY", True)
    monkeypatch.setattr(mask_functions, "_binary_opening_sphere_cupy", lambda mask, radius: (_ for _ in ()).throw(RuntimeError("gpu failed")))

    with caplog.at_level("WARNING"):
        result = keep_small_structures(seg, radius=1)

    assert result.shape == seg.shape
    assert "falling back to NumPy" in caplog.text


def test_keep_small_structures_uses_numpy_path_when_cupy_unavailable(monkeypatch):
    seg = torch.zeros(5, 5, 5)
    seg[2, 2, 2] = 1

    monkeypatch.setattr(mask_functions, "HAS_CUPY", False)

    result = keep_small_structures(seg, radius=1)

    assert result.shape == seg.shape


def test_keep_all_but_large_structures_returns_complement_of_large_opened_regions():
    seg = torch.zeros(7, 7, 7)
    seg[1:6, 1:6, 1:6] = 1

    result = keep_all_but_large_structures(seg, radius=1)

    assert result.shape == seg.shape
    assert result.dtype == torch.float32
    assert result[3, 3, 3].item() == 0.0
    assert result[0, 0, 0].item() == 1.0


def test_keep_all_but_large_structures_single_channel_input_restores_channel_dim():
    seg = torch.zeros(1, 7, 7, 7)
    seg[0, 1:6, 1:6, 1:6] = 1

    result = keep_all_but_large_structures(seg, radius=1)

    assert result.shape == seg.shape


def test_keep_all_but_large_structures_uses_numpy_fallback_when_cupy_fails(monkeypatch, caplog):
    seg = torch.zeros(5, 5, 5)
    seg[2, 2, 2] = 1

    monkeypatch.setattr(mask_functions, "HAS_CUPY", True)
    monkeypatch.setattr(mask_functions, "_binary_opening_sphere_cupy", lambda mask, radius: (_ for _ in ()).throw(RuntimeError("gpu failed")))

    with caplog.at_level("WARNING"):
        result = keep_all_but_large_structures(seg, radius=1)

    assert result.shape == seg.shape
    assert "falling back to NumPy" in caplog.text


def test_keep_all_but_large_structures_uses_numpy_path_when_cupy_unavailable(monkeypatch):
    seg = torch.zeros(5, 5, 5)
    seg[2, 2, 2] = 1

    monkeypatch.setattr(mask_functions, "HAS_CUPY", False)

    result = keep_all_but_large_structures(seg, radius=1)

    assert result.shape == seg.shape
