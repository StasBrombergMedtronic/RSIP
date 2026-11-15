import pytest
import torch
from unittest.mock import Mock

from rsip.src.utils.volumes import intensity
from rsip.src.utils.volumes.intensity import (
    _clean_ct_fov_vectorized_gpu,
    _compute_percentiles,
    _extract_cylinder_values,
    _largest_components_per_slice_gpu,
    _linear_map_to_reference,
    standardize_HU_values,
)


def test_standardize_hu_values_validates_shape_device_and_cuda(monkeypatch):
    with pytest.raises(ValueError, match="Expected a 3D tensor"):
        standardize_HU_values(torch.ones(1, 1), device="cpu")

    with pytest.raises(ValueError, match="Device must be specified"):
        standardize_HU_values(torch.ones(2, 2, 2))

    monkeypatch.setattr(intensity.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        standardize_HU_values(torch.ones(2, 2, 2), device="cuda")


def test_standardize_hu_values_remaps_and_preserves_dtype_device(monkeypatch):
    volume = torch.arange(8, dtype=torch.int16).reshape(2, 2, 2)

    monkeypatch.setattr(intensity, "_compute_percentiles", lambda working, verbose=False: (0.0, 7.0))
    monkeypatch.setattr(intensity, "_clean_ct_fov_vectorized", lambda mapped, air_value=-1000.0: mapped)

    result = standardize_HU_values(volume, ref_p5=-100, ref_p95=40, device="cpu")

    assert result.dtype == torch.int16
    assert result.device == volume.device
    assert result.min().item() == -100
    assert result.max().item() == 40


@pytest.mark.parametrize('verbose', [False, True])
def test_standardize_hu_diagnostics_are_opt_in(monkeypatch, capsys, verbose):
    volume = torch.linspace(-100, 100, 125).reshape(5, 5, 5)
    aminmax = Mock(wraps=torch.aminmax)
    count_nonzero = Mock(wraps=torch.count_nonzero)
    gpu_state = Mock()
    monkeypatch.setattr(intensity.torch, 'aminmax', aminmax)
    monkeypatch.setattr(intensity.torch, 'count_nonzero', count_nonzero)
    monkeypatch.setattr(intensity, '_print_hu_standardization_gpu_state', gpu_state)
    monkeypatch.setattr(intensity, '_clean_ct_fov_vectorized', lambda mapped, air_value: mapped)

    # Omitting the flag must skip diagnostic work by default.
    kwargs = {'verbose': True} if verbose else {}
    result = standardize_HU_values(volume, device='cpu', **kwargs)

    assert torch.isfinite(result).all()
    assert aminmax.call_count == (2 if verbose else 0)
    assert count_nonzero.call_count == (2 if verbose else 0)
    assert gpu_state.call_count == (2 if verbose else 0)
    output = capsys.readouterr().out
    if verbose:
        assert 'HU standardization input:' in output
        assert 'HU percentile population:' in output
        assert 'HU percentile sample:' in output
        assert '5th percentile:' in output
    else:
        assert output == ''


def test_linear_map_to_reference_and_fov_cleanup_branches(monkeypatch):
    volume = torch.tensor(
        [[[-2000.0, -1000.0], [0.0, 4000.0]], [[10.0, 20.0], [30.0, 40.0]]]
    )

    with pytest.raises(ValueError, match="percentiles are identical"):
        _linear_map_to_reference(volume, -1, 1, 5, 5)

    monkeypatch.setattr(intensity, "morphological_closing_2d", lambda mask, kernel: mask)
    monkeypatch.setattr(intensity, "_largest_components_per_slice_gpu", lambda mask: mask)

    cleaned = _clean_ct_fov_vectorized_gpu(volume, air_value=-999.0)
    mapped = _linear_map_to_reference(volume, -100.0, 100.0, -1000.0, 1000.0)

    assert cleaned[0, 0, 0].item() == -999.0
    assert cleaned[0, 0, 1].item() == -1000.0
    assert mapped.min().item() >= -1023.0


def test_compute_percentiles_filters_samples_and_rejects_empty(monkeypatch):
    data = torch.linspace(-100.0, 100.0, 27).reshape(3, 3, 3)

    assert _compute_percentiles(data) == pytest.approx((-71.54, 71.54), abs=0.05)

    monkeypatch.setattr(intensity, "_MAX_QUANTILE_SAMPLES", 2)
    monkeypatch.setattr(intensity.torch, "randint", lambda low, high, shape, device: torch.tensor([0, high - 1], device=device))
    sampled = _compute_percentiles(data)
    assert sampled[0] < sampled[1]

    with pytest.raises(ValueError, match="No voxels remain"):
        _compute_percentiles(torch.full((3, 3, 3), -3000.0))


def test_extract_cylinder_values_validates_3d_input():
    with pytest.raises(ValueError, match="Expected a 3D tensor"):
        _extract_cylinder_values(torch.ones(2, 2))

    values = _extract_cylinder_values(torch.ones(5, 5, 2), radius_factor=0.5)
    assert values.numel() > 0


def test_largest_components_per_slice_gpu_rejects_cpu_tensor():
    with pytest.raises(ValueError, match="requires a CUDA tensor"):
        _largest_components_per_slice_gpu(torch.ones(2, 2, 2, dtype=torch.bool))
